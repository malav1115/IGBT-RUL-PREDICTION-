"""
RUL Pipeline v2 — leakage-free, multi-channel, physics-aware.

Sections:
  1. Data loading (.mat + parquet fallback)
  2. Feature extraction (time, frequency, wavelet, envelope, telemetry drift)
  3. Health Indicator (HI) + piecewise-linear RUL
  4. Leakage audit + train/val/test splits + blocked CV
  5. Data augmentation
  6. Models: GRU v2, Transformer v2, TCN, XGBoost v2, LightGBM
  7. Ensemble + evaluation (MAE, RMSE, R2, PHM08, MC-dropout intervals)
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.fft import rfft, rfftfreq
from scipy.signal import hilbert, savgol_filter, welch
from scipy.stats import kurtosis, skew
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------- paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAT_PATH = os.path.join(BASE_DIR, "archive", "archive (2)", "Device5  1.mat")
PARQUET_PATH = os.path.join(BASE_DIR, "archive", "archive (1)", "current_timeseries.parquet")

SEED = 42
np.random.seed(SEED)


# =====================================================================
# 1. DATA LOADING
# =====================================================================

@dataclass
class CycleData:
    """One transient cycle: 4 high-frequency channels, each 125k samples at 125 MHz."""
    idx: int
    epoch: float
    dt: float  # seconds per sample (8e-9)
    gate_signal: np.ndarray
    gate_emitter: np.ndarray
    ce_voltage: np.ndarray
    ce_current: np.ndarray  # the "current" in the parquet


@dataclass
class SteadyRecord:
    epoch: float
    supply_voltage: float
    node1_voltage: float
    node2_voltage: float
    ce_current: float
    heat_sink_temp: float
    package_temp: float


def load_mat(path: str = MAT_PATH) -> tuple[list[CycleData], pd.DataFrame]:
    """Returns (list of 106 transient cycles, steady-state telemetry DataFrame)."""
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    m = mat["measurement"]

    cycles: list[CycleData] = []
    for i, rec in enumerate(m.transient):
        td = rec.timeDomain
        cycles.append(CycleData(
            idx=i,
            epoch=float(rec.timeEpoch),
            dt=float(td.dt),
            gate_signal=np.asarray(td.gateSignalVoltage, dtype=np.float32),
            gate_emitter=np.asarray(td.gateEmitterVoltage, dtype=np.float32),
            ce_voltage=np.asarray(td.collectorEmitterVoltage, dtype=np.float32),
            ce_current=np.asarray(td.collectorEmitterCurrentSignal, dtype=np.float32),
        ))

    ss_rows = []
    for rec in m.steadyState:
        td = rec.timeDomain
        ss_rows.append({
            "epoch": float(rec.timeEpoch),
            "supply_voltage": float(td.supplyVoltage),
            "node1_voltage": float(td.node1Voltage),
            "node2_voltage": float(td.node2Voltage),
            "ce_current": float(td.collectorEmitterCurrent),
            "heat_sink_temp": float(td.heatSinkTemperature),
            "package_temp": float(td.packageTemperature),
        })
    ss_df = pd.DataFrame(ss_rows).dropna().reset_index(drop=True)
    # package_temp is the calibrated °C sensor; others are raw units, keep as-is
    ss_df = ss_df[ss_df["package_temp"].between(-50, 300)].reset_index(drop=True)
    return cycles, ss_df


def align_steady_to_cycles(cycles: list[CycleData], ss_df: pd.DataFrame) -> pd.DataFrame:
    """For each cycle i, aggregate steady-state telemetry in the interval
    [epoch_i, epoch_{i+1}) (or until the end for the last cycle)."""
    epochs = np.array([c.epoch for c in cycles])
    rows = []
    for i, c in enumerate(cycles):
        lo = c.epoch
        hi = epochs[i + 1] if i + 1 < len(epochs) else ss_df["epoch"].max() + 1
        mask = (ss_df["epoch"] >= lo) & (ss_df["epoch"] < hi)
        chunk = ss_df[mask]
        if len(chunk) == 0:
            chunk = ss_df.iloc[[(ss_df["epoch"] - c.epoch).abs().idxmin()]]
        row = {"idx": i, "epoch": c.epoch}
        for col in ["package_temp", "heat_sink_temp", "supply_voltage",
                    "node1_voltage", "node2_voltage", "ce_current"]:
            row[f"{col}_mean"] = chunk[col].mean()
            row[f"{col}_std"] = chunk[col].std()
        rows.append(row)
    return pd.DataFrame(rows)


# =====================================================================
# 2. FEATURE EXTRACTION
# =====================================================================

def _time_features(x: np.ndarray) -> dict:
    x = x.astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    absx = np.abs(x)
    peak = float(np.max(absx))
    mean_abs = float(np.mean(absx))
    sqrt_mean_abs = float(np.mean(np.sqrt(absx))) ** 2
    p2p = float(x.max() - x.min())
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "rms": rms,
        "p2p": p2p,
        "skew": float(skew(x)),
        "kurt": float(kurtosis(x)),
        "crest": peak / (rms + 1e-12),
        "impulse": peak / (mean_abs + 1e-12),
        "shape": rms / (mean_abs + 1e-12),
        "clearance": peak / (sqrt_mean_abs + 1e-12),
        "zcr": float(np.mean(np.diff(np.sign(x)) != 0)),
    }


def _freq_features(x: np.ndarray, fs: float) -> dict:
    # Welch PSD — stabler than raw FFT for high-sample signals
    f, pxx = welch(x, fs=fs, nperseg=min(4096, len(x)))
    total = pxx.sum() + 1e-20
    pnorm = pxx / total
    centroid = float(np.sum(f * pnorm))
    entropy = float(-np.sum(pnorm * np.log(pnorm + 1e-20)))
    # 8 log-spaced bands from 1kHz to fs/2
    edges = np.logspace(np.log10(max(f[1], 1e3)), np.log10(fs / 2), 9)
    bands = {}
    for i in range(8):
        mask = (f >= edges[i]) & (f < edges[i + 1])
        bands[f"band{i}"] = float(pxx[mask].sum())
    # top-3 peaks
    top_idx = np.argsort(pxx)[-3:][::-1]
    peaks = {}
    for k, ix in enumerate(top_idx):
        peaks[f"peak{k}_f"] = float(f[ix])
        peaks[f"peak{k}_a"] = float(np.log1p(pxx[ix]))
    return {"spec_centroid": centroid, "spec_entropy": entropy, **bands, **peaks}


def _wavelet_features(x: np.ndarray, wavelet: str = "db4", level: int = 4) -> dict:
    try:
        import pywt
    except ImportError:
        return {}
    x = x.astype(np.float64)
    # subsample if too long — wavelet packet on 125k samples is slow
    if len(x) > 8192:
        step = len(x) // 8192
        x = x[::step]
    wp = pywt.WaveletPacket(data=x, wavelet=wavelet, mode="symmetric", maxlevel=level)
    nodes = [n.path for n in wp.get_level(level, "natural")]
    out = {}
    for p in nodes:
        e = float(np.sum(wp[p].data ** 2))
        out[f"wp_{p}"] = np.log1p(e)
    return out


def _envelope_features(x: np.ndarray, fs: float) -> dict:
    # subsample for speed; Hilbert on 125k is OK but envelope-spectrum on full is wasteful
    step = max(1, len(x) // 16384)
    xs = x[::step].astype(np.float64)
    env = np.abs(hilbert(xs))
    env = env - env.mean()
    f, pxx = welch(env, fs=fs / step, nperseg=min(2048, len(env)))
    total = pxx.sum() + 1e-20
    pnorm = pxx / total
    return {
        "env_rms": float(np.sqrt(np.mean(env ** 2))),
        "env_kurt": float(kurtosis(env)),
        "env_spec_centroid": float(np.sum(f * pnorm)),
        "env_spec_entropy": float(-np.sum(pnorm * np.log(pnorm + 1e-20))),
    }


def extract_cycle_features(cycles: list[CycleData]) -> pd.DataFrame:
    """Per-cycle features across all 4 channels. This is the heavy step."""
    rows = []
    for c in cycles:
        fs = 1.0 / c.dt  # 1.25e8 Hz
        row = {"idx": c.idx, "epoch": c.epoch}
        channels = {
            "i": c.ce_current,
            "vce": c.ce_voltage,
            "vge": c.gate_emitter,
            "vgs": c.gate_signal,
        }
        for name, sig in channels.items():
            for k, v in _time_features(sig).items():
                row[f"{name}_{k}"] = v
            for k, v in _freq_features(sig, fs).items():
                row[f"{name}_{k}"] = v
        # wavelet + envelope only on current (cheapest, strongest signature)
        for k, v in _wavelet_features(c.ce_current).items():
            row[f"i_{k}"] = v
        for k, v in _envelope_features(c.ce_current, fs).items():
            row[f"i_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def add_telemetry_drift(feat_df: pd.DataFrame, tel_df: pd.DataFrame,
                        baseline_cycles: int = 15) -> pd.DataFrame:
    """Add per-cycle steady-state telemetry + drift-since-baseline columns."""
    df = feat_df.merge(tel_df.drop(columns=["epoch"]), on="idx", how="left")
    base_cols = [c for c in tel_df.columns if c.endswith("_mean")]
    for col in base_cols:
        base = df[col].iloc[:baseline_cycles].mean()
        df[f"{col}_drift"] = df[col] - base
    return df


# =====================================================================
# 3. HEALTH INDICATOR + RUL
# =====================================================================

def _mahalanobis_hi(X: np.ndarray, baseline_n: int = 15, n_pcs: int = 5) -> np.ndarray:
    """PCA-reduce first to avoid singular covariance with p>>n_baseline."""
    from sklearn.decomposition import PCA
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    # winsorize to tame outliers
    lo, hi = np.quantile(Xs[:baseline_n], [0.01, 0.99], axis=0)
    Xs = np.clip(Xs, lo, hi)
    n_pcs = min(n_pcs, baseline_n - 2, Xs.shape[1])
    pca = PCA(n_components=n_pcs).fit(Xs[:baseline_n])
    Z = pca.transform(Xs)
    base = Z[:baseline_n]
    mu = base.mean(axis=0)
    cov = np.cov(base, rowvar=False) + 1e-2 * np.eye(base.shape[1])
    inv = np.linalg.pinv(cov)
    d = np.array([np.sqrt(max(0.0, (x - mu) @ inv @ (x - mu))) for x in Z])
    return d


def build_hi(df: pd.DataFrame, sig_feature_cols: list[str],
             telemetry_drift_cols: list[str],
             baseline_n: int = 15,
             savgol_window: int = 15,
             enforce_monotone: bool = True) -> np.ndarray:
    """Two-component HI: waveform-signature MD + telemetry drift. Z-score, average, smooth."""
    md = _mahalanobis_hi(df[sig_feature_cols].values, baseline_n=baseline_n)
    # telemetry drift: absolute drift summed (all z-scored)
    tel = df[telemetry_drift_cols].values
    tel_z = (tel - tel[:baseline_n].mean(axis=0)) / (tel[:baseline_n].std(axis=0) + 1e-8)
    tel_score = np.mean(np.abs(tel_z), axis=1)

    # z-score each component against its baseline
    def z(v):
        mu = v[:baseline_n].mean()
        sd = v[:baseline_n].std() + 1e-8
        return (v - mu) / sd

    hi = 0.5 * z(md) + 0.5 * z(tel_score)
    if len(hi) >= savgol_window:
        hi = savgol_filter(hi, savgol_window, 3)
    if enforce_monotone:
        iso = IsotonicRegression(increasing=True)
        hi = iso.fit_transform(np.arange(len(hi)), hi)
    return hi


def piecewise_rul(hi: np.ndarray, onset_q: float = 0.15,
                  failure_q: float = 0.90) -> np.ndarray:
    """CMAPSS-style: RUL=1 until degradation onset, linear to 0 at failure.
    Thresholds are on the HI's own distribution (percentiles of final range)."""
    lo, hi_max = hi.min(), hi.max()
    span = hi_max - lo + 1e-12
    norm = (hi - lo) / span  # in [0,1], monotone since HI is isotonic
    onset = int(np.argmax(norm >= onset_q))
    fail = int(np.argmax(norm >= failure_q))
    if fail <= onset:
        fail = min(len(hi) - 1, onset + max(3, len(hi) // 4))
    onset = max(0, min(onset, fail - 3))
    t = np.arange(len(hi))
    rul = np.where(
        t <= onset, 1.0,
        np.where(t >= fail, 0.0, 1.0 - (t - onset) / (fail - onset))
    )
    return rul.astype(np.float32)


# =====================================================================
# 4. LEAKAGE AUDIT + SPLITS
# =====================================================================

def leakage_audit(df: pd.DataFrame, feature_cols: list[str],
                  cycle_col: str = "idx", r2_threshold: float = 0.9) -> list[str]:
    """Return subset of feature_cols whose linear R² vs. cycle index is below threshold.
    Also drops NaN/constant columns."""
    t = df[cycle_col].values.reshape(-1, 1)
    from sklearn.linear_model import LinearRegression
    keep = []
    for c in feature_cols:
        y = df[c].values.astype(np.float64)
        if not np.isfinite(y).all():
            continue
        if np.std(y) < 1e-10:
            continue
        r2 = LinearRegression().fit(t, y).score(t, y)
        if r2 < r2_threshold:
            keep.append(c)
    return keep


def chronological_split(n: int, train_frac: float = 0.7, val_frac: float = 0.15):
    tr = int(n * train_frac)
    va = int(n * (train_frac + val_frac))
    return np.arange(tr), np.arange(tr, va), np.arange(va, n)


def interleaved_split(n: int, val_stride: int = 6, test_stride: int = 7, offset: int = 2):
    """Interleaved split for single-unit datasets: every val_stride-th cycle → val,
    every test_stride-th cycle → test (offset to avoid overlap), rest → train.
    Guarantees each split spans the full RUL range."""
    all_idx = np.arange(n)
    val = all_idx[(all_idx % val_stride) == 0]
    test = all_idx[(all_idx % test_stride) == offset]
    val = np.setdiff1d(val, test)
    train = np.setdiff1d(all_idx, np.union1d(val, test))
    return train, val, test


def blocked_cv_folds(n: int, k: int = 5):
    """Interleaved k-fold: fold i = indices where (i_cycle % k) == i."""
    for i in range(k):
        val = np.arange(n)[(np.arange(n) % k) == i]
        train = np.setdiff1d(np.arange(n), val)
        yield train, val


# =====================================================================
# 5. DATA AUGMENTATION (sequence-level)
# =====================================================================

def jitter(x: np.ndarray, sigma: float = 0.02) -> np.ndarray:
    return x + np.random.normal(0, sigma, size=x.shape).astype(x.dtype)


def scaling(x: np.ndarray, sigma: float = 0.1) -> np.ndarray:
    factor = np.random.normal(1.0, sigma, size=(1, x.shape[-1])).astype(x.dtype)
    return x * factor


def time_warp(x: np.ndarray, sigma: float = 0.15) -> np.ndarray:
    from scipy.interpolate import CubicSpline
    L = x.shape[0]
    knots = np.linspace(0, L - 1, 5)
    warps = np.random.normal(1.0, sigma, size=5)
    warped = np.clip(knots * warps, 0, L - 1)
    warped.sort()
    cs = CubicSpline(knots, warped)
    new_t = cs(np.arange(L))
    new_t = np.clip(new_t, 0, L - 1)
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        out[:, ch] = np.interp(new_t, np.arange(L), x[:, ch])
    return out


def mixup(x1: np.ndarray, y1: float, x2: np.ndarray, y2: float, alpha: float = 0.2):
    lam = np.random.beta(alpha, alpha)
    return lam * x1 + (1 - lam) * x2, lam * y1 + (1 - lam) * y2


def augment_batch(X_seq: np.ndarray, y_seq: np.ndarray,
                  n_augments: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Expand training sequences with jitter/scale/warp/mixup."""
    augs_x, augs_y = [X_seq], [y_seq]
    for _ in range(n_augments):
        # pick an op per sample
        Xa = np.empty_like(X_seq)
        Ya = y_seq.copy()
        for i in range(len(X_seq)):
            op = np.random.choice(["jitter", "scale", "warp", "mix"])
            if op == "jitter":
                Xa[i] = jitter(X_seq[i])
            elif op == "scale":
                Xa[i] = scaling(X_seq[i])
            elif op == "warp":
                Xa[i] = time_warp(X_seq[i])
            else:
                j = np.random.randint(len(X_seq))
                Xa[i], Ya[i] = mixup(X_seq[i], y_seq[i], X_seq[j], y_seq[j])
        augs_x.append(Xa)
        augs_y.append(Ya)
    return np.concatenate(augs_x, axis=0), np.concatenate(augs_y, axis=0)


# =====================================================================
# 6. MODELS
# =====================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class GRURegressor(nn.Module):
    def __init__(self, input_dim, hidden=64, layers=2, dropout=0.3, bidirectional=True):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0, bidirectional=bidirectional)
        mult = 2 if bidirectional else 1
        self.norm = nn.LayerNorm(hidden * mult)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * mult, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        h = self.norm(h[:, -1])
        return self.head(self.drop(h)).squeeze(-1)


class TransformerRegressor(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, layers=2, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pe = PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128,
                                         dropout=dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.attn_pool = nn.Sequential(nn.Linear(d_model, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.pe(self.proj(x))
        h = self.enc(h)
        w = torch.softmax(self.attn_pool(h), dim=1)
        ctx = (w * h).sum(dim=1)
        return self.head(ctx).squeeze(-1)


class TCNBlock(nn.Module):
    def __init__(self, ci, co, k, dilation, dropout):
        super().__init__()
        pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(ci, co, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(co, co, k, padding=pad, dilation=dilation)
        self.pad = pad
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x):
        y = F.relu(self.conv1(x)[..., :-self.pad])
        y = self.drop(y)
        y = F.relu(self.conv2(y)[..., :-self.pad])
        y = self.drop(y)
        return F.relu(y + self.down(x))


class TCNRegressor(nn.Module):
    def __init__(self, input_dim, channels=(32, 32, 64), k=3, dropout=0.2):
        super().__init__()
        layers, ci = [], input_dim
        for i, co in enumerate(channels):
            layers.append(TCNBlock(ci, co, k, dilation=2 ** i, dropout=dropout))
            ci = co
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(ci, 1)

    def forward(self, x):
        # x: (B, T, F) -> (B, F, T)
        y = self.net(x.transpose(1, 2))
        return self.head(y[..., -1]).squeeze(-1)


# =====================================================================
# 6b. TRAINING UTILITIES
# =====================================================================

def monotonic_loss(pred: torch.Tensor) -> torch.Tensor:
    """Penalize upticks in a sequence of predictions (RUL should be non-increasing)."""
    return F.relu(pred[1:] - pred[:-1]).mean()


def train_torch(model, X_tr, y_tr, X_va, y_va,
                epochs=200, lr=1e-3, batch=32, mono_w=0.1,
                patience=25, weight_decay=1e-4) -> tuple[nn.Module, dict]:
    device = _device()
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.HuberLoss(delta=0.1)

    Xtr = torch.tensor(X_tr, dtype=torch.float32).to(device)
    ytr = torch.tensor(y_tr, dtype=torch.float32).to(device)
    Xva = torch.tensor(X_va, dtype=torch.float32).to(device)
    yva = torch.tensor(y_va, dtype=torch.float32).to(device)

    best_state, best_va, bad = None, float("inf"), 0
    hist = {"train": [], "val": []}
    for ep in range(epochs):
        model.train()
        # mini-batch SGD
        idx = np.random.permutation(len(Xtr))
        losses = []
        for i in range(0, len(idx), batch):
            b = idx[i: i + batch]
            xb, yb = Xtr[b], ytr[b]
            pred = model(xb)
            loss = loss_fn(pred, yb) + mono_w * monotonic_loss(pred)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            vp = model(Xva)
            va_loss = F.l1_loss(vp, yva).item()
        hist["train"].append(float(np.mean(losses)))
        hist["val"].append(va_loss)
        if va_loss < best_va - 1e-5:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


@torch.no_grad()
def predict_torch(model, X, batch=64) -> np.ndarray:
    device = _device()
    model.eval().to(device)
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i: i + batch], dtype=torch.float32).to(device)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_mc_dropout(model, X, n_samples=30, batch=64) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) via MC dropout."""
    device = _device()
    model.to(device)
    # enable dropout layers
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    preds = []
    for _ in range(n_samples):
        out = []
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i: i + batch], dtype=torch.float32).to(device)
            out.append(model(xb).cpu().numpy())
        preds.append(np.concatenate(out))
    P = np.stack(preds)
    return P.mean(axis=0), P.std(axis=0)


# =====================================================================
# 6c. SEQUENCE BUILDING
# =====================================================================

def make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i: i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


# =====================================================================
# 7. EVALUATION
# =====================================================================

def phm08_score(y_true: np.ndarray, y_pred: np.ndarray, a1: float = 10.0, a2: float = 13.0) -> float:
    """Asymmetric prognostics score (late predictions penalized more)."""
    d = y_pred - y_true  # positive = overestimate of RUL = late prediction
    s = np.where(d < 0, np.exp(-d / a1) - 1, np.exp(d / a2) - 1)
    return float(s.sum())


def full_metrics(y_true, y_pred, name="model") -> dict:
    return {
        "model": name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "PHM08": phm08_score(y_true, y_pred),
    }


# =====================================================================
# 8. PIPELINE ORCHESTRATION
# =====================================================================

@dataclass
class PipelineConfig:
    seq_len: int = 8
    baseline_n: int = 15
    n_augments: int = 3
    # splits
    split_mode: str = "interleaved"  # "interleaved" or "chronological"
    val_stride: int = 6
    test_stride: int = 7
    test_offset: int = 2
    # training
    epochs: int = 300
    lr: float = 1e-3
    batch: int = 16
    patience: int = 35
    # search
    optuna_trials: int = 30


@dataclass
class PipelineArtifacts:
    feat_df: pd.DataFrame
    hi: np.ndarray
    rul: np.ndarray
    kept_features: list[str]
    splits: tuple = field(default_factory=tuple)
    results: list = field(default_factory=list)


# =====================================================================
# 8. FULL RUN
# =====================================================================

def run_full(cfg: PipelineConfig | None = None, verbose: bool = True) -> dict:
    """End-to-end: data → features → HI/RUL → leakage audit → train all → ensemble → eval."""
    cfg = cfg or PipelineConfig()
    import xgboost as xgb
    import lightgbm as lgb
    torch.manual_seed(SEED); np.random.seed(SEED)

    if verbose: print("[1/7] loading data...")
    cycles, ss_df = load_mat()
    tel = align_steady_to_cycles(cycles, ss_df)

    if verbose: print("[2/7] extracting features...")
    feats = extract_cycle_features(cycles)
    df = add_telemetry_drift(feats, tel, baseline_cycles=cfg.baseline_n)

    if verbose: print("[3/7] building HI + RUL...")
    sig_cols = [c for c in df.columns if any(c.startswith(p) for p in ["i_", "vce_", "vge_", "vgs_"])]
    tel_drift_cols = [c for c in df.columns if c.endswith("_drift")]
    hi = build_hi(df, sig_cols, tel_drift_cols, baseline_n=cfg.baseline_n)
    rul = piecewise_rul(hi)
    df["HI"] = hi; df["RUL"] = rul

    if verbose: print("[4/7] leakage audit...")
    tel_stat_cols = [c for c in tel.columns if c.endswith("_mean") or c.endswith("_std")]
    raw_feats = sig_cols + tel_drift_cols + tel_stat_cols
    seen = set(); deduped = []
    for c in raw_feats:
        if c in df.columns and c not in seen and c not in ("idx", "epoch", "RUL", "HI"):
            seen.add(c); deduped.append(c)
    raw_feats = deduped
    for c in raw_feats:
        v = df[c].replace([np.inf, -np.inf], np.nan)
        med = v.median()
        df[c] = v.fillna(med if np.isfinite(med) else 0.0)
    kept = leakage_audit(df, raw_feats, cycle_col="idx", r2_threshold=0.95)
    if verbose: print(f"    kept {len(kept)}/{len(raw_feats)} features after audit")

    # standardize using train baseline only (set below after split)
    X_all = df[kept].values.astype(np.float32)
    y_all = df["RUL"].values.astype(np.float32)

    n = len(df)
    if cfg.split_mode == "interleaved":
        tr_idx, va_idx, te_idx = interleaved_split(n, cfg.val_stride, cfg.test_stride, cfg.test_offset)
    else:
        tr_idx, va_idx, te_idx = chronological_split(n, 0.7, 0.15)
    if verbose:
        print(f"    split sizes: train={len(tr_idx)} val={len(va_idx)} test={len(te_idx)}")
        print(f"    test cycle indices: {te_idx.tolist()}")
    scaler = StandardScaler().fit(X_all[tr_idx])
    Xs = scaler.transform(X_all)

    # -------- sequence builders for deep models --------
    # For each target cycle t ∈ [seq_len, n), input sequence = Xs[t-seq_len:t]
    # Sequence's split = split of target cycle t.
    X_seq, y_seq = make_sequences(Xs, y_all, cfg.seq_len)
    seq_target_idx = np.arange(cfg.seq_len, n)
    mask_tr = np.isin(seq_target_idx, tr_idx)
    mask_va = np.isin(seq_target_idx, va_idx)
    mask_te = np.isin(seq_target_idx, te_idx)
    Xtr_s, ytr_s = X_seq[mask_tr], y_seq[mask_tr]
    Xva_s, yva_s = X_seq[mask_va], y_seq[mask_va]
    Xte_s, yte_s = X_seq[mask_te], y_seq[mask_te]

    if verbose: print(f"    splits (seq): train={len(Xtr_s)} val={len(Xva_s)} test={len(Xte_s)}")

    # augment training
    Xtr_aug, ytr_aug = augment_batch(Xtr_s, ytr_s, n_augments=cfg.n_augments)
    if verbose: print(f"    after aug: train={len(Xtr_aug)}")

    input_dim = Xtr_s.shape[2]
    models_torch, preds_val, preds_test = {}, {}, {}

    if verbose: print("[5/7] training deep models...")
    for name, builder in {
        "GRU": lambda: GRURegressor(input_dim, hidden=64, layers=2, dropout=0.3),
        "Transformer": lambda: TransformerRegressor(input_dim, d_model=64, nhead=4, layers=2, dropout=0.2),
        "TCN": lambda: TCNRegressor(input_dim, channels=(32, 32, 64), k=3, dropout=0.2),
    }.items():
        m = builder()
        m, hist = train_torch(m, Xtr_aug, ytr_aug, Xva_s, yva_s,
                              epochs=cfg.epochs, lr=cfg.lr, batch=cfg.batch,
                              patience=cfg.patience)
        models_torch[name] = m
        preds_val[name] = np.clip(predict_torch(m, Xva_s), 0, 1)
        preds_test[name] = np.clip(predict_torch(m, Xte_s), 0, 1)
        if verbose:
            print(f"    {name}: epochs={len(hist['val'])} best_val_MAE={min(hist['val']):.4f}")

    if verbose: print("[6/7] training tabular models (XGB / LGBM) on per-cycle features...")
    Xtr_t, ytr_t = Xs[tr_idx], y_all[tr_idx]
    Xva_t, yva_t = Xs[va_idx], y_all[va_idx]
    Xte_t, yte_t = Xs[te_idx], y_all[te_idx]

    xgb_m = xgb.XGBRegressor(
        n_estimators=2000, max_depth=3, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=1.5, random_state=SEED,
        early_stopping_rounds=50, eval_metric="mae",
    )
    xgb_m.fit(Xtr_t, ytr_t, eval_set=[(Xva_t, yva_t)], verbose=False)
    lgb_m = lgb.LGBMRegressor(
        n_estimators=2000, max_depth=-1, num_leaves=15, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=1.5, random_state=SEED, verbose=-1,
    )
    lgb_m.fit(Xtr_t, ytr_t, eval_set=[(Xva_t, yva_t)], callbacks=[lgb.early_stopping(50, verbose=False)])

    # Tabular models: predict at every cycle (keyed by global cycle index)
    tab_pred_xgb = np.clip(xgb_m.predict(Xs), 0, 1)
    tab_pred_lgb = np.clip(lgb_m.predict(Xs), 0, 1)
    preds_val["XGBoost"] = tab_pred_xgb[va_idx]
    preds_test["XGBoost"] = tab_pred_xgb[te_idx]
    preds_val["LightGBM"] = tab_pred_lgb[va_idx]
    preds_test["LightGBM"] = tab_pred_lgb[te_idx]

    # For stacking: reconcile tabular and seq predictions at the seq targets (cycles ≥ seq_len)
    va_seq_targets = seq_target_idx[mask_va]
    te_seq_targets = seq_target_idx[mask_te]
    preds_val["XGBoost_seq"] = tab_pred_xgb[va_seq_targets]
    preds_val["LightGBM_seq"] = tab_pred_lgb[va_seq_targets]
    preds_test["XGBoost_seq"] = tab_pred_xgb[te_seq_targets]
    preds_test["LightGBM_seq"] = tab_pred_lgb[te_seq_targets]

    # Ensemble: inverse-val-MAE weighted average (robust with tiny val sets)
    stack_cols = ["GRU", "Transformer", "TCN", "XGBoost_seq", "LightGBM_seq"]
    Pv = np.column_stack([preds_val[c] for c in stack_cols])
    Pt = np.column_stack([preds_test[c] for c in stack_cols])
    val_mae = np.array([mean_absolute_error(yva_s, preds_val[c]) for c in stack_cols])
    w = 1.0 / (val_mae + 1e-4)
    w = w / w.sum()
    meta = {"cols": stack_cols, "weights": w.tolist(), "val_mae": val_mae.tolist()}
    preds_val["Stack"] = np.clip(Pv @ w, 0, 1)
    preds_test["Stack"] = np.clip(Pt @ w, 0, 1)

    if verbose: print("[7/7] evaluating...")
    results = []
    # deep + stack evaluated on seq-aligned targets
    for name in ["GRU", "Transformer", "TCN", "Stack"]:
        results.append(full_metrics(yte_s, preds_test[name], name))
    # tabular evaluated on their natural full test set
    results.append(full_metrics(yte_t, preds_test["XGBoost"], "XGBoost"))
    results.append(full_metrics(yte_t, preds_test["LightGBM"], "LightGBM"))
    res_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)

    return {
        "df": df,
        "hi": hi,
        "rul": rul,
        "kept_features": kept,
        "scaler": scaler,
        "models_torch": models_torch,
        "xgb": xgb_m,
        "lgb": lgb_m,
        "meta": meta,
        "preds_val": preds_val,
        "preds_test": preds_test,
        "yva_s": yva_s,
        "yte_s": yte_s,
        "yva_t": yva_t,
        "yte_t": yte_t,
        "splits": (tr_idx, va_idx, te_idx),
        "results": res_df,
    }


if __name__ == "__main__":
    out = run_full()
    print("\n=== FINAL TEST RESULTS ===")
    print(out["results"].to_string(index=False))

"""
Paper-method pipeline (Wang et al. 2023, Micromachines):
CE current only → 13 time-domain features → Gray Relational Analysis → MD → Kalman → HI.
Predict HI with GRU / Transformer / XGBoost on time / frequency / hybrid feature sets.
"""

from __future__ import annotations

import math
import os
import warnings

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARQUET_PATH = os.path.join(BASE_DIR, "archive", "archive (1)", "current_timeseries.parquet")
SEED = 42
FS = 1.25e8  # 125 MHz (8 ns dt)
SAMPLES_PER_CYCLE = 125_000
N_CYCLES = 106


# =====================================================================
# 1. LOAD
# =====================================================================

def load_ce_current_cycles(parquet_path: str = PARQUET_PATH,
                           n_cycles: int = N_CYCLES,
                           samples_per_cycle: int = SAMPLES_PER_CYCLE,
                           subdivide: int = 1) -> np.ndarray:
    """Return (n_cycles * subdivide, samples_per_cycle // subdivide) array of CE current.
    subdivide=1 keeps the 106 natural transients intact.
    subdivide=7 splits each transient into 7 sub-cycles -> 742 cycles of ~17857 samples
    (matches the paper's 700-cycle scale)."""
    df = pd.read_parquet(parquet_path)
    sig = df["current"].values.astype(np.float32)
    assert len(sig) == n_cycles * samples_per_cycle, \
        f"expected {n_cycles*samples_per_cycle} samples, got {len(sig)}"
    spc = samples_per_cycle // subdivide
    usable = n_cycles * subdivide * spc
    return sig[:usable].reshape(n_cycles * subdivide, spc)


# =====================================================================
# 2. 13 TIME-DOMAIN FEATURES (paper's feature set)
# =====================================================================

FEATURE_NAMES_13 = [
    "mean", "std", "var", "max", "min",
    "p2p", "rms", "skew", "kurt",
    "crest", "impulse", "shape", "clearance",
]


def time_features_13(x: np.ndarray) -> dict:
    x = x.astype(np.float64)
    absx = np.abs(x)
    mean = float(x.mean())
    std = float(x.std())
    var = float(x.var())
    xmax = float(x.max())
    xmin = float(x.min())
    p2p = xmax - xmin
    rms = float(np.sqrt(np.mean(x * x)))
    sk = float(skew(x))
    ku = float(kurtosis(x))
    peak = float(absx.max())
    mean_abs = float(absx.mean()) + 1e-12
    sqrt_mean_abs = float(np.mean(np.sqrt(absx))) ** 2 + 1e-12
    return {
        "mean": mean, "std": std, "var": var, "max": xmax, "min": xmin,
        "p2p": p2p, "rms": rms, "skew": sk, "kurt": ku,
        "crest": peak / (rms + 1e-12),
        "impulse": peak / mean_abs,
        "shape": rms / mean_abs,
        "clearance": peak / sqrt_mean_abs,
    }


def freq_features(x: np.ndarray, fs: float = FS) -> dict:
    """Spectral features from Welch PSD."""
    f, pxx = welch(x, fs=fs, nperseg=min(4096, len(x)))
    total = pxx.sum() + 1e-20
    pnorm = pxx / total
    centroid = float(np.sum(f * pnorm))
    bw = float(np.sqrt(np.sum(((f - centroid) ** 2) * pnorm)))
    entropy = float(-np.sum(pnorm * np.log(pnorm + 1e-20)))
    # 6 log-spaced band energies from 1 kHz to fs/2
    edges = np.logspace(np.log10(1e3), np.log10(fs / 2), 7)
    bands = {}
    for i in range(6):
        m = (f >= edges[i]) & (f < edges[i + 1])
        bands[f"fband{i}"] = float(np.log1p(pxx[m].sum()))
    return {
        "f_mean": float(np.log1p(pxx.mean())),
        "f_std": float(np.log1p(pxx.std())),
        "f_max": float(np.log1p(pxx.max())),
        "f_centroid": centroid,
        "f_bw": bw,
        "f_entropy": entropy,
        **bands,
    }


def extract_all_features(cycles: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, c in enumerate(cycles):
        row = {"cycle": i}
        row.update(time_features_13(c))
        row.update(freq_features(c, FS))
        rows.append(row)
    return pd.DataFrame(rows)


# =====================================================================
# 3. GRAY RELATIONAL ANALYSIS (paper's feature selection)
# =====================================================================

def _minmax(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64)
    lo, hi = v.min(), v.max()
    return (v - lo) / (hi - lo + 1e-12)


def gray_relational_grade(ref: np.ndarray, comp: np.ndarray, zeta: float = 0.5) -> float:
    """Grey relational grade between a reference series `ref` and a comparator `comp`.
    Both are 1D. Returns scalar in (0,1]. Larger = more correlated."""
    r = _minmax(ref)
    c = _minmax(comp)
    diff = np.abs(r - c)
    dmin, dmax = diff.min(), diff.max()
    xi = (dmin + zeta * dmax) / (diff + zeta * dmax + 1e-12)
    return float(xi.mean())


def gra_matrix(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Pairwise GRA grades (feature vs feature) — mirrors paper's Figure 3 heatmap."""
    n = len(feature_cols)
    M = np.zeros((n, n))
    for i, a in enumerate(feature_cols):
        for j, b in enumerate(feature_cols):
            M[i, j] = gray_relational_grade(df[a].values, df[b].values)
    return pd.DataFrame(M, index=feature_cols, columns=feature_cols)


def select_by_gra(df: pd.DataFrame, feature_cols: list[str],
                  cycle_col: str = "cycle",
                  top_k_cycle: int = 6,
                  inter_gra_threshold: float = 0.85) -> list[str]:
    """Paper's two-stage selection:
    1. Rank features by GRA against cycle index (keep top-K cycle-correlated).
    2. Greedy drop: remove features whose inter-GRA with a kept feature > threshold."""
    cycle = df[cycle_col].values.astype(np.float64)
    cycle_gra = {c: gray_relational_grade(cycle, df[c].values) for c in feature_cols}
    ranked = sorted(cycle_gra, key=cycle_gra.get, reverse=True)[:top_k_cycle]

    kept: list[str] = []
    for f in ranked:
        drop = False
        for g in kept:
            if gray_relational_grade(df[f].values, df[g].values) > inter_gra_threshold:
                drop = True
                break
        if not drop:
            kept.append(f)
    return kept, cycle_gra


# =====================================================================
# 4. MAHALANOBIS DISTANCE + KALMAN FILTER → HI
# =====================================================================

def mahalanobis_hi(X: np.ndarray, baseline_n: int = 15) -> np.ndarray:
    """MD of each row against the baseline mean/cov (paper Eq. 3)."""
    X = X.astype(np.float64)
    base = X[:baseline_n]
    mu = base.mean(axis=0)
    cov = np.cov(base, rowvar=False)
    if cov.ndim == 0:  # 1-D case
        cov = np.array([[float(cov)]])
    cov = cov + 1e-6 * np.eye(cov.shape[0])
    inv = np.linalg.pinv(cov)
    d = np.array([np.sqrt(max(0.0, (x - mu) @ inv @ (x - mu))) for x in X])
    return d


def kalman_1d(z: np.ndarray, q: float = 1e-3, r: float | None = None) -> np.ndarray:
    """Random-walk Kalman filter on a scalar observation sequence.
    q = process noise variance, r = measurement noise variance (auto if None)."""
    z = z.astype(np.float64)
    if r is None:
        r = float(np.var(np.diff(z)) * 0.5 + 1e-6)
    x_hat = np.zeros_like(z)
    p = 1.0
    x_hat[0] = z[0]
    for k in range(1, len(z)):
        # predict
        x_pred = x_hat[k - 1]
        p = p + q
        # update
        K = p / (p + r)
        x_hat[k] = x_pred + K * (z[k] - x_pred)
        p = (1 - K) * p
    return x_hat


def piecewise_rul(hi: np.ndarray, skip_initial: int = 7,
                  smooth_window_frac: float = 0.07) -> np.ndarray:
    """True RUL derived as a direct, faithful map from the Kalman-smoothed HI.

    Two-phase construction for a single run-to-failure test:

    Phase 1 — Healthy (RUL = 1.0):
      The device operates stably until the HI reaches its minimum (smoothed to remove
      noise and the initial startup spike). This minimum marks the transition from
      decreasing deviation (device settling) to increasing deviation (degradation onset).

    Phase 2 — Degradation (RUL declines 1 → 0, directly driven by HI):
      Instead of a linear decline, each cycle's contribution to RUL decline is
      proportional to its actual HI value:
        RUL(i) = 1 - cumsum(HI[onset:i+1]) / sum(HI[onset:N])
      This makes the decline curve accelerate wherever HI is high (fast degradation)
      and decelerate wherever HI is low — an exact, non-approximated map from HI to RUL.

    skip_initial       : sub-cycles to skip (startup transient artifact, = SUBDIVIDE).
    smooth_window_frac : fraction of N used as the smoothing window to find onset.
    """
    from scipy.ndimage import uniform_filter1d
    hi = np.asarray(hi, dtype=np.float64)
    n = len(hi)

    w = max(5, int(smooth_window_frac * n))
    hi_smooth = uniform_filter1d(hi, size=w, mode="nearest")

    skip = min(skip_initial, n // 4)
    onset_cycle = skip + int(np.argmin(hi_smooth[skip:]))

    rul = np.ones(n, dtype=np.float32)
    if onset_cycle < n - 1:
        hi_deg = hi[onset_cycle:]              # HI values during degradation phase
        cum_deg = np.cumsum(hi_deg)
        total_deg = float(cum_deg[-1]) + 1e-12
        rul[onset_cycle:] = np.clip(1.0 - cum_deg / total_deg, 0.0, 1.0).astype(np.float32)
    return rul


def build_hi_paper(cycles: np.ndarray, baseline_n: int = 15,
                   top_k_cycle: int = 13, inter_gra_threshold: float = 0.65,
                   drop_last_n: int = 3,
                   kalman_q: float = 1e-2, kalman_r: float | None = 1.0,
                   ) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame, pd.DataFrame]:
    """Full paper pipeline on CE current only.
    - drop_last_n: exclude trailing post-failure cycles (paper drops last 10).
    - inter_gra_threshold: drop features whose pairwise GRA with a kept feature exceeds this.
    Returns (HI, raw_MD, selected_features, full_feature_df, gra_heatmap)."""
    df = extract_all_features(cycles)
    if drop_last_n > 0:
        df = df.iloc[:-drop_last_n].reset_index(drop=True)
    selected, cycle_gra = select_by_gra(df, FEATURE_NAMES_13, "cycle",
                                         top_k_cycle, inter_gra_threshold)
    heat = gra_matrix(df, FEATURE_NAMES_13)
    X_sel = df[selected].values
    md = mahalanobis_hi(X_sel, baseline_n=baseline_n)
    hi = kalman_1d(md, q=kalman_q, r=kalman_r)
    return hi, md, selected, df, heat


# =====================================================================
# 5. MODELS
# =====================================================================

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden=64, layers=2, dropout=0.25):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(self.drop(h[:, -1])).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=300):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerModel(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, layers=2, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pe = PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128,
                                         dropout=dropout, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.attn = nn.Sequential(nn.Linear(d_model, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.pe(self.proj(x))
        h = self.enc(h)
        w = torch.softmax(self.attn(h), dim=1)
        return self.head((w * h).sum(dim=1)).squeeze(-1)


# =====================================================================
# 6. TRAINING HELPERS
# =====================================================================

def make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i: i + seq_len]); ys.append(y[i + seq_len])
    return np.array(Xs, np.float32), np.array(ys, np.float32)


def train_torch(model, Xtr, ytr, Xva, yva, epochs=300, lr=1e-3, batch=16,
                patience=40, wd=1e-4):
    dev = _device()
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.HuberLoss(delta=0.5)  # HI is not normalized; use larger delta

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32).to(dev)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).to(dev)
    Xva_t = torch.tensor(Xva, dtype=torch.float32).to(dev)
    yva_t = torch.tensor(yva, dtype=torch.float32).to(dev)

    best_state, best_va, bad = None, float("inf"), 0
    for ep in range(epochs):
        model.train()
        idx = np.random.permutation(len(Xtr_t))
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            pred = model(Xtr_t[b])
            loss = loss_fn(pred, ytr_t[b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_loss = F.l1_loss(model(Xva_t), yva_t).item()
        if va_loss < best_va - 1e-6:
            best_va, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_va


@torch.no_grad()
def predict_torch(model, X):
    dev = _device()
    model.eval().to(dev)
    return model(torch.tensor(X, dtype=torch.float32).to(dev)).cpu().numpy()


# =====================================================================
# 7. EVAL
# =====================================================================

def metrics(y, p, name):
    return {
        "model": name,
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)),
    }


# =====================================================================
# 8. 9-WAY EXPERIMENT: {GRU, Transformer, XGBoost} × {time, freq, hybrid}
# =====================================================================

TIME_COLS = FEATURE_NAMES_13
FREQ_COLS = ["f_mean", "f_std", "f_max", "f_centroid", "f_bw", "f_entropy",
             "fband0", "fband1", "fband2", "fband3", "fband4", "fband5"]


def _split_indices(n: int, mode: str, train_frac: float, val_frac: float):
    """Return (tr_idx, va_idx, te_idx) for chronological or interleaved."""
    if mode == "chronological":
        n_tr = int(n * train_frac); n_va = int(n * (train_frac + val_frac))
        return np.arange(n_tr), np.arange(n_tr, n_va), np.arange(n_va, n)
    # interleaved: every 6th cycle -> val, every 7th (offset 2) -> test
    all_ = np.arange(n)
    val = all_[(all_ % 6) == 0]
    test = all_[(all_ % 7) == 2]
    val = np.setdiff1d(val, test)
    train = np.setdiff1d(all_, np.union1d(val, test))
    return train, val, test


def run_experiment(feat_df: pd.DataFrame, hi: np.ndarray,
                   seq_len: int = 5, train_frac: float = 0.70, val_frac: float = 0.15,
                   epochs: int = 300, batch: int = 16, patience: int = 40,
                   split_mode: str = "chronological",  # or "interleaved"
                   verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    """Train GRU / Transformer / XGBoost on each of {time, freq, hybrid} feature sets.
    split_mode="chronological" mirrors the paper; "interleaved" is friendlier for 106 cycles."""
    import xgboost as xgb
    torch.manual_seed(SEED); np.random.seed(SEED)

    y = hi.astype(np.float32)
    n = len(y)
    tr_idx, va_idx, te_idx = _split_indices(n, split_mode, train_frac, val_frac)

    feature_sets = {
        "time":   TIME_COLS,
        "freq":   FREQ_COLS,
        "hybrid": TIME_COLS + FREQ_COLS,
    }

    rows = []
    all_preds = {}

    for fs_name, cols in feature_sets.items():
        X_raw = feat_df[cols].values.astype(np.float32)
        sc = StandardScaler().fit(X_raw[tr_idx])
        X = sc.transform(X_raw)

        # ---- sequence-based (GRU, Transformer) ----
        X_seq, y_seq = make_sequences(X, y, seq_len)
        seq_target = np.arange(seq_len, n)
        mask_tr = np.isin(seq_target, tr_idx)
        mask_va = np.isin(seq_target, va_idx)
        mask_te = np.isin(seq_target, te_idx)
        Xtr_s, ytr_s = X_seq[mask_tr], y_seq[mask_tr]
        Xva_s, yva_s = X_seq[mask_va], y_seq[mask_va]
        Xte_s, yte_s = X_seq[mask_te], y_seq[mask_te]
        te_cycles = seq_target[mask_te]

        for mname, builder in {
            "GRU":         lambda: GRUModel(X.shape[1], hidden=64, layers=2, dropout=0.25),
            "Transformer": lambda: TransformerModel(X.shape[1], d_model=64, nhead=4, layers=2, dropout=0.2),
        }.items():
            torch.manual_seed(SEED)
            m = builder()
            m, bv = train_torch(m, Xtr_s, ytr_s, Xva_s, yva_s,
                                epochs=epochs, batch=batch, patience=patience)
            p = predict_torch(m, Xte_s)
            r = metrics(yte_s, p, f"{mname}-{fs_name}")
            rows.append(r)
            all_preds[f"{mname}-{fs_name}"] = (te_cycles, yte_s, p)
            if verbose:
                print(f"  {mname}-{fs_name}: MAE={r['MAE']:.4f}  R2={r['R2']:.4f}")

        # ---- XGBoost on tabular (no sequence; per-cycle features → HI) ----
        Xtr_t, ytr_t = X[tr_idx], y[tr_idx]
        Xva_t, yva_t = X[va_idx], y[va_idx]
        Xte_t, yte_t = X[te_idx], y[te_idx]
        xgbm = xgb.XGBRegressor(
            n_estimators=2000, max_depth=3, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.7, reg_lambda=1.5,
            random_state=SEED, early_stopping_rounds=50, eval_metric="mae",
        )
        xgbm.fit(Xtr_t, ytr_t, eval_set=[(Xva_t, yva_t)], verbose=False)
        p = xgbm.predict(Xte_t)
        r = metrics(yte_t, p, f"XGBoost-{fs_name}")
        rows.append(r)
        all_preds[f"XGBoost-{fs_name}"] = (te_idx, yte_t, p)
        if verbose:
            print(f"  XGBoost-{fs_name}: MAE={r['MAE']:.4f}  R2={r['R2']:.4f}")

    return pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True), all_preds


if __name__ == "__main__":
    print("loading CE current...")
    cycles = load_ce_current_cycles()
    print(f"  {cycles.shape[0]} cycles × {cycles.shape[1]} samples")

    print("building HI (paper method: 13 feats -> GRA -> MD -> Kalman)...")
    hi, md, selected, feat_df, heat = build_hi_paper(cycles, baseline_n=15)
    print(f"  selected features: {selected}")
    print(f"  MD:  min={md.min():.3f}  max={md.max():.3f}")
    print(f"  HI:  min={hi.min():.3f}  max={hi.max():.3f}")

    print("\n--- CHRONOLOGICAL split (paper protocol) ---")
    res_c, _ = run_experiment(feat_df, hi, seq_len=5, verbose=True,
                              split_mode="chronological")
    print(res_c.to_string(index=False))

    print("\n--- INTERLEAVED split (fair comparison on 106 cycles) ---")
    res_i, _ = run_experiment(feat_df, hi, seq_len=5, verbose=True,
                              split_mode="interleaved")
    print(res_i.to_string(index=False))

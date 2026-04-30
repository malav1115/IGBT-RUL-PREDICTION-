"""Build the new besttt.ipynb notebook per the approved plan."""
import nbformat as nbf
import os

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))

# ---------------- 1. Imports & Configuration ----------------
md("""# IGBT RUL Prediction Pipeline — Upgraded

End-to-end pipeline: CE current signal -> 14 time/frequency features per cycle -> Mahalanobis Distance Health Indicator -> Remaining Useful Life (RUL) target -> **5 models** (GRU, Transformer, TCN, XGBoost, LightGBM) tuned with **Optuna** on the interleaved-val MAE -> **5-stage post-processing chain** (Isotonic -> Quantile Mapping -> Trend Extrapolation -> Monotone Floor -> Inverse-MAE-weighted Ensemble) -> MC-dropout uncertainty -> PHM08 score.

**Sections:**
1. Imports & Configuration
2. Data Loading & Cycle Segmentation
3. Feature Engineering (14 features)
4. Leakage Audit
5. Health Indicator & RUL Construction
6. Train / Val / Test Splits (Interleaved + Chronological)
7. Augmentation Functions
8. Model Definitions (GRU, Transformer, TCN, XGBoost, LightGBM)
9. Optuna Hyperparameter Search
10. Final Training of Best Models (both splits)
11. Post-Processing Chain
12. MC-Dropout Uncertainty
13. Results & Comparison
""")

md("## 1. Imports & Configuration")

code(r'''import os, warnings, math, time, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from scipy.stats import skew, kurtosis as sp_kurtosis
from scipy.signal import savgol_filter, welch
from scipy.fft import fft
from scipy.interpolate import CubicSpline
from xgboost import XGBRegressor
import lightgbm as lgb

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

SEED          = 42
NUM_CYCLES    = 500
TRAIN_FRAC    = 0.70
VAL_FRAC      = 0.15
OPTUNA_TRIALS = 50
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

_LOCAL  = os.path.join("archive", "archive (1)", "current_timeseries.parquet")
_KAGGLE = "/kaggle/input/datasets/malavanand/dataset/archive (1)/current_timeseries.parquet"
DATA_PATH = _LOCAL if os.path.exists(_LOCAL) else _KAGGLE

T_START = time.time()

print(f"Device : {DEVICE}")
print(f"Data   : {DATA_PATH}")
print(f"Torch  : {torch.__version__}  |  Optuna: {optuna.__version__}  |  LightGBM: {lgb.__version__}")
''')

# ---------------- 2. Data Loading & Cycle Segmentation ----------------
md("""## 2. Data Loading & Cycle Segmentation

The raw signal (~13.25 M samples) is divided into **500 equal windows** - each window is one "cycle" used for feature extraction.""")

code(r'''df_raw = pd.read_parquet(DATA_PATH)
signal = df_raw["current"].values.astype(np.float64)
window = len(signal) // NUM_CYCLES

print(f"Total samples : {len(signal):,}")
print(f"Cycles        : {NUM_CYCLES}")
print(f"Window size   : {window} samples/cycle")

fig, axes = plt.subplots(1, 2, figsize=(13, 3))
axes[0].plot(signal[:window], linewidth=0.8)
axes[0].set_title("First cycle (raw CE current)"); axes[0].set_xlabel("Sample")
axes[1].plot(signal[-window:], linewidth=0.8, color="tomato")
axes[1].set_title("Last cycle (raw CE current)"); axes[1].set_xlabel("Sample")
plt.tight_layout(); plt.show()
''')

# ---------------- 3. Feature Engineering (14 features) ----------------
md("""## 3. Feature Engineering (14 features)

Seven time-domain and seven frequency-domain features per cycle.

**Time-domain:** `rms`, `peak`, `p2p`, `crest_factor`, `impulse_factor`, `shape_factor`, `clearance_factor`.
**Frequency-domain:** `fft_mean`, `fft_std`, `f_centroid`, `f_bandwidth`, `fband_low`, `fband_mid`, `fband_high` (from Welch PSD; 3 log-spaced band energies).

MD-derived and position-based features are *excluded* to prevent target leakage.""")

code(r'''def extract_features(chunk, fs=1.0):
    x = chunk.astype(np.float64)
    # Time-domain (7)
    rms   = float(np.sqrt(np.mean(x ** 2)))
    peak  = float(np.max(np.abs(x)))
    p2p   = float(x.max() - x.min())
    mean_abs = float(np.mean(np.abs(x))) + 1e-12
    crest = peak / (rms + 1e-12)
    impulse = peak / mean_abs
    shape   = rms / mean_abs
    clearance = peak / ((np.mean(np.sqrt(np.abs(x))) ** 2) + 1e-12)

    # Frequency-domain (7) via Welch PSD + band energies
    nperseg = min(1024, len(x))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg)
    psd = np.asarray(psd, dtype=np.float64)
    psd_sum = psd.sum() + 1e-20
    pn = psd / psd_sum
    fft_mean = float(np.log1p(psd.mean()))
    fft_std  = float(np.log1p(psd.std()))
    f_centroid  = float((freqs * pn).sum())
    f_bandwidth = float(np.sqrt(((freqs - f_centroid) ** 2 * pn).sum()))
    # 3 log-spaced band energies
    fmin = max(freqs[1], 1e-6)
    fmax = freqs[-1]
    edges = np.logspace(np.log10(fmin), np.log10(fmax), 4)
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (freqs >= lo) & (freqs < hi)
        bands.append(float(np.log1p(psd[mask].sum())))
    return {
        "rms": rms, "peak": peak, "p2p": p2p,
        "crest_factor": float(crest), "impulse_factor": float(impulse),
        "shape_factor": float(shape), "clearance_factor": float(clearance),
        "fft_mean": fft_mean, "fft_std": fft_std,
        "f_centroid": f_centroid, "f_bandwidth": f_bandwidth,
        "fband_low": bands[0], "fband_mid": bands[1], "fband_high": bands[2],
    }

records = []
for i in range(NUM_CYCLES):
    chunk = signal[i * window : (i + 1) * window]
    records.append(extract_features(chunk))

feat_df_full = pd.DataFrame(records)
ALL_FEATURES = list(feat_df_full.columns)
print(f"Feature matrix: {feat_df_full.shape}")
print(feat_df_full.describe().round(4).T[["mean", "std", "min", "max"]])

fig, axes = plt.subplots(2, 7, figsize=(18, 5))
for ax, col in zip(axes.flat, ALL_FEATURES):
    ax.plot(feat_df_full[col], linewidth=0.8)
    ax.set_title(col, fontsize=9); ax.set_xlabel("Cycle")
plt.suptitle("Raw 14 features over cycles", y=1.01)
plt.tight_layout(); plt.show()
''')

# ---------------- 4. Leakage Audit ----------------
md("""## 4. Leakage Audit

For each feature, fit a linear regression of `feature ~ cycle_idx`. If R² > 0.95, the feature is essentially a position encoding and is dropped. This mirrors `rul_pipeline.leakage_audit` but with a stricter threshold (0.95 per the plan).""")

code(r'''def leakage_audit(df: pd.DataFrame, feature_cols, cycle_col="idx", r2_threshold=0.95):
    t = df[cycle_col].values.reshape(-1, 1)
    keep, dropped = [], []
    for c in feature_cols:
        y = df[c].values.astype(np.float64)
        if not np.isfinite(y).all() or np.std(y) < 1e-10:
            dropped.append((c, float("nan")))
            continue
        r2 = LinearRegression().fit(t, y).score(t, y)
        if r2 < r2_threshold:
            keep.append(c);
        else:
            dropped.append((c, float(r2)))
    return keep, dropped

feat_df_full["idx"] = np.arange(len(feat_df_full))
FEATURE_COLS, DROPPED = leakage_audit(feat_df_full, ALL_FEATURES, "idx", r2_threshold=0.95)

print(f"Kept {len(FEATURE_COLS)}/{len(ALL_FEATURES)} features after leakage audit (R2 vs cycle_idx < 0.95)")
print("Per-feature R2 vs cycle index:")
for c in ALL_FEATURES:
    r2 = LinearRegression().fit(feat_df_full[["idx"]].values, feat_df_full[c].values).score(
        feat_df_full[["idx"]].values, feat_df_full[c].values)
    flag = "KEEP" if c in FEATURE_COLS else "DROP"
    print(f"  [{flag}] {c:<20s} R2={r2:.4f}")

feat_df = feat_df_full[FEATURE_COLS].copy()
print(f"\nFinal feature matrix: {feat_df.shape}")
''')

# ---------------- 5. HI & RUL ----------------
md("""## 5. Health Indicator & RUL Construction

1. Mahalanobis Distance (MD) of each cycle vs. the first-80-cycle healthy baseline.
2. Savitzky-Golay smoothing (window=81, poly=3).
3. Normalise to [0, 1].
4. **RUL = 1 - normalise(savgol(MD))** — unchanged from the prior notebook.""")

code(r'''sc_md = StandardScaler()
X_all = sc_md.fit_transform(feat_df[FEATURE_COLS].values)

BASELINE_N = 80
base   = X_all[:BASELINE_N]
mu     = base.mean(axis=0)
cov    = np.cov(base, rowvar=False) + 1e-6 * np.eye(base.shape[1])
inv_cov = np.linalg.pinv(cov)

md_raw = np.array([float(np.sqrt(np.clip((x - mu) @ inv_cov @ (x - mu), 0, None))) for x in X_all])

hi = savgol_filter(md_raw, window_length=81, polyorder=3)
hi = np.clip(hi, 0, None)
hi_norm = (hi - hi.min()) / (hi.max() - hi.min() + 1e-12)
rul = np.clip(1.0 - hi_norm, 0.0, 1.0)
rul = savgol_filter(rul, window_length=51, polyorder=3)
rul = np.clip(rul, 0.0, 1.0)

feat_df["MD"]  = md_raw
feat_df["HI"]  = hi
feat_df["RUL"] = rul

fig, axes = plt.subplots(1, 3, figsize=(14, 3))
axes[0].plot(md_raw, linewidth=0.9); axes[0].set_title("Raw Mahalanobis Distance"); axes[0].set_xlabel("Cycle")
axes[1].plot(hi, linewidth=1.2, color="steelblue"); axes[1].set_title("Health Indicator (smoothed MD)"); axes[1].set_xlabel("Cycle")
axes[2].plot(rul, linewidth=1.5, color="crimson"); axes[2].set_title("True RUL (1 - norm HI)"); axes[2].set_xlabel("Cycle"); axes[2].set_ylabel("RUL")
plt.tight_layout(); plt.show()
print(f"RUL range: [{rul.min():.3f}, {rul.max():.3f}]")
''')

# ---------------- 6. Splits ----------------
md("""## 6. Train / Val / Test Splits — Interleaved + Chronological

- **Interleaved** (primary, realistic estimate): every 7th cycle (offset=2) -> test, every 6th cycle -> val (dedup from test), rest -> train. Each split spans the full RUL range.
- **Chronological** (hard-mode extrapolation): 70/15/15 chronological.

Optuna optimises on the **interleaved val MAE**. Final models are trained separately on each split.""")

code(r'''def interleaved_split(n, val_stride=6, test_stride=7, offset=2):
    all_idx = np.arange(n)
    test = all_idx[(all_idx % test_stride) == offset]
    val  = all_idx[(all_idx % val_stride) == 0]
    val  = np.setdiff1d(val, test)
    train = np.setdiff1d(all_idx, np.union1d(val, test))
    return train, val, test

def chronological_split(n, train_frac=0.70, val_frac=0.15):
    tr = int(n * train_frac)
    va = int(n * (train_frac + val_frac))
    return np.arange(tr), np.arange(tr, va), np.arange(va, n)

N = NUM_CYCLES
inter_tr, inter_va, inter_te = interleaved_split(N)
chrono_tr, chrono_va, chrono_te = chronological_split(N)

print(f"Interleaved  | train={len(inter_tr)}  val={len(inter_va)}  test={len(inter_te)}")
print(f"Chronological| train={len(chrono_tr)}  val={len(chrono_va)}  test={len(chrono_te)}")

y_rul = feat_df["RUL"].values.astype(np.float32)

# per-split feature scalers (fit on train only)
def fit_scaler(tr_idx):
    return StandardScaler().fit(feat_df[FEATURE_COLS].values[tr_idx])

sc_inter  = fit_scaler(inter_tr)
sc_chrono = fit_scaler(chrono_tr)
X_inter  = sc_inter.transform(feat_df[FEATURE_COLS].values).astype(np.float32)
X_chrono = sc_chrono.transform(feat_df[FEATURE_COLS].values).astype(np.float32)

# Visualise the two splits on the RUL curve
fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
for ax, (tr, va, te, name) in zip(
    axes,
    [(inter_tr, inter_va, inter_te, "Interleaved"),
     (chrono_tr, chrono_va, chrono_te, "Chronological")],
):
    ax.plot(rul, "k", linewidth=1.2)
    ax.scatter(tr, rul[tr], s=8, c="green",  alpha=0.5, label=f"train ({len(tr)})")
    ax.scatter(va, rul[va], s=12, c="orange", alpha=0.8, label=f"val ({len(va)})")
    ax.scatter(te, rul[te], s=12, c="red",    alpha=0.8, label=f"test ({len(te)})")
    ax.set_ylabel("RUL"); ax.set_title(f"{name} split"); ax.legend(fontsize=8, loc="lower left")
axes[-1].set_xlabel("Cycle")
plt.tight_layout(); plt.show()
''')

# ---------------- 7. Augmentation ----------------
md("""## 7. Augmentation Functions

Sequence-level augmentations (`jitter`, `scaling`, `time_warp`, `mixup`) copied from `rul_pipeline.py`. Applied only to sequence-model training (GRU / Transformer / TCN), not to tabular XGB/LGBM. `n_augments=2` -> 3× training data.""")

code(r'''def jitter(x, sigma=0.02):
    return x + np.random.normal(0, sigma, size=x.shape).astype(x.dtype)

def scaling(x, sigma=0.1):
    factor = np.random.normal(1.0, sigma, size=(1, x.shape[-1])).astype(x.dtype)
    return x * factor

def time_warp(x, sigma=0.15):
    L = x.shape[0]
    knots = np.linspace(0, L - 1, 5)
    warps = np.random.normal(1.0, sigma, size=5)
    warped = np.clip(knots * warps, 0, L - 1); warped.sort()
    cs = CubicSpline(knots, warped)
    new_t = np.clip(cs(np.arange(L)), 0, L - 1)
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        out[:, ch] = np.interp(new_t, np.arange(L), x[:, ch])
    return out

def mixup(x1, y1, x2, y2, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    return lam * x1 + (1 - lam) * x2, lam * y1 + (1 - lam) * y2

def augment_batch(X_seq, y_seq, n_augments=2):
    augs_x, augs_y = [X_seq], [y_seq]
    for _ in range(n_augments):
        Xa = np.empty_like(X_seq); Ya = y_seq.copy()
        for i in range(len(X_seq)):
            op = np.random.choice(["jitter", "scale", "warp", "mix"])
            if op == "jitter":   Xa[i] = jitter(X_seq[i])
            elif op == "scale":  Xa[i] = scaling(X_seq[i])
            elif op == "warp":   Xa[i] = time_warp(X_seq[i])
            else:
                j = np.random.randint(len(X_seq))
                Xa[i], Ya[i] = mixup(X_seq[i], y_seq[i], X_seq[j], y_seq[j])
        augs_x.append(Xa); augs_y.append(Ya)
    return np.concatenate(augs_x, 0), np.concatenate(augs_y, 0)

def make_seqs_by_idx(X, y, seq_len, idx_range):
    """Return sequences whose target index belongs to idx_range (supports non-contiguous indices)."""
    idx_set = set(int(i) for i in idx_range)
    Xs, ys, ts = [], [], []
    for i in range(len(X) - seq_len):
        t = i + seq_len
        if t in idx_set:
            Xs.append(X[i:i+seq_len]); ys.append(y[t]); ts.append(t)
    if len(Xs) == 0:
        return (np.empty((0, seq_len, X.shape[1]), np.float32),
                np.empty((0,), np.float32), np.empty((0,), np.int64))
    return (np.array(Xs, np.float32), np.array(ys, np.float32), np.array(ts, np.int64))

print("Augmentation functions ready.")
''')

# ---------------- 8. Model defs ----------------
md("""## 8. Model Definitions

- **GRU** — bidirectional, last-step read-out.
- **Transformer** — encoder with attention pooling.
- **TCN** — dilated causal temporal conv (from `rul_pipeline.TCNRegressor`).
- **XGBoost** — per-cycle tabular regressor.
- **LightGBM** — per-cycle tabular regressor with early stopping.

Training utilities below: weighted Huber loss (2× weight where true RUL < 0.3), monotonicity penalty with tunable weight, AdamW + cosine schedule + early stopping, MC-dropout inference.""")

code(r'''class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class GRURegressor(nn.Module):
    def __init__(self, input_dim, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0, bidirectional=True)
        self.norm = nn.LayerNorm(hidden * 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 2, 1)
    def forward(self, x):
        h, _ = self.gru(x)
        return self.head(self.drop(self.norm(h[:, -1]))).squeeze(-1)


class TransformerRegressor(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, layers=2, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pe   = PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=d_model * 2,
                                         dropout=dropout, batch_first=True, activation="gelu")
        self.enc  = nn.TransformerEncoder(enc, layers)
        self.attn = nn.Sequential(nn.Linear(d_model, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Linear(d_model, 1)
    def forward(self, x):
        h = self.pe(self.proj(x))
        h = self.enc(h)
        w = torch.softmax(self.attn(h), dim=1)
        return self.head((w * h).sum(dim=1)).squeeze(-1)


class TCNBlock(nn.Module):
    def __init__(self, ci, co, k, dilation, dropout):
        super().__init__()
        pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(ci, co, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(co, co, k, padding=pad, dilation=dilation)
        self.pad   = pad
        self.drop  = nn.Dropout(dropout)
        self.down  = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()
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
        y = self.net(x.transpose(1, 2))
        return self.head(y[..., -1]).squeeze(-1)


def monotonic_loss(pred):
    return F.relu(pred[1:] - pred[:-1]).mean()


def weighted_huber(pred, target, delta=0.1, end_weight=2.0, end_thresh=0.3):
    """Huber loss with 2x weight where true RUL < end_thresh."""
    diff = pred - target
    abs_d = diff.abs()
    quad = torch.minimum(abs_d, torch.tensor(delta, device=pred.device))
    lin  = abs_d - quad
    loss = 0.5 * quad * quad + delta * lin
    w = torch.where(target < end_thresh,
                    torch.tensor(end_weight, device=pred.device),
                    torch.tensor(1.0, device=pred.device))
    return (loss * w).mean()


def train_torch(model, X_tr, y_tr, X_va, y_va, epochs=200, lr=1e-3, batch=32,
                mono_w=0.1, patience=25, weight_decay=1e-4):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32).to(DEVICE)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32).to(DEVICE)
    Xva_t = torch.tensor(X_va, dtype=torch.float32).to(DEVICE)
    yva_t = torch.tensor(y_va, dtype=torch.float32).to(DEVICE)

    best_state, best_va, bad = None, float("inf"), 0
    for ep in range(epochs):
        model.train()
        idx = np.random.permutation(len(Xtr_t))
        for i in range(0, len(idx), batch):
            b = idx[i:i+batch]
            p = model(Xtr_t[b])
            loss = weighted_huber(p, ytr_t[b]) + mono_w * monotonic_loss(p)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va = F.l1_loss(model(Xva_t), yva_t).item()
        if va < best_va - 1e-5:
            best_va, bad = va, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_va


@torch.no_grad()
def infer_torch(model, X, batch=64):
    model.eval().to(DEVICE)
    out = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i:i+batch], dtype=torch.float32).to(DEVICE)
        out.append(model(xb).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0,), np.float32)


@torch.no_grad()
def predict_mc_dropout(model, X, n_samples=30, batch=64):
    model.to(DEVICE)
    for m in model.modules():
        if isinstance(m, nn.Dropout): m.train()
    preds = []
    for _ in range(n_samples):
        out = []
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i:i+batch], dtype=torch.float32).to(DEVICE)
            out.append(model(xb).cpu().numpy())
        preds.append(np.concatenate(out))
    P = np.stack(preds)
    return P.mean(axis=0), P.std(axis=0)


def phm08_score(y_true, y_pred, a1=10.0, a2=13.0):
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / a1) - 1, np.exp(d / a2) - 1)))


def full_metrics(y_true, y_pred):
    return {
        "MAE":   float(mean_absolute_error(y_true, y_pred)),
        "RMSE":  float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2":    float(r2_score(y_true, y_pred)),
        "PHM08": phm08_score(y_true, y_pred),
    }

print("Models and training utilities ready.")
''')

# ---------------- 9. Optuna ----------------
md("""## 9. Optuna Hyperparameter Search (50 trials × 5 models)

- Sampler: `TPESampler(seed=42)`. Pruner: `MedianPruner`.
- Objective: **interleaved-val MAE** (the trustworthy signal).
- Per-trial budget: 60 epochs, patience 10. Final training: 200 epochs, patience 25.
- Sequence models receive augmentation during training (`n_augments=2`).""")

code(r'''# For Optuna, use the INTERLEAVED split features
X_OPT   = X_inter
tr_OPT  = inter_tr
va_OPT  = inter_va
te_OPT  = inter_te

X_tr_tab_opt, y_tr_tab_opt = X_OPT[tr_OPT], y_rul[tr_OPT]
X_va_tab_opt, y_va_tab_opt = X_OPT[va_OPT], y_rul[va_OPT]


def _prep_seq(X, y, seq_len, tr_i, va_i, augment=True):
    Xtr, ytr, _ = make_seqs_by_idx(X, y, seq_len, tr_i)
    Xva, yva, _ = make_seqs_by_idx(X, y, seq_len, va_i)
    if len(Xtr) == 0 or len(Xva) == 0:
        return None
    if augment:
        Xtr, ytr = augment_batch(Xtr, ytr, n_augments=2)
    return Xtr, ytr, Xva, yva


def gru_objective(trial):
    hidden  = trial.suggest_int("hidden", 32, 128, step=32)
    layers  = trial.suggest_int("layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.1, 0.4)
    lr      = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    seq_len = trial.suggest_categorical("seq_len", [20, 30, 40, 60])
    batch   = trial.suggest_categorical("batch", [16, 32, 64])
    wd      = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    mono_w  = trial.suggest_float("mono_w", 0.05, 0.3)
    prep = _prep_seq(X_OPT, y_rul, seq_len, tr_OPT, va_OPT, augment=True)
    if prep is None: return float("inf")
    Xtr, ytr, Xva, yva = prep
    torch.manual_seed(SEED)
    m = GRURegressor(X_OPT.shape[1], hidden, layers, dropout)
    _, va = train_torch(m, Xtr, ytr, Xva, yva, epochs=60, lr=lr, batch=batch,
                        mono_w=mono_w, patience=10, weight_decay=wd)
    return va


def tfm_objective(trial):
    d_model = trial.suggest_categorical("d_model", [32, 64, 128])
    nhead   = trial.suggest_categorical("nhead", [2, 4])
    layers  = trial.suggest_int("layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.05, 0.3)
    lr      = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    seq_len = trial.suggest_categorical("seq_len", [20, 30, 40, 60])
    batch   = trial.suggest_categorical("batch", [16, 32])
    wd      = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    mono_w  = trial.suggest_float("mono_w", 0.05, 0.3)
    if d_model % nhead != 0: return float("inf")
    prep = _prep_seq(X_OPT, y_rul, seq_len, tr_OPT, va_OPT, augment=True)
    if prep is None: return float("inf")
    Xtr, ytr, Xva, yva = prep
    torch.manual_seed(SEED)
    m = TransformerRegressor(X_OPT.shape[1], d_model, nhead, layers, dropout)
    _, va = train_torch(m, Xtr, ytr, Xva, yva, epochs=60, lr=lr, batch=batch,
                        mono_w=mono_w, patience=10, weight_decay=wd)
    return va


def tcn_objective(trial):
    c1      = trial.suggest_categorical("c1", [16, 32, 64])
    c2      = trial.suggest_categorical("c2", [16, 32, 64])
    c3      = trial.suggest_categorical("c3", [32, 64, 128])
    k       = trial.suggest_categorical("k", [2, 3, 5])
    dropout = trial.suggest_float("dropout", 0.05, 0.3)
    lr      = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    seq_len = trial.suggest_categorical("seq_len", [20, 30, 40, 60])
    batch   = trial.suggest_categorical("batch", [16, 32])
    wd      = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
    mono_w  = trial.suggest_float("mono_w", 0.05, 0.3)
    prep = _prep_seq(X_OPT, y_rul, seq_len, tr_OPT, va_OPT, augment=True)
    if prep is None: return float("inf")
    Xtr, ytr, Xva, yva = prep
    torch.manual_seed(SEED)
    m = TCNRegressor(X_OPT.shape[1], channels=(c1, c2, c3), k=k, dropout=dropout)
    _, va = train_torch(m, Xtr, ytr, Xva, yva, epochs=60, lr=lr, batch=batch,
                        mono_w=mono_w, patience=10, weight_decay=wd)
    return va


def xgb_objective(trial):
    params = dict(
        n_estimators     = trial.suggest_int("n_estimators", 200, 1500),
        max_depth        = trial.suggest_int("max_depth", 3, 7),
        learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample        = trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_alpha        = trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        reg_lambda       = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        gamma            = trial.suggest_float("gamma", 0.0, 0.5),
        random_state     = SEED,
        early_stopping_rounds = 30,
        eval_metric      = "mae",
        verbosity        = 0,
    )
    m = XGBRegressor(**params)
    m.fit(X_tr_tab_opt, y_tr_tab_opt, eval_set=[(X_va_tab_opt, y_va_tab_opt)], verbose=False)
    return mean_absolute_error(y_va_tab_opt, np.clip(m.predict(X_va_tab_opt), 0, 1))


def lgb_objective(trial):
    params = dict(
        n_estimators     = trial.suggest_int("n_estimators", 200, 1500),
        num_leaves       = trial.suggest_int("num_leaves", 15, 127),
        max_depth        = trial.suggest_int("max_depth", 3, 10),
        learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample        = trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0),
        reg_alpha        = trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        reg_lambda       = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        min_child_samples= trial.suggest_int("min_child_samples", 5, 30),
        random_state     = SEED,
        verbosity        = -1,
        objective        = "regression_l1",
    )
    m = lgb.LGBMRegressor(**params)
    m.fit(X_tr_tab_opt, y_tr_tab_opt,
          eval_set=[(X_va_tab_opt, y_va_tab_opt)],
          eval_metric="l1",
          callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)])
    return mean_absolute_error(y_va_tab_opt, np.clip(m.predict(X_va_tab_opt), 0, 1))


def run_study(name, obj):
    print(f"-- Optuna: {name} ({OPTUNA_TRIALS} trials) --")
    t0 = time.time()
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))
    study.optimize(obj, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    print(f"   best val MAE = {study.best_value:.4f}  params={study.best_params}  "
          f"({time.time()-t0:.1f}s)")
    return study

gru_study = run_study("GRU",         gru_objective)
tfm_study = run_study("Transformer", tfm_objective)
tcn_study = run_study("TCN",         tcn_objective)
xgb_study = run_study("XGBoost",     xgb_objective)
lgb_study = run_study("LightGBM",    lgb_objective)

BEST = {
    "GRU":         gru_study.best_params,
    "Transformer": tfm_study.best_params,
    "TCN":         tcn_study.best_params,
    "XGBoost":     xgb_study.best_params,
    "LightGBM":    lgb_study.best_params,
}
print("\nBest params per model:")
for k, v in BEST.items():
    print(f"  {k}: {v}")
''')

# ---------------- 10. Final training ----------------
md("""## 10. Final Training of Best Models — Both Splits

Each best configuration is retrained from scratch on (interleaved-train, interleaved-val) and again on (chronological-train, chronological-val), with 200 epochs + patience 25. Predictions are stored for each split's test set.""")

code(r'''def train_one(name, best_params, X_use, tr_idx, va_idx, te_idx):
    """Train the given best-config model on (tr,va) and predict on (tr,va,te). Returns dict."""
    out = {"name": name}
    if name in ("GRU", "Transformer", "TCN"):
        seq_len = best_params["seq_len"]
        Xtr, ytr, _     = make_seqs_by_idx(X_use, y_rul, seq_len, tr_idx)
        Xva, yva, tva   = make_seqs_by_idx(X_use, y_rul, seq_len, va_idx)
        Xte, yte, tte   = make_seqs_by_idx(X_use, y_rul, seq_len, te_idx)
        # Augment training data
        Xtr_a, ytr_a = augment_batch(Xtr, ytr, n_augments=2)
        torch.manual_seed(SEED)
        if name == "GRU":
            model = GRURegressor(X_use.shape[1], best_params["hidden"],
                                 best_params["layers"], best_params["dropout"])
        elif name == "Transformer":
            model = TransformerRegressor(X_use.shape[1], best_params["d_model"],
                                         best_params["nhead"], best_params["layers"],
                                         best_params["dropout"])
        else:
            model = TCNRegressor(X_use.shape[1],
                                 channels=(best_params["c1"], best_params["c2"], best_params["c3"]),
                                 k=best_params["k"], dropout=best_params["dropout"])
        model, _ = train_torch(model, Xtr_a, ytr_a, Xva, yva,
                               epochs=200, lr=best_params["lr"], batch=best_params["batch"],
                               mono_w=best_params["mono_w"], patience=25,
                               weight_decay=best_params["weight_decay"])
        out["model"]   = model
        out["seq_len"] = seq_len
        out["va_t"]    = tva
        out["te_t"]    = tte
        out["va_y"]    = yva
        out["te_y"]    = yte
        out["va_pred"] = np.clip(infer_torch(model, Xva), 0, 1)
        out["te_pred"] = np.clip(infer_torch(model, Xte), 0, 1)
        out["Xte"]     = Xte
    elif name == "XGBoost":
        p = dict(best_params); p.update({"random_state": SEED, "eval_metric": "mae",
                                         "early_stopping_rounds": 30, "verbosity": 0})
        m = XGBRegressor(**p)
        m.fit(X_use[tr_idx], y_rul[tr_idx],
              eval_set=[(X_use[va_idx], y_rul[va_idx])], verbose=False)
        out["model"]   = m
        out["va_t"]    = np.asarray(va_idx); out["te_t"] = np.asarray(te_idx)
        out["va_y"]    = y_rul[va_idx];      out["te_y"] = y_rul[te_idx]
        out["va_pred"] = np.clip(m.predict(X_use[va_idx]), 0, 1)
        out["te_pred"] = np.clip(m.predict(X_use[te_idx]), 0, 1)
    else:  # LightGBM
        p = dict(best_params); p.update({"random_state": SEED, "verbosity": -1,
                                         "objective": "regression_l1"})
        m = lgb.LGBMRegressor(**p)
        m.fit(X_use[tr_idx], y_rul[tr_idx],
              eval_set=[(X_use[va_idx], y_rul[va_idx])],
              eval_metric="l1",
              callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)])
        out["model"]   = m
        out["va_t"]    = np.asarray(va_idx); out["te_t"] = np.asarray(te_idx)
        out["va_y"]    = y_rul[va_idx];      out["te_y"] = y_rul[te_idx]
        out["va_pred"] = np.clip(m.predict(X_use[va_idx]), 0, 1)
        out["te_pred"] = np.clip(m.predict(X_use[te_idx]), 0, 1)
    return out


MODELS = ["GRU", "Transformer", "TCN", "XGBoost", "LightGBM"]

RESULTS = {"interleaved": {}, "chronological": {}}

print("=== Training on INTERLEAVED split ===")
for name in MODELS:
    print(f"  -> {name}")
    RESULTS["interleaved"][name] = train_one(name, BEST[name], X_inter,
                                             inter_tr, inter_va, inter_te)

print("=== Training on CHRONOLOGICAL split ===")
for name in MODELS:
    print(f"  -> {name}")
    RESULTS["chronological"][name] = train_one(name, BEST[name], X_chrono,
                                               chrono_tr, chrono_va, chrono_te)

# Raw-metric summary
print("\nRAW test metrics:")
for split in ["interleaved", "chronological"]:
    print(f"[{split}]")
    for name in MODELS:
        r = RESULTS[split][name]
        m = full_metrics(r["te_y"], r["te_pred"])
        print(f"  {name:<12s}  MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  R2={m['R2']:.4f}  PHM08={m['PHM08']:.2f}")
''')

# ---------------- 11. Post-processing chain ----------------
md("""## 11. Post-Processing Chain

Applied in order (each step optional for ablation):

1. **Isotonic Regression** — fit on val, apply to test (raw -> Iso).
2. **Quantile mapping** — match prediction CDF to val-true CDF.
3. **Trend extrapolation** (chronological only) — linear regression of val residuals vs cycle index, extrapolate to test cycles, capped at ±0.15.
4. **Monotone floor** — pred[i] = min(pred[i], pred[i-1]).
5. **Inverse-MAE-weighted ensemble** of the 5 calibrated predictions.""")

code(r'''def step_isotonic(va_pred, va_true, te_pred):
    sort_idx = np.argsort(va_pred)
    ir = IsotonicRegression(increasing=True, out_of_bounds="clip")
    ir.fit(va_pred[sort_idx], va_true[sort_idx])
    return np.clip(ir.predict(te_pred), 0, 1), ir


def step_quantile_map(va_true, te_pred):
    """Match te_pred CDF -> va_true CDF."""
    v = np.sort(va_true)
    # rank of each te_pred in its own distribution
    order = np.argsort(te_pred)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(te_pred))
    q = (ranks + 0.5) / len(te_pred)
    mapped = np.interp(q, np.linspace(0, 1, len(v)), v)
    return np.clip(mapped, 0, 1)


def step_trend_extrap(va_t, va_true, va_pred, te_t, te_pred, cap=0.15):
    """Fit linear regression: val residual (true-pred) vs cycle idx; extrapolate to te_t; cap ±0.15."""
    resid = va_true - va_pred
    if len(va_t) < 2:
        return te_pred
    lr = LinearRegression().fit(np.asarray(va_t).reshape(-1, 1), resid)
    adj = lr.predict(np.asarray(te_t).reshape(-1, 1))
    adj = np.clip(adj, -cap, cap)
    return np.clip(te_pred + adj, 0, 1)


def step_monotone_floor(te_t, te_pred):
    order = np.argsort(te_t)
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    sorted_pred = te_pred[order].copy()
    for i in range(1, len(sorted_pred)):
        sorted_pred[i] = min(sorted_pred[i], sorted_pred[i-1])
    return sorted_pred[inv]


def post_process(name, va_t, va_y, va_pred, te_t, te_y, te_pred, split):
    """Returns dict with each stage's test predictions."""
    stages = {"raw": te_pred.copy()}
    # 1. Isotonic
    p1, _ = step_isotonic(va_pred, va_y, te_pred)
    # Also isotonic-calibrate val for downstream steps
    va_p1, _ = step_isotonic(va_pred, va_y, va_pred)
    stages["+Iso"] = p1.copy()
    # 2. Quantile map
    p2 = step_quantile_map(va_y, p1)
    stages["+QM"] = p2.copy()
    # 3. Trend extrapolation — chronological only
    if split == "chronological":
        p3 = step_trend_extrap(va_t, va_y, va_p1, te_t, p2, cap=0.15)
    else:
        p3 = p2.copy()
    stages["+Trend"] = p3.copy()
    # 4. Monotone floor
    p4 = step_monotone_floor(te_t, p3)
    stages["+Floor"] = p4.copy()
    return stages


# Run post-processing chain for every model × split
POST = {"interleaved": {}, "chronological": {}}
for split in ["interleaved", "chronological"]:
    for name in MODELS:
        r = RESULTS[split][name]
        POST[split][name] = post_process(name, r["va_t"], r["va_y"], r["va_pred"],
                                         r["te_t"], r["te_y"], r["te_pred"], split)

# 5. Inverse-MAE-weighted ensemble across calibrated (+Floor) predictions
def build_ensemble(split):
    # Weight each model by 1 / val_MAE_of_calibrated_val_pred
    val_mae = {}
    te_stack = []
    # For common te_t we need a shared test index. Sequence models drop the first seq_len cycles,
    # so we intersect the test indices across the 5 models.
    common_te = None
    for name in MODELS:
        t = RESULTS[split][name]["te_t"]
        common_te = set(t.tolist()) if common_te is None else (common_te & set(t.tolist()))
    common_te = np.array(sorted(common_te))

    te_preds = []
    weights  = []
    for name in MODELS:
        r = RESULTS[split][name]
        # align te_pred to common_te
        t_map = {int(t): i for i, t in enumerate(r["te_t"])}
        idx = np.array([t_map[int(t)] for t in common_te])
        p_cal = POST[split][name]["+Floor"][idx]
        te_preds.append(p_cal)
        # val MAE of calibrated val predictions (just use isotonic on val)
        va_p_cal, _ = step_isotonic(r["va_pred"], r["va_y"], r["va_pred"])
        w = 1.0 / max(mean_absolute_error(r["va_y"], va_p_cal), 1e-6)
        weights.append(w)
    weights = np.array(weights); weights /= weights.sum()
    ens = np.zeros_like(te_preds[0])
    for w, p in zip(weights, te_preds):
        ens += w * p
    # align te_y via first model's te_y→te_t
    r0 = RESULTS[split][MODELS[0]]
    y_map = {int(t): y for t, y in zip(r0["te_t"], r0["te_y"])}
    te_y_common = np.array([y_map[int(t)] for t in common_te])
    return common_te, te_y_common, ens, weights, te_preds


ENS = {}
for split in ["interleaved", "chronological"]:
    ct, cy, ens, w, tp = build_ensemble(split)
    ENS[split] = {"te_t": ct, "te_y": cy, "ens": ens, "weights": w, "members": tp}
    print(f"[{split}] ensemble weights: " +
          ", ".join(f"{m}={w_:.3f}" for m, w_ in zip(MODELS, w)))

# Ablation table for the best model per split (best = smallest raw-test MAE)
print("\nPost-processing ablation (best model per split):")
ABLATION = {}
for split in ["interleaved", "chronological"]:
    best_name = min(MODELS, key=lambda n: mean_absolute_error(
        RESULTS[split][n]["te_y"], RESULTS[split][n]["te_pred"]))
    r = RESULTS[split][best_name]
    stages = POST[split][best_name]
    rows = []
    for stage_name, p in stages.items():
        rows.append({"stage": stage_name, **full_metrics(r["te_y"], p)})
    ens_m = full_metrics(ENS[split]["te_y"], ENS[split]["ens"])
    rows.append({"stage": "Ensemble", **ens_m})
    abl = pd.DataFrame(rows).round(4)
    ABLATION[split] = (best_name, abl)
    print(f"\n[{split}] best model = {best_name}")
    print(abl.to_string(index=False))
''')

# ---------------- 12. MC-dropout ----------------
md("""## 12. MC-Dropout Uncertainty

Run 30 forward passes with dropout enabled on the best **deep** model (GRU / Transformer / TCN) for the **interleaved** split. Plot mean ± 2σ band against the true RUL.""")

code(r'''DEEP = ["GRU", "Transformer", "TCN"]
# best deep model (by raw interleaved test MAE)
best_deep = min(DEEP, key=lambda n: mean_absolute_error(
    RESULTS["interleaved"][n]["te_y"], RESULTS["interleaved"][n]["te_pred"]))
print(f"Best deep model for MC-dropout: {best_deep}")

r_best = RESULTS["interleaved"][best_deep]
mean_mc, std_mc = predict_mc_dropout(r_best["model"], r_best["Xte"], n_samples=30)
mean_mc = np.clip(mean_mc, 0, 1)

order = np.argsort(r_best["te_t"])
t_s   = r_best["te_t"][order]
y_s   = r_best["te_y"][order]
m_s   = mean_mc[order]
s_s   = std_mc[order]

plt.figure(figsize=(11, 3.5))
plt.plot(t_s, y_s, "k-", linewidth=2, label="True RUL")
plt.plot(t_s, m_s, "b-", linewidth=1.4, label=f"{best_deep} MC mean")
plt.fill_between(t_s, np.clip(m_s - 2 * s_s, 0, 1), np.clip(m_s + 2 * s_s, 0, 1),
                 color="blue", alpha=0.18, label="±2σ band")
plt.xlabel("Cycle index"); plt.ylabel("RUL")
plt.title(f"MC-Dropout Uncertainty — {best_deep} (interleaved test set, 30 passes)")
plt.legend(); plt.tight_layout(); plt.show()

print(f"MC-dropout σ: mean={std_mc.mean():.4f}  max={std_mc.max():.4f}")
''')

# ---------------- 13. Results ----------------
md("""## 13. Results & Comparison

Full results table: rows = model × (raw, calibrated) plus Ensemble; columns = MAE, RMSE, R², PHM08 for each split. Followed by: 10-panel prediction-overlay figure, post-processing ablation curve for the best model, and MAE bar chart.""")

code(r'''def build_results_table():
    rows = []
    for name in MODELS:
        row = {"Model": name, "Variant": "raw"}
        for split in ["interleaved", "chronological"]:
            r = RESULTS[split][name]
            m = full_metrics(r["te_y"], r["te_pred"])
            for k, v in m.items():
                row[f"{split[:5]}_{k}"] = round(v, 4)
        rows.append(row)
        row = {"Model": name, "Variant": "calibrated"}
        for split in ["interleaved", "chronological"]:
            r = RESULTS[split][name]
            p = POST[split][name]["+Floor"]
            m = full_metrics(r["te_y"], p)
            for k, v in m.items():
                row[f"{split[:5]}_{k}"] = round(v, 4)
        rows.append(row)
    # Ensemble row (only "calibrated")
    row = {"Model": "Ensemble", "Variant": "calibrated"}
    for split in ["interleaved", "chronological"]:
        m = full_metrics(ENS[split]["te_y"], ENS[split]["ens"])
        for k, v in m.items():
            row[f"{split[:5]}_{k}"] = round(v, 4)
    rows.append(row)
    return pd.DataFrame(rows)

results_df = build_results_table()
print("=" * 100)
print("FINAL RESULTS TABLE")
print("=" * 100)
print(results_df.to_string(index=False))
print("=" * 100)

# ---- Prediction overlay: 5 models × 2 splits ----
fig, axes = plt.subplots(2, 5, figsize=(20, 7), sharey=True)
for row_i, split in enumerate(["interleaved", "chronological"]):
    for col_i, name in enumerate(MODELS):
        ax = axes[row_i, col_i]
        r = RESULTS[split][name]
        order = np.argsort(r["te_t"])
        t = r["te_t"][order]
        ax.plot(t, r["te_y"][order], "k-", linewidth=2, label="True")
        ax.plot(t, r["te_pred"][order], "b--", linewidth=1, alpha=0.6, label="raw")
        ax.plot(t, POST[split][name]["+Floor"][order], "r-", linewidth=1.2, label="cal.")
        cal_mae = mean_absolute_error(r["te_y"], POST[split][name]["+Floor"])
        cal_r2  = r2_score(r["te_y"], POST[split][name]["+Floor"])
        ax.set_title(f"{split[:5]} / {name}\ncal MAE={cal_mae:.3f} R2={cal_r2:.3f}", fontsize=9)
        ax.set_xlabel("Cycle")
        if col_i == 0: ax.set_ylabel("RUL")
        ax.legend(fontsize=7)
plt.suptitle("Predictions — 5 models × 2 splits (raw vs calibrated)", y=1.02)
plt.tight_layout(); plt.show()

# ---- Calibration ablation curve (best model per split) ----
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, split in zip(axes, ["interleaved", "chronological"]):
    best_name, abl = ABLATION[split]
    ax.plot(abl["stage"], abl["MAE"], "o-", linewidth=1.5, label="MAE", color="C0")
    ax2 = ax.twinx()
    ax2.plot(abl["stage"], abl["R2"], "s--", linewidth=1.5, label="R2", color="C3")
    ax.set_title(f"{split} — ablation for best model ({best_name})")
    ax.set_ylabel("MAE", color="C0"); ax2.set_ylabel("R2", color="C3")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.show()

# ---- MAE bar chart (calibrated) — both splits ----
fig, ax = plt.subplots(figsize=(10, 4))
width = 0.38
x = np.arange(len(MODELS) + 1)
labels = MODELS + ["Ensemble"]
inter_mae = []
chrono_mae = []
for name in MODELS:
    inter_mae.append(mean_absolute_error(RESULTS["interleaved"][name]["te_y"],
                                          POST["interleaved"][name]["+Floor"]))
    chrono_mae.append(mean_absolute_error(RESULTS["chronological"][name]["te_y"],
                                           POST["chronological"][name]["+Floor"]))
inter_mae.append(mean_absolute_error(ENS["interleaved"]["te_y"], ENS["interleaved"]["ens"]))
chrono_mae.append(mean_absolute_error(ENS["chronological"]["te_y"], ENS["chronological"]["ens"]))
ax.bar(x - width/2, inter_mae,  width, label="Interleaved",   color="#2196F3")
ax.bar(x + width/2, chrono_mae, width, label="Chronological", color="#FF5722")
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15)
ax.set_ylabel("MAE (calibrated)"); ax.set_title("Calibrated MAE: 5 models + Ensemble, both splits")
ax.legend(); plt.tight_layout(); plt.show()

print(f"\nTotal runtime: {time.time() - T_START:.1f}s")
''')

# --- Assemble notebook ---
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

out = r"c:\Users\Abhijit\OneDrive - iitkgp.ac.in\Desktop\Malav BTP\besttt.ipynb"
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out} with {len(cells)} cells "
      f"({sum(1 for c in cells if c.cell_type=='markdown')} md / "
      f"{sum(1 for c in cells if c.cell_type=='code')} code).")

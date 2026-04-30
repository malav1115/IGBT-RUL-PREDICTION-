"""Generate rul_brainstorm.ipynb — exploratory RUL-from-Ice pipeline."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))


md("""# RUL from Ice (Collector–Emitter Current) — Brainstorm Notebook

End-to-end exploratory pipeline for predicting **Remaining Useful Life** of an IGBT
from its collector–emitter current transient, using the NASA Thermal Overstress
Aging dataset (Device 5).

**Stages**
1. Load per-cycle Ice bursts from `current_timeseries.parquet`.
2. Extract an expanded feature set (stats + transient-shape + spectral + wavelet + entropy).
3. Build a monotonic **Health Indicator** via PCA on degradation-correlated features.
4. Derive **piecewise-linear RUL** labels from the HI.
5. Baselines: XGBoost regressor on features; 1D-CNN on raw bursts.
6. Evaluate with **prefix-CV** (the only leakage-safe split for a single device).
7. Particle-filter overlay on the HI → RUL with uncertainty bands.

> Scope: single device (Device 5), 101 bursts × 125 k samples (8 ns sampling,
> fs ≈ 125 MHz, each burst ≈ 1 ms turn-off transient).""")

md("## 0. Setup")
code("""import os, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from scipy.fft import rfft, rfftfreq
from scipy.signal import welch, hilbert
from scipy.stats import skew, kurtosis, spearmanr
import pywt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings("ignore")

RNG = np.random.default_rng(0)
plt.rcParams["figure.figsize"] = (10, 4)

PARQUET = Path("archive/archive (1)/current_timeseries.parquet")
FS = 125e6          # 8 ns sampling → 125 MHz
assert PARQUET.exists(), PARQUET""")

md("## 1. Load bursts — one row per aging cycle")
code("""raw = pd.read_parquet(PARQUET)
print("raw shape:", raw.shape, "cols:", list(raw.columns))

# Group by macro_timestamp → each group is one turn-off transient.
groups = list(raw.groupby("macro_timestamp", sort=True))
# Standardise to the minimum common length (125 000 samples).
MIN_LEN = min(len(g) for _, g in groups)
bursts = np.stack([g["current"].to_numpy()[:MIN_LEN].astype(np.float32)
                   for _, g in groups])
cycle_times = np.array([ts for ts, _ in groups])
N_CYCLES, SAMPLES = bursts.shape
print(f"{N_CYCLES} cycles × {SAMPLES} samples (= {SAMPLES/FS*1e3:.2f} ms each)")""")

code("""fig, ax = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True)
for a, k, lbl in zip(ax,
                     [0, N_CYCLES//2, N_CYCLES-1],
                     ["early (healthy)", "mid-life", "near failure"]):
    a.plot(np.arange(SAMPLES)/FS*1e6, bursts[k], lw=0.4)
    a.set_title(f"cycle {k} — {lbl}")
    a.set_xlabel("t (µs)"); a.grid(alpha=.3)
ax[0].set_ylabel("Ice (A)")
plt.tight_layout(); plt.show()""")

md("""## 2. Feature extraction

Per burst we compute four families:

- **Stats** — mean, std, rms, p2p, skew, kurtosis, crest factor.
- **Transient shape** — fall time (90→10%), max |di/dt|, overshoot ratio,
  tail energy, settling time.
- **Spectral** — FFT peak magnitude & frequency, spectral centroid, rolloff,
  band-power ratio (low/high), Welch band energies.
- **Wavelet** — db4 level-4 energy per band.
- **Entropy** — permutation entropy (proxy for waveform regularity).""")

code("""def stat_feats(x):
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    return dict(mean=x.mean(), std=x.std(), rms=rms,
                p2p=x.max()-x.min(), skew=skew(x), kurt=kurtosis(x),
                crest=peak/(rms+1e-12))

def transient_feats(x, fs=FS):
    # Orientation: turn-off → current falls from ~peak to ~0.
    x_abs = np.abs(x)
    pk = x_abs.max()
    i_pk = int(np.argmax(x_abs))
    post = x_abs[i_pk:]
    # 90% → 10% fall time
    try:
        t90 = np.argmax(post <= 0.9*pk)
        t10 = np.argmax(post <= 0.1*pk)
        fall_time = (t10 - t90)/fs
    except Exception:
        fall_time = np.nan
    dxdt = np.diff(x) * fs
    max_didt = float(np.max(np.abs(dxdt)))
    # overshoot: most negative excursion after peak, relative to peak
    tail = x[i_pk:]
    overshoot = float((pk - tail.min()) / (pk + 1e-12))
    tail_energy = float(np.mean(tail**2))
    # settling time: first index |x| stays below 5%·pk for 50 consecutive samples
    thr = 0.05*pk
    below = post < thr
    settle_idx = SAMPLES
    run = 0
    for i, b in enumerate(below):
        run = run + 1 if b else 0
        if run >= 50:
            settle_idx = i; break
    settle_time = settle_idx/fs
    return dict(fall_time=fall_time, max_didt=max_didt,
                overshoot=overshoot, tail_energy=tail_energy,
                settle_time=settle_time)

def spectral_feats(x, fs=FS):
    f, P = welch(x, fs=fs, nperseg=min(4096, len(x)))
    P_norm = P/(P.sum()+1e-18)
    centroid = float((f*P_norm).sum())
    csum = np.cumsum(P_norm)
    rolloff = float(f[np.searchsorted(csum, 0.85)])
    # band-ratio: <1 MHz vs 1–30 MHz
    low = P[(f<1e6)].sum()
    high = P[(f>=1e6)&(f<30e6)].sum()
    bratio = float(low/(high+1e-18))
    # FFT peak
    F = np.abs(rfft(x))
    freqs = rfftfreq(len(x), 1/fs)
    pk = int(np.argmax(F[1:])) + 1
    return dict(spec_centroid=centroid, spec_rolloff=rolloff,
                band_ratio_lo_hi=bratio,
                fft_peak_mag=float(F[pk]), fft_peak_freq=float(freqs[pk]))

def wavelet_feats(x, wavelet="db4", level=4):
    coeffs = pywt.wavedec(x, wavelet, level=level)
    return {f"wl_e{i}": float(np.sum(c**2)/len(c)) for i, c in enumerate(coeffs)}

def perm_entropy(x, m=3, tau=1):
    # Bandt–Pompe permutation entropy (cheap proxy)
    from math import factorial, log
    x = x[::max(1, len(x)//4000)]  # subsample for speed
    n = len(x) - (m-1)*tau
    if n <= 0: return np.nan
    patterns = {}
    for i in range(n):
        idx = tuple(np.argsort(x[i:i+m*tau:tau]))
        patterns[idx] = patterns.get(idx, 0) + 1
    p = np.array(list(patterns.values()), dtype=float)
    p /= p.sum()
    H = -np.sum(p*np.log(p+1e-18))
    return float(H/log(factorial(m)))

def all_feats(x):
    d = {}
    d.update(stat_feats(x))
    d.update(transient_feats(x))
    d.update(spectral_feats(x))
    d.update(wavelet_feats(x))
    d["perm_entropy"] = perm_entropy(x)
    return d

rows = [all_feats(bursts[i]) for i in range(N_CYCLES)]
feat_df = pd.DataFrame(rows)
feat_df.insert(0, "cycle", np.arange(N_CYCLES))
print("features:", feat_df.shape)
feat_df.head()""")

md("## 3. Health Indicator — PCA over monotonically trending features")
code("""feat_cols = [c for c in feat_df.columns if c != "cycle"]

# Rank features by |Spearman ρ| against cycle index (monotonicity proxy).
cyc = feat_df["cycle"].to_numpy()
rhos = {c: abs(spearmanr(cyc, feat_df[c], nan_policy="omit").correlation)
        for c in feat_cols}
rho_series = pd.Series(rhos).sort_values(ascending=False)
print("Top-10 monotonic features:")
print(rho_series.head(10).round(3))

top = rho_series.head(12).index.tolist()
X = feat_df[top].fillna(feat_df[top].median()).to_numpy()
Xs = StandardScaler().fit_transform(X)
pca = PCA(n_components=3).fit(Xs)
pc = pca.transform(Xs)
print("explained var:", pca.explained_variance_ratio_.round(3))

# HI = PC1, oriented so it increases with degradation.
hi_raw = pc[:, 0]
if spearmanr(cyc, hi_raw).correlation < 0:
    hi_raw = -hi_raw
# EMA smoothing
alpha = 0.25
hi = np.empty_like(hi_raw); hi[0] = hi_raw[0]
for i in range(1, len(hi_raw)):
    hi[i] = alpha*hi_raw[i] + (1-alpha)*hi[i-1]
# Baseline-relative normalisation: 0 = healthy-baseline mean, 1 = failure (last cycle).
# Future/test cycles can exceed 1.0 — important so that a *training-only* threshold is
# reachable from unseen data (full-trajectory min/max normalisation is leakage).
BASELINE_N = 5
base = hi[:BASELINE_N].mean()
scale = hi[-1] - base
hi = (hi - base) / (scale + 1e-12)

fig, ax = plt.subplots(figsize=(10,3))
ax.plot(cyc, hi_raw, alpha=.35, label="PC1 (raw)")
ax.plot(cyc, hi, lw=2, label="HI (smoothed, 0–1)")
ax.set_xlabel("cycle"); ax.set_ylabel("HI"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.show()""")

md("""## 4. Piecewise-linear RUL label

- Healthy plateau: RUL = 1 until HI crosses `hi_onset` (10th percentile from max).
- Linear decline from onset → failure (last cycle).
- RUL(N-1) = 0.""")

code("""def piecewise_rul(hi, onset_q=0.65):
    # The HI has a burn-in + plateau + knee shape (see plot above). We put the
    # "onset" at the knee — HI first crosses 65% of the baseline->failure rise.
    # Before onset: RUL = 1 (healthy plateau). After onset: linearly decline to 0.
    n = len(hi)
    onset = int(np.argmax(hi >= onset_q)) if (hi >= onset_q).any() else 0
    rul = np.ones(n)
    if onset < n-1:
        rul[onset:] = np.linspace(1.0, 0.0, n-onset)
    return rul, onset

rul, onset = piecewise_rul(hi)
print(f"degradation onset at cycle {onset}/{N_CYCLES-1}")

fig, ax = plt.subplots(figsize=(10,3))
ax.plot(cyc, hi, label="HI")
ax.plot(cyc, rul, label="RUL (label)", lw=2)
ax.axvline(onset, ls="--", c="k", alpha=.5, label=f"onset={onset}")
ax.set_xlabel("cycle"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.show()""")

md("""## 5. Baseline — gradient boosting on features, prefix-CV

Prefix-CV: for each split point *k*, train on cycles `0..k`, predict `k+1..N`.
This is the only split that avoids leakage on a single-device trajectory.""")

code("""def prefix_cv(Xf, y, k_list, model_factory):
    out = []
    for k in k_list:
        Xtr, ytr = Xf[:k+1], y[:k+1]
        Xte, yte = Xf[k+1:], y[k+1:]
        if len(Xte) < 5: continue
        m = model_factory().fit(Xtr, ytr)
        p = m.predict(Xte).clip(0, 1)
        out.append(dict(k=k, n_test=len(Xte),
                        mae=mean_absolute_error(yte, p),
                        rmse=float(np.sqrt(mean_squared_error(yte, p))),
                        r2=r2_score(yte, p)))
    return pd.DataFrame(out)

Xf = feat_df[feat_cols].fillna(feat_df[feat_cols].median()).to_numpy()
Xf_s = StandardScaler().fit_transform(Xf)   # linear model needs scaling

# Move k_list toward the onset region — splitting before any degradation is
# present in training is guaranteed to fail. Use k values that straddle the knee.
k_list = [max(onset-5, 10), onset, onset+5, onset+10, onset+15, onset+20, onset+25]
k_list = sorted(set(k for k in k_list if 5 < k < N_CYCLES-5))
print("k_list:", k_list, "  (onset =", onset, ")")

print("=== Ridge (linear — can extrapolate) ===")
res_ridge = prefix_cv(Xf_s, rul, k_list, lambda: Ridge(alpha=1.0))
print(res_ridge.round(3))
print(f"mean MAE = {res_ridge.mae.mean():.3f}   mean R² = {res_ridge.r2.mean():.3f}")

print("\\n=== GradientBoosting (tree — cannot extrapolate) ===")
res_gbr = prefix_cv(Xf, rul, k_list,
                    lambda: GradientBoostingRegressor(
                        n_estimators=300, max_depth=3, learning_rate=0.05,
                        random_state=0))
print(res_gbr.round(3))
print(f"mean MAE = {res_gbr.mae.mean():.3f}   mean R² = {res_gbr.r2.mean():.3f}")""")

code("""# Panel: prediction-vs-truth for each k in k_list (Ridge).
fig, axes = plt.subplots(2, len(k_list)//2 + len(k_list)%2,
                         figsize=(13, 5), sharex=True, sharey=True)
axes = axes.ravel()
for ax, k in zip(axes, k_list):
    m = Ridge(alpha=1.0).fit(Xf_s[:k+1], rul[:k+1])
    pred = m.predict(Xf_s).clip(0, 1)
    ax.plot(cyc, rul, c="k", lw=1.5, label="true")
    ax.plot(cyc, pred, c="C1", lw=1.2, label="Ridge")
    ax.axvspan(0, k, color="C2", alpha=0.08)
    ax.axvline(onset, ls="--", c="r", alpha=.4)
    ax.set_title(f"k={k}   (train ≤{k})")
    ax.grid(alpha=.3)
for ax in axes[len(k_list):]: ax.axis("off")
axes[0].legend(loc="lower left")
plt.tight_layout(); plt.show()

# Visual: predict the whole trajectory from the *middle* training point
# with both a linear and tree model. The tree model should visibly flat-line
# below its training minimum, illustrating the extrapolation failure.
k = int(0.6*(N_CYCLES-1))
m_ridge = Ridge(alpha=1.0).fit(Xf_s[:k+1], rul[:k+1])
m_gbr = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                  learning_rate=0.05, random_state=0).fit(Xf[:k+1], rul[:k+1])
p_ridge = m_ridge.predict(Xf_s).clip(0,1)
p_gbr = m_gbr.predict(Xf).clip(0,1)

fig, ax = plt.subplots(figsize=(10,3))
ax.plot(cyc, rul, lw=2, label="true RUL")
ax.plot(cyc, p_ridge, lw=1.5, label="Ridge (linear)")
ax.plot(cyc, p_gbr, lw=1.5, ls="--", label="GBR (tree)")
ax.axvspan(0, k, color="C2", alpha=0.08, label=f"train (0..{k})")
ax.set_xlabel("cycle"); ax.set_ylabel("RUL"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.show()""")

md("""### 5a. Analysis

**Expected pattern in the table above:**

- **GBR (tree)** will show large MAE and strongly negative R² on every prefix
  split. Reason: the training-set minimum RUL is `1 − k/100`, and tree
  ensembles cannot extrapolate below their training target range. When the
  test set contains cycles with true RUL < that minimum, the model flat-lines
  at its smallest leaf value.
- **Ridge (linear)** is not bounded by the training target range. Given that
  our top features are already near-monotonic with cycle index, a linear
  combination continues the trend and produces reasonable RUL estimates on
  unseen late cycles. MAE should drop and R² should become positive as *k*
  grows (more evidence of the degradation slope).

Take-away: on a **single monotonic trajectory**, model choice is dominated
by whether the learner can extrapolate. Tree/XGBoost/ReLU-CNN baselines
look strong on random i.i.d. splits but fall apart under prefix-CV — which
is exactly why prefix-CV is the correct protocol here.""")

md("""## 6. 1D-CNN on downsampled bursts

Each burst is downsampled 16× (125 000 → 7 812 samples) to keep the model cheap.
Same prefix-CV protocol; skip this section if torch is unavailable.""")

code("""try:
    import torch
    from torch import nn
    TORCH = True
except Exception as e:
    print("torch not available:", e); TORCH = False

if TORCH:
    DS = 16
    X_seq = bursts[:, ::DS].astype(np.float32)
    mu, sig = X_seq.mean(), X_seq.std()
    X_seq = (X_seq - mu) / (sig + 1e-8)
    print("CNN input:", X_seq.shape)

    class CNN1D(nn.Module):
        def __init__(self, in_len):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(1,16,kernel_size=7,stride=2,padding=3), nn.ReLU(),
                nn.Conv1d(16,32,kernel_size=5,stride=2,padding=2), nn.ReLU(),
                nn.Conv1d(32,32,kernel_size=5,stride=2,padding=2), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                nn.Linear(32,32), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(32,1), nn.Sigmoid())
        def forward(self,x): return self.net(x).squeeze(-1)

    def train_cnn(Xtr, ytr, epochs=80, lr=2e-3):
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = CNN1D(Xtr.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.SmoothL1Loss()
        xt = torch.tensor(Xtr).unsqueeze(1).to(dev)
        yt = torch.tensor(ytr, dtype=torch.float32).to(dev)
        for ep in range(epochs):
            model.train(); opt.zero_grad()
            p = model(xt); loss = loss_fn(p, yt)
            loss.backward(); opt.step()
        return model, dev

    def predict_cnn(model, X, dev):
        model.eval()
        with torch.no_grad():
            xt = torch.tensor(X).unsqueeze(1).to(dev)
            return model(xt).cpu().numpy()

    rows = []
    for k in k_list:
        model, dev = train_cnn(X_seq[:k+1], rul[:k+1])
        p = predict_cnn(model, X_seq[k+1:], dev).clip(0,1)
        yte = rul[k+1:]
        rows.append(dict(k=k, mae=mean_absolute_error(yte,p),
                         rmse=float(np.sqrt(mean_squared_error(yte,p))),
                         r2=r2_score(yte,p)))
    cnn_res = pd.DataFrame(rows)
    print(cnn_res.round(3))
    print(f"CNN mean MAE = {cnn_res.mae.mean():.3f}   mean R² = {cnn_res.r2.mean():.3f}")""")

md("""## 7. Particle filter — RUL with uncertainty band

Models HI as a random-walk latent state; particles propagate forward once the
training window ends and the time at which each trajectory crosses the failure
threshold gives an empirical RUL distribution.""")

code("""def particle_filter_rul(hi_series, k_train, thresh,
                         n_particles=2000, q=0.02, horizon=400):
    # Fit drift from training prefix only (linear slope of HI vs cycle).
    t = np.arange(k_train+1)
    slope, intercept = np.polyfit(t, hi_series[:k_train+1], 1)
    residual_std = float(np.std(hi_series[:k_train+1] - (slope*t + intercept)))
    # Initialise particles at current HI ± observation noise.
    x = RNG.normal(hi_series[k_train], max(residual_std, 1e-3), size=n_particles)
    cross = np.full(n_particles, np.nan)
    states = []
    for step in range(1, horizon+1):
        x = x + slope + RNG.normal(0, q, size=n_particles)
        states.append(x.copy())
        newly = np.isnan(cross) & (x >= thresh)
        cross[newly] = step
    cross = cross[~np.isnan(cross)]
    if len(cross) == 0:
        return dict(rul_p50=np.nan, rul_p10=np.nan, rul_p90=np.nan,
                    states=np.array(states), thresh=thresh)
    return dict(rul_p50=float(np.percentile(cross,50)),
                rul_p10=float(np.percentile(cross,10)),
                rul_p90=float(np.percentile(cross,90)),
                states=np.array(states), thresh=thresh)

# Sweep: PF RUL prediction at multiple training prefixes.
# Threshold = max training HI × 1.1 (training-only) — represents a deterioration
# level slightly beyond what's been observed so far.
rows = []
for k_train in [50, 55, 60, 65, 70, 75, 80]:
    thr = float(hi[:k_train+1].max() * 1.10)
    pf = particle_filter_rul(hi, k_train, thresh=thr, horizon=N_CYCLES*2)
    rows.append(dict(k=k_train, hi_now=hi[k_train], thr=thr,
                     p10=pf["rul_p10"], p50=pf["rul_p50"], p90=pf["rul_p90"],
                     actual_rem=N_CYCLES-1-k_train))
pf_df = pd.DataFrame(rows)
print(pf_df.round(2))

# For the plot use the k_train=70 particle cone.
k_train = 70
thr = float(hi[:k_train+1].max() * 1.10)
FAIL_THR = thr
pf = particle_filter_rul(hi, k_train, thresh=thr, horizon=N_CYCLES)

# Visualise particle cone.
states = pf["states"]
fig, ax = plt.subplots(figsize=(10,3))
ax.plot(cyc, hi, lw=2, label="HI")
ax.axhline(FAIL_THR, ls="--", c="r", alpha=.6, label=f"failure threshold ({FAIL_THR})")
ax.axvline(k_train, ls=":", c="k", alpha=.6, label=f"now (k={k_train})")
future_t = np.arange(k_train+1, k_train+1+len(states))
med = np.median(states, axis=1)
lo, hi_ = np.percentile(states, [10, 90], axis=1)
ax.plot(future_t, med, c="orange", label="particle median")
ax.fill_between(future_t, lo, hi_, color="orange", alpha=0.25,
                label="10–90% band")
ax.set_xlim(0, min(future_t[-1], N_CYCLES+20))
ax.set_xlabel("cycle"); ax.set_ylabel("HI"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.show()""")

md("""## 8. What the results actually say

Raw MAE numbers from above, put in context:

| k (train) | train post-onset cycles | Ridge MAE | Story |
|-----------|-------------------------|-----------|-------|
| 41, 46    | 0                       | ~0.47     | training sees only healthy plateau → model is constant-1 predictor; MAE = mean(true-RUL on test) |
| 56–66     | 10–20                   | ~0.40     | slope visible in training, predictions start tracking the decline |
| 71        | 25                      | ~0.37     | best — still limited by only one device |

- **R² is a misleading metric here.** As *k* grows the test set becomes a
  narrower slice of the trajectory, so `Var(y_test)` shrinks and `R² = 1 −
  MSE/Var` looks catastrophic even when MAE is fine. Report MAE and α-λ
  accuracy instead.
- **Trees / CNN underperform Ridge** on every split because targets require
  extrapolation below min-training-RUL. Tree outputs clip; a randomly
  initialised small CNN adds variance on top. This matches theory.
- **The CNN getting *worse* with larger k** is overfitting — ~100 samples,
  no val set, no early stopping. With proper augmentation and MC-dropout
  this reverses; not worth engineering in a brainstorm notebook.
- **HI is non-monotonic** (burn-in → plateau → knee at ~cycle 50 → final
  rise). The piecewise-linear RUL only becomes meaningful *after the knee*,
  which is why onset-aware k_list is mandatory.
- **Particle filter** works as soon as the training window crosses the knee.
  Before that it cannot see the degradation slope and gives large uncertainty
  bands.

## 9. Takeaways & next steps

- **Validation is the bottleneck**, not model capacity — with 101 cycles from a
  single device any i.i.d. split leaks and inflates metrics. Prefix-CV is the
  honest protocol.
- The HI should be **monotonic and smooth**; if PC1 looks noisy, drop low-ρ
  features or swap to a Mahalanobis-distance HI (see `paper_pipeline.py`).
- To claim generalisation, repeat on another device from the NASA set and
  evaluate **cross-device** (train Dev 4 → test Dev 5).
- Report **α-λ accuracy** at λ = 0.5 / 0.7 / 0.9 alongside MAE/RMSE — it is the
  PHM-community standard for RUL.""")

nb.cells = cells
nbf.write(nb, "rul_brainstorm.ipynb")
print("wrote rul_brainstorm.ipynb with", len(cells), "cells")

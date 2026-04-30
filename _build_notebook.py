"""Generate besttt_v2.ipynb from this file's sections."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src): cells.append(nbf.v4.new_markdown_cell(src))
def code(src): cells.append(nbf.v4.new_code_cell(src))

md("""# RUL Prediction v2 — leakage-free, multi-channel, physics-aware

**Fixes over the original `besttt.ipynb`:**

1. **Label leakage removed** — old pipeline used `RUL = 1 − norm(MD_smooth)` with `MD_smooth` *also* as an input feature. New pipeline derives HI from telemetry drift + PCA-reduced waveform Mahalanobis, and constructs CMAPSS-style piecewise-linear RUL with HI never used as a model input.
2. **Position leakage removed** — `time_norm` and `cum_MD` dropped; automated leakage audit flags any feature with R² > 0.95 against cycle index.
3. **Natural cycle boundaries** — 106 actual transient records from `Device5 1.mat` (125k samples × 4 channels each) instead of 500 arbitrary windows.
4. **Multi-channel features** — gate-signal voltage, gate-emitter voltage, collector-emitter voltage, collector-emitter current (old: current only).
5. **Richer features** — time-domain (crest/impulse/shape/clearance), Welch PSD bands, wavelet packet (db4/4), envelope (Hilbert) analysis.
6. **Steady-state telemetry fused** — 10,511 steady-state records with package temp / heat-sink temp / voltages / current aggregated per cycle.
7. **Interleaved CV** — single-unit dataset makes chronological split pathological (test=post-failure tail, RUL≈0). Interleaved split guarantees each fold spans full RUL range.
8. **Augmentation** — jitter / scaling / time-warp / MixUp (training only).
9. **Proper training** — Huber loss + monotonicity penalty (was computed but never used in old code!), AdamW with cosine schedule, early stopping on val MAE.
10. **New models** — TCN added; XGBoost switched from flattened sequences to per-cycle tabular features; LightGBM baseline added.
11. **Weighted-average ensemble** — inverse-val-MAE weights (Ridge stacking overfits with 14 val samples).
12. **Honest metrics** — MAE, RMSE, R², PHM08 score; MC-dropout uncertainty intervals.""")

md("## 0. Imports and pipeline module")
code("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
import rul_pipeline as rp

plt.rcParams["figure.figsize"] = (10, 4)
np.random.seed(rp.SEED)""")

md("## 1. Load raw data (.mat)")
code("""cycles, ss_df = rp.load_mat()
print(f"{len(cycles)} transient cycles")
print(f"  each with {cycles[0].ce_current.shape[0]} samples @ {1/cycles[0].dt:.2e} Hz")
print(f"  channels: gate_signal, gate_emitter, ce_voltage, ce_current")
print(f"{len(ss_df)} valid steady-state telemetry records")
ss_df.describe().T[["count","mean","std","min","max"]]""")

md("### Raw current trace — first vs last cycle")
code("""fig, ax = plt.subplots(1, 2, figsize=(12, 3))
ax[0].plot(cycles[0].ce_current[:5000]); ax[0].set_title("Cycle 0 (healthy) — first 5k samples")
ax[1].plot(cycles[-1].ce_current[:5000]); ax[1].set_title(f"Cycle {len(cycles)-1} (degraded) — first 5k samples")
plt.tight_layout(); plt.show()""")

md("### Package-temperature drift across cycles (primary degradation signature)")
code("""tel = rp.align_steady_to_cycles(cycles, ss_df)
fig, ax = plt.subplots(1, 2, figsize=(12, 3))
ax[0].plot(tel["package_temp_mean"].values); ax[0].set_title("Package temp (°C) per cycle")
ax[0].set_xlabel("Cycle"); ax[0].set_ylabel("°C")
ax[1].plot(tel["ce_current_mean"].values); ax[1].set_title("CE current per cycle")
ax[1].set_xlabel("Cycle")
plt.tight_layout(); plt.show()""")

md("## 2. Feature extraction (per cycle, all 4 channels)")
code("""feats = rp.extract_cycle_features(cycles)
df = rp.add_telemetry_drift(feats, tel, baseline_cycles=15)
print("feature table:", df.shape)
print("feature groups:")
for prefix in ["i_", "vce_", "vge_", "vgs_"]:
    n = sum(c.startswith(prefix) for c in df.columns)
    print(f"  {prefix}*: {n}")
n_drift = sum(c.endswith("_drift") for c in df.columns)
print(f"  telemetry drift: {n_drift}")""")

md("## 3. Health Indicator + piecewise-linear RUL")
code("""sig_cols = [c for c in df.columns if any(c.startswith(p) for p in ["i_","vce_","vge_","vgs_"])]
tel_drift_cols = [c for c in df.columns if c.endswith("_drift")]

hi = rp.build_hi(df, sig_cols, tel_drift_cols, baseline_n=15)
rul = rp.piecewise_rul(hi, onset_q=0.15, failure_q=0.90)

fig, ax = plt.subplots(1, 2, figsize=(12, 3))
ax[0].plot(hi); ax[0].set_title("Health Indicator (monotone, smoothed)")
ax[0].set_xlabel("Cycle"); ax[0].set_ylabel("HI")
ax[1].plot(rul, "r"); ax[1].set_title("Piecewise-linear RUL (CMAPSS-style)")
ax[1].set_xlabel("Cycle"); ax[1].set_ylabel("RUL")
plt.tight_layout(); plt.show()

onset = int(np.argmax(rul < 1.0))
fail = int(np.argmax(rul <= 0.0))
print(f"Degradation onset ≈ cycle {onset}, failure ≈ cycle {fail}")""")

md("""## 4. Leakage audit

Any feature whose linear R² vs. cycle index exceeds 0.95 is flagged — these are essentially clock features, not physical ones.""")
code("""tel_stat_cols = [c for c in tel.columns if c.endswith("_mean") or c.endswith("_std")]
raw_feats = sig_cols + tel_drift_cols + tel_stat_cols
raw_feats = list(dict.fromkeys([c for c in raw_feats if c in df.columns and c not in ("idx","epoch","RUL","HI")]))
for c in raw_feats:
    v = df[c].replace([np.inf, -np.inf], np.nan); med = v.median()
    df[c] = v.fillna(med if np.isfinite(med) else 0.0)

kept = rp.leakage_audit(df, raw_feats, cycle_col="idx", r2_threshold=0.95)
dropped = sorted(set(raw_feats) - set(kept))
print(f"{len(kept)} features kept, {len(dropped)} dropped")
if dropped:
    print("dropped (high cycle-index R²):", dropped)""")

md("## 5. Run full pipeline (train all models + ensemble)")
code("""cfg = rp.PipelineConfig(seq_len=8, epochs=300, patience=35, n_augments=3)
out = rp.run_full(cfg, verbose=True)
results = out["results"]
results""")

md("## 6. Per-model predictions on the test set")
code("""test_cycles_seq = np.arange(cfg.seq_len, len(out["df"]))
mask_te_seq = np.isin(test_cycles_seq, out["splits"][2])
seq_test_cycles = test_cycles_seq[mask_te_seq]

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(seq_test_cycles, out["yte_s"], "k-", linewidth=2.5, label="True RUL")
for name in ["GRU", "Transformer", "TCN", "Stack"]:
    ax.plot(seq_test_cycles, out["preds_test"][name], "--o", alpha=0.75, markersize=4, label=name)
te_cycles = out["splits"][2]
ax.plot(te_cycles, out["preds_test"]["XGBoost"], ":s", alpha=0.6, markersize=4, label="XGBoost")
ax.plot(te_cycles, out["preds_test"]["LightGBM"], ":^", alpha=0.6, markersize=4, label="LightGBM")
ax.set_xlabel("Cycle index"); ax.set_ylabel("RUL")
ax.set_title("Model predictions on held-out test cycles (interleaved split)")
ax.legend(); plt.tight_layout(); plt.show()""")

md("## 7. MC-dropout uncertainty (Transformer)")
code("""from rul_pipeline import predict_mc_dropout, make_sequences
from sklearn.preprocessing import StandardScaler

scaler = out["scaler"]
X_all = out["df"][out["kept_features"]].values.astype(np.float32)
Xs = scaler.transform(X_all)
X_seq, y_seq = make_sequences(Xs, out["df"]["RUL"].values.astype(np.float32), cfg.seq_len)
seq_target_idx = np.arange(cfg.seq_len, len(out["df"]))
mask_te = np.isin(seq_target_idx, out["splits"][2])
Xte_s = X_seq[mask_te]; yte_s = y_seq[mask_te]

mean, std = predict_mc_dropout(out["models_torch"]["Transformer"], Xte_s, n_samples=50)
mean = np.clip(mean, 0, 1)

fig, ax = plt.subplots(figsize=(11, 4))
xs = seq_target_idx[mask_te]
ax.plot(xs, yte_s, "k-", linewidth=2.5, label="True")
ax.plot(xs, mean, "b--o", markersize=4, label="Transformer mean")
ax.fill_between(xs, mean - 2*std, mean + 2*std, alpha=0.2, label="±2σ (MC-dropout)")
ax.set_xlabel("Cycle"); ax.set_ylabel("RUL"); ax.set_title("Predictive uncertainty (50 MC-dropout passes)")
ax.legend(); plt.tight_layout(); plt.show()""")

md("## 8. Residual analysis — check end-of-life bias")
code("""fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, name in zip(axes, ["Transformer", "GRU", "Stack"]):
    p = out["preds_test"][name]
    r = p - out["yte_s"]
    ax.scatter(out["yte_s"], r, alpha=0.7)
    ax.axhline(0, color="k", linewidth=0.5)
    ax.set_xlabel("True RUL"); ax.set_ylabel("residual (pred - true)")
    ax.set_title(f"{name} (MAE={np.mean(np.abs(r)):.3f})")
plt.tight_layout(); plt.show()""")

md("""## 9. Leakage A/B comparison

Re-run with the two worst leakage offenders (`time_norm`, `cum_MD`) *added back in* as features, to quantify how much of the original notebook's reported R²=0.929 was real signal vs. position leakage.""")
code("""df2 = out["df"].copy()
df2["time_norm"] = np.arange(len(df2)) / len(df2)
df2["cum_MD"] = np.cumsum(np.abs(out["hi"]))
leak_feats = out["kept_features"] + ["time_norm", "cum_MD"]

import torch
from rul_pipeline import (interleaved_split, make_sequences, augment_batch,
                          GRURegressor, train_torch, predict_torch, full_metrics)

X = df2[leak_feats].values.astype(np.float32); y = df2["RUL"].values.astype(np.float32)
tr, va, te = interleaved_split(len(df2), cfg.val_stride, cfg.test_stride, cfg.test_offset)
sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
Xseq, yseq = make_sequences(Xs, y, cfg.seq_len)
sti = np.arange(cfg.seq_len, len(df2))
Xtr_, ytr_ = Xseq[np.isin(sti, tr)], yseq[np.isin(sti, tr)]
Xva_, yva_ = Xseq[np.isin(sti, va)], yseq[np.isin(sti, va)]
Xte_, yte_ = Xseq[np.isin(sti, te)], yseq[np.isin(sti, te)]
Xtr_, ytr_ = augment_batch(Xtr_, ytr_, n_augments=cfg.n_augments)

torch.manual_seed(rp.SEED)
m_leak, _ = train_torch(GRURegressor(Xseq.shape[2], hidden=64, layers=2, dropout=0.3),
                        Xtr_, ytr_, Xva_, yva_, epochs=cfg.epochs, patience=cfg.patience)
p_leak = np.clip(predict_torch(m_leak, Xte_), 0, 1)

clean_row = full_metrics(out["yte_s"], out["preds_test"]["GRU"], "GRU (clean)")
leak_row = full_metrics(yte_, p_leak, "GRU (with time_norm+cum_MD)")
pd.DataFrame([clean_row, leak_row])""")

md("""## 10. Summary

- All reported metrics use an **interleaved 5-stride val / 7-stride test split** so the test set spans the full RUL range (healthy → onset → degradation → failure).
- Target is **piecewise-linear RUL derived from a leakage-free HI** (PCA-reduced waveform MD + telemetry drift, isotonic-monotone, Savitzky–Golay smoothed).
- **HI is never an input feature**; leakage audit drops any feature with R² > 0.95 vs. cycle index.
- Best single model and ensemble are printed in the results table above.

**Next steps to squeeze more:**
- Optuna sweep over `(seq_len, model sizes, dropout, mono_w, augmentation strength)` using blocked-CV objective.
- Add more run-to-failure units if available (would unlock cross-unit generalization — currently the model is only validated on held-out *cycles* of the same unit).
- Try physics-informed loss: penalize predictions that violate monotonicity or exceed HI-implied bounds.""")

nb.cells = cells
nbf.write(nb, "besttt_v2.ipynb")
print("wrote besttt_v2.ipynb —", len(cells), "cells")

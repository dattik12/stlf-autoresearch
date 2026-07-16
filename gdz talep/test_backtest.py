"""
Chronos-2 Backtest: multiple folds, T1 vs T2 karsilastirmasi
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chronos_manager import GDZChronosPipeline

print("=" * 60)
print("GDZ CHRONOS-2 BACKTEST")
print("=" * 60)

pipe = GDZChronosPipeline(
    model_id="amazon/chronos-2",
    add_weather=False,
    use_covariates=False,
)

print(f"\nPanel: {pipe.panel.shape}")

# Backtest: 10 folds, 48h stride (starting from end)
n_folds = 10
results = []
max_idx = len(pipe.panel) - 48

for fold in range(n_folds):
    origin_idx = max_idx - fold * 48
    t0 = time.time()

    try:
        pred = pipe.predict_48h(origin_idx=origin_idx, quantile_levels=[0.1, 0.5, 0.9])
        actual = pipe.panel["y"].iloc[origin_idx:origin_idx + 48].values
        m = pipe.evaluate_horizon(pred, actual, quantile_levels=[0.1, 0.5, 0.9])
        m["fold"] = fold
        m["origin"] = pipe.panel.index[origin_idx]
        results.append(m)
        dt = time.time() - t0
        print(f"  Fold {fold}: origin={m['origin']} T1_MAE={m['T1_MAE']:.0f} T2_MAE={m['T2_MAE']:.0f} ({dt:.0f}s)")
    except Exception as e:
        print(f"  Fold {fold}: ERROR {e}")
        continue

print(f"\n{'='*60}")
print(f"BACKTEST RESULTS ({len(results)} folds)")
print(f"{'='*60}")

import numpy as np
if results:
    for metric in ["T1_MAE", "T2_MAE", "T1_RMSE", "T2_RMSE", "T1_MAPE", "T2_MAPE"]:
        vals = [r[metric] for r in results]
        print(f"  {metric}: mean={np.mean(vals):.1f}  std={np.std(vals):.1f}  min={np.min(vals):.1f}  max={np.max(vals):.1f}")

    t1_all = [r["T1_MAE"] for r in results]
    t2_all = [r["T2_MAE"] for r in results]
    print(f"\n  ★ T1 MAE ort: {np.mean(t1_all):.1f}")
    print(f"  ★ T2 MAE ort: {np.mean(t2_all):.1f}  (FOCUS)")
    print(f"  ★ T2/T1 orani: {np.mean(t2_all)/np.mean(t1_all):.2f}x")

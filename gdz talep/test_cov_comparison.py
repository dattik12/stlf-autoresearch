"""
Chronos-2: covariates ON vs OFF karsilastirmasi
Weather + calendar features'in T2 etkisini olc
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chronos_manager import GDZChronosPipeline
import time, numpy as np

N_FOLDS = 8

for cov_mode, label in [(False, "NO-COV"), (True, "WITH-COV")]:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    pipe = GDZChronosPipeline(
        model_id="amazon/chronos-2",
        add_weather=True if cov_mode else False,
        use_covariates=cov_mode,
    )

    results = []
    max_idx = len(pipe.panel) - 48

    for fold in range(N_FOLDS):
        origin_idx = max_idx - fold * 48
        t0 = time.time()
        try:
            pred = pipe.predict_48h(origin_idx=origin_idx, quantile_levels=[0.1, 0.5, 0.9])
            actual = pipe.panel["y"].iloc[origin_idx:origin_idx + 48].values
            m = pipe.evaluate_horizon(pred, actual, quantile_levels=[0.1, 0.5, 0.9])
            m["fold"] = fold
            results.append(m)
            dt = time.time() - t0
            print(f"  Fold {fold}: T1={m['T1_MAE']:.0f} T2={m['T2_MAE']:.0f} ({dt:.0f}s)")
        except Exception as e:
            print(f"  Fold {fold}: ERROR - {e}")

    if results:
        t1_mae = np.mean([r["T1_MAE"] for r in results])
        t2_mae = np.mean([r["T2_MAE"] for r in results])
        t2_mape = np.mean([r["T2_MAPE"] for r in results])
        print(f"\n  {label} > T1 MAE: {t1_mae:.0f} | T2 MAE: {t2_mae:.0f} | T2 MAPE: {t2_mape:.1f}%")
    else:
        print(f"\n  {label} > HATA: hic fold calismadi")

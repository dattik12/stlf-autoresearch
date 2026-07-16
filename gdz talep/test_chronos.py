"""
Chronos-2 test: model yukle, 48h tahmin, T1/T2 degerlendir
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.chronos_manager import GDZChronosPipeline

print(">>> Loading panel + model...")
t0 = time.time()

pipe = GDZChronosPipeline(
    model_id="amazon/chronos-2",
    add_weather=False,
    use_covariates=False,
)

print(f"Panel: {pipe.panel.shape} | Load time: {time.time()-t0:.0f}s")
print(f"Panel index: {pipe.panel.index[0]} -> {pipe.panel.index[-1]}")

print("\n>>> Single 48h prediction (no covariates)...")
t1 = time.time()
pred = pipe.predict_48h(origin_idx=70000, quantile_levels=[0.1, 0.5, 0.9])
dt = time.time() - t1
print(f"Pred shape: {pred.shape} | Predict time: {dt:.0f}s")

t1_h, t2_h = pipe.split_horizons(pred)
print(f"T1 median (first 6): {pipe.get_median(t1_h, quantile_levels=[0.1, 0.5, 0.9])[:6].round(1)}")
print(f"T2 median (first 6): {pipe.get_median(t2_h, quantile_levels=[0.1, 0.5, 0.9])[:6].round(1)}")

# Evaluate against actuals
actual = pipe.panel['y'].iloc[70000:70048].values
print(f"\nActuals T1 (first 6): {actual[:6].round(1)}")
print(f"Actuals T2 (first 6): {actual[24:30].round(1)}")

metrics = pipe.evaluate_horizon(pred, actual, quantile_levels=[0.1, 0.5, 0.9])
print(f"\n=== RESULTS ===")
for k, v in metrics.items():
    print(f"  {k}: {v:.1f}")

print(f"\n  ★ T2 MAE: {metrics['T2_MAE']:.1f} MWh (FOCUS)")
print(f"  ★ T2 MAPE: {metrics['T2_MAPE']:.1f}%")
print("\nOK!")

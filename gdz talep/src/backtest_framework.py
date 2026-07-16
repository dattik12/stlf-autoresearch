# -*- coding: utf-8 -*-
"""
GDZ STLF - 365-Fold Rolling Backtest Çerçevesi (Faz 1)
=======================================================
Walk-forward origin-bazlı backtest: her origin için T+1:T+48 Chronos-2
tahmini üretilir, gerçek değerlerle karşılaştırılır. İki çıktı üretir:

  - Output/BACKTEST_RESULTS.parquet: fold-bazlı özet (bir satır = bir origin),
    T1/T2 MAE/MAPE/wQL/CRPS + takvim bağlamı (ay, haftasonu, tatil).
  - Output/BACKTEST_HOURLY.parquet: horizon-saati bazlı ayrıntı (bir satır =
    bir origin'in bir forecast saati), saatlik MAE profili / sıcaklık segmenti
    gibi kırılımlar bu tablodan groupby ile üretilir.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import OUTPUT_DIR, WARMUP_PERIOD, NUM_OF_SPLITS

BACKTEST_RESULTS_PATH = os.path.join(OUTPUT_DIR, 'BACKTEST_RESULTS.parquet')
BACKTEST_HOURLY_PATH = os.path.join(OUTPUT_DIR, 'BACKTEST_HOURLY.parquet')

QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> np.ndarray:
    diff = y_true - y_pred
    return np.maximum(q * diff, (q - 1) * diff)


def weighted_quantile_loss(y_true: np.ndarray, quantile_preds: np.ndarray, quantile_levels: list) -> float:
    """GluonTS-tarzi normalize edilmis quantile loss (wQL), tum quantile seviyelerinin ortalamasi."""
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float('nan')
    losses = [
        2.0 * np.sum(pinball_loss(y_true, quantile_preds[:, i], q)) / denom
        for i, q in enumerate(quantile_levels)
    ]
    return float(np.mean(losses))


def crps_approx(y_true: np.ndarray, quantile_preds: np.ndarray, quantile_levels: list) -> float:
    """Quantile grid uzerinden CRPS yaklasik hesabi (pinball loss ortalamasinin 2 katı)."""
    losses = [np.mean(pinball_loss(y_true, quantile_preds[:, i], q)) for i, q in enumerate(quantile_levels)]
    return float(2.0 * np.mean(losses))


def build_origins(panel_index: pd.DatetimeIndex, num_splits: int) -> list:
    """Test dönemi: panelin son noktasindan geriye num_splits gun, her biri bir
    onceki gunun son saati (T=0); forecast T+1:T+48 bu origin'den baslar."""
    end = panel_index[-1] - pd.Timedelta(hours=48)
    origins = pd.date_range(end=end, periods=num_splits, freq='D')
    return [ts for ts in origins if ts in panel_index]


def run_backtest(
    n_folds: int = NUM_OF_SPLITS,
    add_weather: bool = False,
    use_covariates: bool = True,
    save: bool = True,
    chronos_strategy: str = "non-recursive",
    context_length: int = None,
    add_yearly_covariates: bool = False,
    adapter_path: str = None,
) -> tuple:
    """365-fold (veya n_folds) walk-forward Chronos-2 backtest calistirir.
    chronos_strategy: 'non-recursive' (varsayilan, tek forward pass, 48h
    birden) veya 'recursive' (T1 once tahmin edilir, T2 bu tahmini context'e
    geri besleyerek ayri bir forward pass'te tahmin edilir - bkz.
    GDZChronosPipeline.predict_48h_recursive).
    context_length: None ise GDZChronosPipeline varsayilani (2048h) kullanilir.
    add_yearly_covariates: Faz 5.2 pilotu (bkz. chronos_bridge.get_cov_cols) -
    context_length ile birlikte denenmesi gerekiyor (invalidated not).
    adapter_path: LoRA adaptor dizini (bkz. chronos_manager.py::GDZChronosPipeline) -
    None ise zero-shot. ADM'den port edilen turkforecast adaptoru ADM/Aydem verisiyle
    egitildi, GDZ'de dogrudan kullanim once izole pilot ile dogrulanmali.
    Returns: (fold_results_df, hourly_results_df)
    """
    assert chronos_strategy in ("non-recursive", "recursive")
    from chronos_manager import GDZChronosPipeline

    pipe_kwargs = dict(add_weather=add_weather, use_covariates=use_covariates,
                       add_yearly_covariates=add_yearly_covariates, adapter_path=adapter_path)
    if context_length is not None:
        pipe_kwargs["context_length"] = context_length
    pipe = GDZChronosPipeline(**pipe_kwargs)
    panel = pipe.panel
    print(f"[Backtest] Panel: {panel.shape} | {panel.index[0]} -> {panel.index[-1]}")

    origins = build_origins(panel.index, n_folds)
    print(f"[Backtest] {len(origins)} origin uretildi.")

    holiday_col = next((c for c in ["is_religional_holiday", "Milli_Bayram"] if c in panel.columns), None)
    temp_col = "Temp_Avg" if "Temp_Avg" in panel.columns else None

    fold_rows = []
    hourly_rows = []

    for i, origin_ts in enumerate(origins):
        origin_idx = panel.index.get_loc(origin_ts) + 1  # T+1 ilk pozisyon

        if origin_idx < WARMUP_PERIOD:
            continue
        if origin_idx + 48 > len(panel):
            continue

        t0 = time.time()
        try:
            if chronos_strategy == "recursive":
                pred_48h = pipe.predict_48h_recursive(origin_idx=origin_idx, quantile_levels=QUANTILE_LEVELS)
            else:
                pred_48h = pipe.predict_48h(origin_idx=origin_idx, quantile_levels=QUANTILE_LEVELS)
            actual_48h = panel["y"].iloc[origin_idx: origin_idx + 48].values.astype(np.float64)
            fc_index = panel.index[origin_idx: origin_idx + 48]

            median_48h = pipe.get_median(pred_48h, QUANTILE_LEVELS)
            t1_pred, t2_pred = pipe.split_horizons(pred_48h)
            t1_actual, t2_actual = actual_48h[:24], actual_48h[24:]
            t1_median, t2_median = median_48h[:24], median_48h[24:]

            fold_metrics = {
                "fold": i,
                "origin": origin_ts,
                "T1_MAE": float(np.mean(np.abs(t1_actual - t1_median))),
                "T2_MAE": float(np.mean(np.abs(t2_actual - t2_median))),
                "T1_MAPE": float(np.mean(np.abs((t1_actual - t1_median) / (t1_actual + 1e-6))) * 100),
                "T2_MAPE": float(np.mean(np.abs((t2_actual - t2_median) / (t2_actual + 1e-6))) * 100),
                "T1_wQL": weighted_quantile_loss(t1_actual, t1_pred, QUANTILE_LEVELS),
                "T2_wQL": weighted_quantile_loss(t2_actual, t2_pred, QUANTILE_LEVELS),
                "T1_CRPS": crps_approx(t1_actual, t1_pred, QUANTILE_LEVELS),
                "T2_CRPS": crps_approx(t2_actual, t2_pred, QUANTILE_LEVELS),
                "origin_month": origin_ts.month,
                "origin_weekday": origin_ts.dayofweek,
                "origin_is_weekend": int(origin_ts.dayofweek >= 5),
                "origin_is_holiday": int(panel.loc[origin_ts, holiday_col]) if holiday_col else 0,
            }
            fold_rows.append(fold_metrics)

            abs_err = np.abs(actual_48h - median_48h)
            ape = np.abs((actual_48h - median_48h) / (actual_48h + 1e-6)) * 100
            hourly_df = pd.DataFrame({
                "fold": i,
                "origin": origin_ts,
                "timestamp": fc_index,
                "horizon_hour": np.arange(1, 49),
                "horizon_group": ["T1"] * 24 + ["T2"] * 24,
                "actual": actual_48h,
                "pred_median": median_48h,
                "abs_error": abs_err,
                "ape": ape,
                "hour_of_day": fc_index.hour,
                "month": fc_index.month,
                "weekday": fc_index.dayofweek,
                "is_weekend": (fc_index.dayofweek >= 5).astype(int),
                "is_holiday": panel.loc[fc_index, holiday_col].values.astype(int) if holiday_col else 0,
                "temp": panel.loc[fc_index, temp_col].values if temp_col else np.nan,
            })
            hourly_rows.append(hourly_df)

            dt = time.time() - t0
            print(f"  Fold {i+1}/{len(origins)}: origin={origin_ts.date()} "
                  f"T1_MAE={fold_metrics['T1_MAE']:.1f} T2_MAE={fold_metrics['T2_MAE']:.1f} "
                  f"T2_MAPE={fold_metrics['T2_MAPE']:.2f}% ({dt:.1f}s)")
        except Exception as e:
            print(f"  Fold {i}: ERROR - {e}")
            continue

    fold_df = pd.DataFrame(fold_rows)
    hourly_df_all = pd.concat(hourly_rows, ignore_index=True) if hourly_rows else pd.DataFrame()

    if len(fold_df) > 0:
        print(f"\n[Backtest] {len(fold_df)} fold tamamlandi.")
        print(f"  T2 MAE : {fold_df['T2_MAE'].mean():.1f} MWh")
        print(f"  T2 MAPE: {fold_df['T2_MAPE'].mean():.2f}%")
        print(f"  T2 wQL : {fold_df['T2_wQL'].mean():.4f}")

        if save:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            suffix = "_RECURSIVE" if chronos_strategy == "recursive" else ""
            results_path = BACKTEST_RESULTS_PATH.replace(".parquet", f"{suffix}.parquet")
            hourly_path = BACKTEST_HOURLY_PATH.replace(".parquet", f"{suffix}.parquet")
            fold_df.to_parquet(results_path, engine='pyarrow')
            hourly_df_all.to_parquet(hourly_path, engine='pyarrow')
            print(f"[Backtest] Kaydedildi: {results_path}")
            print(f"[Backtest] Kaydedildi: {hourly_path}")

    return fold_df, hourly_df_all


def segment_breakdown(fold_df: pd.DataFrame, hourly_df: pd.DataFrame) -> dict:
    """Planin 8.3'undeki segment kirilimlarini uretir."""
    out = {}
    out["by_horizon_hour"] = hourly_df.groupby("horizon_hour")["abs_error"].mean()
    out["by_month"] = fold_df.groupby("origin_month")[["T1_MAE", "T2_MAE", "T1_MAPE", "T2_MAPE"]].mean()
    out["by_weekend"] = fold_df.groupby("origin_is_weekend")[["T1_MAE", "T2_MAE", "T1_MAPE", "T2_MAPE"]].mean()
    out["by_holiday"] = fold_df.groupby("origin_is_holiday")[["T1_MAE", "T2_MAE", "T1_MAPE", "T2_MAPE"]].mean()
    if hourly_df["temp"].notna().any():
        temp_bins = pd.cut(hourly_df["temp"], bins=[-50, 0, 10, 18, 24, 30, 50])
        out["by_temp_bin"] = hourly_df.groupby(temp_bins, observed=True)["abs_error"].mean()
    t1_t2 = fold_df[["T1_MAE", "T2_MAE"]].mean()
    out["t1_vs_t2_ratio"] = t1_t2["T2_MAE"] / t1_t2["T1_MAE"]
    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GDZ 365-Fold Rolling Backtest')
    parser.add_argument('--folds', type=int, default=NUM_OF_SPLITS, help='Fold (origin) sayisi')
    parser.add_argument('--weather', action='store_true', help='Hava durumu ekle')
    parser.add_argument('--no-cov', dest='use_covariates', action='store_false', help='Kovaryatlari kapat')
    parser.add_argument('--strategy', choices=['non-recursive', 'recursive'], default='non-recursive',
                        help='Chronos T+2 stratejisi')
    parser.add_argument('--context-length', type=int, default=None, help='Faz 5.2: Chronos context uzunlugu (saat)')
    parser.add_argument('--yearly-cov', action='store_true', help='Faz 5.2: yillik/haftalik kovaryatlari ekle')
    parser.add_argument('--adapter-path', type=str, default=None, help='Faz E: LoRA adaptor dizini (Output/Model/gdz_chronos_lora)')
    parser.set_defaults(use_covariates=True)
    args = parser.parse_args()

    fold_df, hourly_df = run_backtest(
        n_folds=args.folds, add_weather=args.weather, use_covariates=args.use_covariates,
        adapter_path=args.adapter_path,
        chronos_strategy=args.strategy, context_length=args.context_length,
        add_yearly_covariates=args.yearly_cov,
    )

    if len(fold_df) > 0:
        seg = segment_breakdown(fold_df, hourly_df)
        print("\n=== Saatlik MAE profili (horizon_hour) ===")
        print(seg["by_horizon_hour"])
        print("\n=== Aylik kirilim ===")
        print(seg["by_month"])
        print("\n=== Haftaici/Haftasonu kirilim ===")
        print(seg["by_weekend"])
        print("\n=== Tatil/Normal kirilim ===")
        print(seg["by_holiday"])
        if "by_temp_bin" in seg:
            print("\n=== Sicaklik segmenti kirilimi ===")
            print(seg["by_temp_bin"])
        print(f"\n=== T2/T1 MAE orani: {seg['t1_vs_t2_ratio']:.2f}x ===")

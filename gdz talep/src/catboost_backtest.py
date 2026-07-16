# -*- coding: utf-8 -*-
"""
CatBoost-T1/T2 walk-forward backtest (Faz D — base-model cesitliligi).

`src/gbdt_backtest.py`'nin AYNI mimarisini kopyalar (test penceresinden ONCE
bir kez egitim + tum 365 origin'i tek seferde batch tahmin - GDZ'nin zaten
validate ettigi ucuz desen, ADM referans projesinin pahali per-fold-retrain
CatBoost mimarisi KOPYALANMADI, bkz. plan). Ayni feature setlerini
(`src/gbdt_features.py::build_t1_dataset`/`build_t2_dataset`/
`apply_recursive_substitution`) reuse eder - stacking.py'nin duz okuyabilmesi
icin GBDT ile AYNI hourly/results semasinda Output/CATBOOST_BACKTEST_*.parquet
uretir.
"""
import os
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import OUTPUT_DIR, PARQUET_CACHE, NUM_OF_SPLITS, WEATHER_FC_CACHE
from gbdt_features import (
    build_t1_dataset, build_t2_dataset, apply_recursive_substitution,
    T2_RECURSIVE_LOAD_COLS,
)
from backtest_framework import build_origins

CATBOOST_RESULTS_PATH = os.path.join(OUTPUT_DIR, 'CATBOOST_BACKTEST_RESULTS.parquet')
CATBOOST_HOURLY_PATH = os.path.join(OUTPUT_DIR, 'CATBOOST_BACKTEST_HOURLY.parquet')

CAT_PARAMS = dict(
    loss_function='MAE',
    eval_metric='MAPE',
    iterations=1000,
    depth=6,
    learning_rate=0.03,
    l2_leaf_reg=3.0,
    random_seed=42,
    verbose=False,
)


def _fit_predict(train_X: pd.DataFrame, train_y: pd.Series, predict_X: pd.DataFrame):
    model = CatBoostRegressor(**CAT_PARAMS)
    model.fit(train_X, train_y)
    return pd.Series(model.predict(predict_X), index=predict_X.index), model


def run_catboost_backtest(n_folds: int = NUM_OF_SPLITS, save: bool = True,
                          t2_weather: bool = False, t2_weather_forecast: bool = False,
                          catboost_t2_drop_momentum: bool = False):
    """t2_weather_forecast: GBDT-T2 ile ayni desen (bkz. gbdt_backtest.py) - production
    karsilastirmasi icin varsayilan davranisla eslesmesi gerekiyor, cagiran taraf
    True gecmeli (bkz. Faz D2 dogrulama).

    catboost_t2_drop_momentum: Faz D0 - ADM referans projesinde tespit edilen somut
    risk (config.py: "CAT: A2 best solo; A1 harms T+2", HANDOFF.md: "CAT swing-T2'de
    -0.07") - momentum/recursive kolonlar (T2_RECURSIVE_LOAD_COLS) CatBoost-T2'yi
    ADM'de kotulestirmis. True iken bu kolonlar T2 feature setinden COMPLETELY
    cikarilir (egitim VE tahmin) - GDZ verisinde de ayni sorun var mi A/B'lemek icin.
    """
    if t2_weather_forecast:
        t2_weather = True
    df = pd.read_parquet(PARQUET_CACHE)

    X1, y1 = build_t1_dataset(df)
    X2, y2 = build_t2_dataset(df, include_weather=t2_weather)

    if catboost_t2_drop_momentum:
        drop_cols = [c for c in T2_RECURSIVE_LOAD_COLS if c in X2.columns]
        X2 = X2.drop(columns=drop_cols)
        print(f"[CatBoost] Faz D0: T2 momentum kolonlari cikarildi ({len(drop_cols)} kolon)")

    origins = build_origins(df.index, n_folds)
    test_start = origins[0]
    test_end = origins[-1] + pd.Timedelta(hours=48)

    train_mask = df.index <= test_start
    test_mask = (df.index > test_start) & (df.index <= test_end)

    train1 = X1[train_mask].dropna()
    y1_train = y1.loc[train1.index]
    train2 = X2[train_mask].dropna()
    y2_train = y2.loc[train2.index]

    print(f"[CatBoost] T1 egitim: {train1.shape} | T2 egitim: {train2.shape}")
    print(f"[CatBoost] Test penceresi: {test_start} -> {test_end} ({test_mask.sum()} saat)")

    pred1_all, model1 = _fit_predict(train1, y1_train, X1[test_mask])

    # Recursive/plug-in T1 proxy: GBDT-T1 mimarisiyle ayni desen - GBDT-T1 +
    # Chronos-T1 (varsa) ortalamasi (T2'nin momentum feature'lari icin).
    t1_proxy = pred1_all
    chronos_hourly_path = os.path.join(OUTPUT_DIR, 'BACKTEST_HOURLY.parquet')
    if os.path.exists(chronos_hourly_path):
        hourly = pd.read_parquet(chronos_hourly_path)
        chronos_t1 = hourly.loc[hourly['horizon_group'] == 'T1'].set_index('timestamp')['pred_median']
        chronos_t1 = chronos_t1.reindex(pred1_all.index)
        t1_proxy = pred1_all.where(chronos_t1.isna(), (pred1_all + chronos_t1) / 2.0)
        print(f"[CatBoost] Recursive T1 proxy: CatBoost-T1 + Chronos-T1 ortalamasi ({chronos_t1.notna().sum()}/{len(pred1_all)} saat Chronos'tan)")
    else:
        print("[CatBoost] Recursive T1 proxy: sadece CatBoost-T1 (Chronos BACKTEST_HOURLY.parquet bulunamadi)")

    if catboost_t2_drop_momentum:
        X2_test_recursive = X2[test_mask]
    else:
        X2_test_recursive = apply_recursive_substitution(X2[test_mask], df, t1_proxy)

    if t2_weather_forecast:
        fc = pd.read_parquet(WEATHER_FC_CACHE)
        raw_weather_cols = [c for c in fc.columns if c in X2_test_recursive.columns]
        fc_aligned = fc.reindex(X2_test_recursive.index)
        missing = fc_aligned[raw_weather_cols].isna().any(axis=1).sum()
        print(f"[CatBoost] Faz 2.5b: {len(raw_weather_cols)} raw hava kolonu gercek forecast ile degistirildi "
              f"({missing}/{len(X2_test_recursive)} eksik satir - actual'a fallback)")
        fc_vals = fc_aligned[raw_weather_cols]
        for c in raw_weather_cols:
            X2_test_recursive[c] = fc_vals[c].where(fc_vals[c].notna(), X2_test_recursive[c])

    pred2_all, model2 = _fit_predict(train2, y2_train, X2_test_recursive)
    actual_all = df.loc[test_mask, "GDZ_Dagitilan_Enerji_MWh"]

    results = []
    hourly_rows = []
    for i, origin_ts in enumerate(origins):
        t1_idx = pd.date_range(origin_ts + pd.Timedelta(hours=1), periods=24, freq='h')
        t2_idx = pd.date_range(origin_ts + pd.Timedelta(hours=25), periods=24, freq='h')
        if t1_idx[-1] not in pred1_all.index or t2_idx[-1] not in pred2_all.index:
            continue

        t1_actual = actual_all.loc[t1_idx].values.astype(np.float64)
        t2_actual = actual_all.loc[t2_idx].values.astype(np.float64)
        t1_pred = pred1_all.loc[t1_idx].values
        t2_pred = pred2_all.loc[t2_idx].values

        results.append({
            "fold": i,
            "origin": origin_ts,
            "T1_MAE": float(np.mean(np.abs(t1_actual - t1_pred))),
            "T2_MAE": float(np.mean(np.abs(t2_actual - t2_pred))),
            "T1_MAPE": float(np.mean(np.abs((t1_actual - t1_pred) / (t1_actual + 1e-6))) * 100),
            "T2_MAPE": float(np.mean(np.abs((t2_actual - t2_pred) / (t2_actual + 1e-6))) * 100),
            "origin_month": origin_ts.month,
            "origin_weekday": origin_ts.dayofweek,
            "origin_is_weekend": int(origin_ts.dayofweek >= 5),
        })

        hourly_rows.append(pd.DataFrame({
            "fold": i,
            "origin": origin_ts,
            "timestamp": t1_idx.append(t2_idx),
            "horizon_hour": np.arange(1, 49),
            "horizon_group": ["T1"] * 24 + ["T2"] * 24,
            "actual": np.concatenate([t1_actual, t2_actual]),
            "pred_median": np.concatenate([t1_pred, t2_pred]),
        }))

    results_df = pd.DataFrame(results)
    hourly_df = pd.concat(hourly_rows, ignore_index=True) if hourly_rows else pd.DataFrame()
    print(f"\n[CatBoost] {len(results_df)} fold tamamlandi.")
    print(f"  T1 MAE : {results_df['T1_MAE'].mean():.1f} MWh | T1 MAPE: {results_df['T1_MAPE'].mean():.2f}%")
    print(f"  T2 MAE : {results_df['T2_MAE'].mean():.1f} MWh | T2 MAPE: {results_df['T2_MAPE'].mean():.2f}%")

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        results_df.to_parquet(CATBOOST_RESULTS_PATH, engine='pyarrow')
        hourly_df.to_parquet(CATBOOST_HOURLY_PATH, engine='pyarrow')
        print(f"[CatBoost] Kaydedildi: {CATBOOST_RESULTS_PATH}")
        print(f"[CatBoost] Kaydedildi: {CATBOOST_HOURLY_PATH}")

    return results_df, hourly_df, model1, model2


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GDZ CatBoost-T1/T2 Walk-Forward Backtest')
    parser.add_argument('--folds', type=int, default=NUM_OF_SPLITS)
    parser.add_argument('--t2-weather', action='store_true', help='T2 ye actual-weather forecast proxy ekle')
    parser.add_argument('--t2-weather-forecast', action='store_true', help='Test penceresinde gercek Open-Meteo forecast kullan')
    parser.add_argument('--drop-momentum', action='store_true', help='Faz D0: T2 momentum kolonlarini cikar (ADM gotcha testi)')
    args = parser.parse_args()
    run_catboost_backtest(n_folds=args.folds, t2_weather=args.t2_weather,
                          t2_weather_forecast=args.t2_weather_forecast,
                          catboost_t2_drop_momentum=args.drop_momentum)

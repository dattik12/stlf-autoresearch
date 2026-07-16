# -*- coding: utf-8 -*-
"""
GBDT-T1/T2 walk-forward backtest (Faz 2).

GBDT-T1 ve GBDT-T2 modelleri test penceresinden ONCEKI veriyle bir kez
egitilir (sabit model), sonra Chronos backtest'iyle (src/backtest_framework.py)
AYNI 365 origin uzerinde tahmin uretilip Output/GBDT_BACKTEST_RESULTS.parquet'e
kaydedilir - boylece iki yontem birebir karsilastirilabilir.
"""
import os
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import OUTPUT_DIR, PARQUET_CACHE, NUM_OF_SPLITS, WEATHER_FC_CACHE
from gbdt_features import build_t1_dataset, build_t2_dataset, apply_recursive_substitution, TARGET_COL
from backtest_framework import build_origins

LAG168_COL = f"{TARGET_COL}_Lag168h"


def _apply_target_transform(y: pd.Series, transform: str, ref: pd.Series = None) -> pd.Series:
    """T2 hedef donusumu (Faz C-i): agac tabanli GBDT, egitim setindeki max
    hedef degerini asamaz (ekstrapolasyon tavani - bkz. Faz C0 teshisi: train
    max 3873 MWh < test max 4121, sicak-peak saatlerde -%6.70 sistematik
    dusuk tahmin). 'ratio_lag168' hedefi mutlak seviyeyi (Lag168h - guvenli,
    T2 icin k=168>=48) 'baz' olarak disari cikarir, model sadece ORANI
    ogrenir - baz kendisi de rekor kirdigi icin (sicak hafta bir onceki
    sicak haftaya gore), oran egitim aralaginin disina TASMAYABILIR (mutlak
    y tasarken bile). 'log' sadece monotonik donusum - ayni tavan sorununu
    tasir (referans olarak tutuluyor, cozum degil)."""
    if transform == "none":
        return y
    if transform == "log":
        return np.log1p(y)
    if transform == "ratio_lag168":
        return y / (ref.to_numpy() + 1.0)
    raise ValueError(f"Bilinmeyen target_transform: {transform}")


def _invert_target_transform(pred: np.ndarray, transform: str, ref: np.ndarray = None) -> np.ndarray:
    if transform == "none":
        return pred
    if transform == "log":
        return np.expm1(pred)
    if transform == "ratio_lag168":
        return pred * (ref + 1.0)
    raise ValueError(f"Bilinmeyen target_transform: {transform}")

GBDT_RESULTS_PATH = os.path.join(OUTPUT_DIR, 'GBDT_BACKTEST_RESULTS.parquet')
GBDT_HOURLY_PATH = os.path.join(OUTPUT_DIR, 'GBDT_BACKTEST_HOURLY.parquet')

LGB_PARAMS = dict(
    objective='regression',
    n_estimators=1000,
    num_leaves=63,
    learning_rate=0.03,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=5,
    min_child_samples=20,
    verbosity=-1,
)


def _fit_predict(train_X: pd.DataFrame, train_y: pd.Series, predict_X: pd.DataFrame, weekend_split: bool):
    """weekend_split=False: tek model. True: hafta ici / hafta sonu icin ayri
    LightGBM modelleri (ADM referans projesindeki ENABLE_WEEKEND_SPLIT_LGBM/XGB
    - hafta sonu tuketim profili farkli oldugu icin doğrulanmış teknik)."""
    if not weekend_split:
        model = lgb.LGBMRegressor(**LGB_PARAMS)
        model.fit(train_X, train_y)
        return pd.Series(model.predict(predict_X), index=predict_X.index), model

    wd_mask = (train_X['Is_Weekend'] == 0).to_numpy()
    we_mask = ~wd_mask
    model_wd = lgb.LGBMRegressor(**LGB_PARAMS)
    model_wd.fit(train_X[wd_mask], train_y[wd_mask])
    model_we = lgb.LGBMRegressor(**LGB_PARAMS)
    model_we.fit(train_X[we_mask], train_y[we_mask])

    pred = pd.Series(np.nan, index=predict_X.index, dtype=float)
    p_wd_mask = (predict_X['Is_Weekend'] == 0).to_numpy()
    p_we_mask = ~p_wd_mask
    pred.iloc[p_wd_mask] = model_wd.predict(predict_X[p_wd_mask])
    pred.iloc[p_we_mask] = model_we.predict(predict_X[p_we_mask])
    return pred, (model_wd, model_we)


def run_gbdt_backtest(n_folds: int = NUM_OF_SPLITS, save: bool = True, weekend_split: bool = False,
                      t2_weather: bool = False, t2_weather_forecast: bool = False,
                      t1_proxy_source: str = "avg", t2_target_transform: str = "none"):
    """t2_weather_forecast (Faz 2.5b): egitimde actual hava kullanilir (2.5a ile
    ayni), TEST penceresinde raw hava kolonlari gercek Open-Meteo Historical
    Forecast API degerleriyle degistirilir (WEATHER_FC_CACHE) - actual-proxy
    tavaniyla gercek deploy senaryosu arasindaki farki olcer. t2_weather=True
    varsayilir (forecast sadece hava zaten dahilse anlamli).

    t1_proxy_source (Deney 2): 'avg' (varsayilan) = GBDT-T1 + Chronos-T1 ortalamasi.
    'stacked' = Output/STACKED_RESULTS.parquet'teki T1 stacked_pred kolonu (rolling-ridge,
    MAPE 1.91% - GBDT-T1 modeli T2'nin recursive proxy'sinden BAGIMSIZ egitildigi icin bu
    dosyanin onceki bir run'dan kalmasi sorun degil). Daha temiz momentum sinyali,
    T2'nin ogleden-sonra pik saatlerindeki hata siramasini hedefler.

    t2_target_transform (Faz C-i): 'none' (varsayilan), 'log' veya 'ratio_lag168' -
    bkz. _apply_target_transform docstring. Sadece T2 modeline uygulanir (ekstrapolasyon
    tavani sadece T2 sicak-peak segmentinde teshis edildi, Faz C0)."""
    if t2_weather_forecast:
        t2_weather = True
    df = pd.read_parquet(PARQUET_CACHE)

    X1, y1 = build_t1_dataset(df)
    X2, y2 = build_t2_dataset(df, include_weather=t2_weather)

    origins = build_origins(df.index, n_folds)
    test_start = origins[0]
    test_end = origins[-1] + pd.Timedelta(hours=48)

    train_mask = df.index <= test_start
    test_mask = (df.index > test_start) & (df.index <= test_end)

    train1 = X1[train_mask].dropna()
    y1_train = y1.loc[train1.index]
    train2 = X2[train_mask].dropna()
    y2_train = y2.loc[train2.index]

    print(f"[GBDT] T1 egitim: {train1.shape} | T2 egitim: {train2.shape} | weekend_split={weekend_split}")
    print(f"[GBDT] Test penceresi: {test_start} -> {test_end} ({test_mask.sum()} saat)")

    pred1_all, model1 = _fit_predict(train1, y1_train, X1[test_mask], weekend_split)

    # Recursive/plug-in icin T1 proxy: GBDT-T1 + Chronos-T1 (varsa) ortalamasi
    # - ADM referans projesi recursive_evaluator.py'deki coklu-model ensemble
    # mantigina uyumlu (tek modelden daha az gurultulu momentum sinyali).
    t1_proxy = pred1_all
    stacked_results_path = os.path.join(OUTPUT_DIR, 'STACKED_RESULTS.parquet')
    if t1_proxy_source == "stacked" and os.path.exists(stacked_results_path):
        stacked = pd.read_parquet(stacked_results_path)
        stacked_t1 = stacked.loc[stacked['horizon_group'] == 'T1'].set_index('timestamp')['stacked_pred']
        stacked_t1 = stacked_t1.reindex(pred1_all.index)
        t1_proxy = pred1_all.where(stacked_t1.isna(), stacked_t1)
        print(f"[GBDT] Recursive T1 proxy: STACKED T1 (rolling-ridge) ({stacked_t1.notna().sum()}/{len(pred1_all)} saat stacked'tan)")
    else:
        chronos_hourly_path = os.path.join(OUTPUT_DIR, 'BACKTEST_HOURLY.parquet')
        if os.path.exists(chronos_hourly_path):
            hourly = pd.read_parquet(chronos_hourly_path)
            chronos_t1 = hourly.loc[hourly['horizon_group'] == 'T1'].set_index('timestamp')['pred_median']
            chronos_t1 = chronos_t1.reindex(pred1_all.index)
            t1_proxy = pred1_all.where(chronos_t1.isna(), (pred1_all + chronos_t1) / 2.0)
            print(f"[GBDT] Recursive T1 proxy: GBDT-T1 + Chronos-T1 ortalamasi ({chronos_t1.notna().sum()}/{len(pred1_all)} saat Chronos'tan)")
        else:
            print("[GBDT] Recursive T1 proxy: sadece GBDT-T1 (Chronos BACKTEST_HOURLY.parquet bulunamadi)")

    # Recursive/plug-in: T2'nin Lag24h-ailesi feature'lari gercek (bilinmeyen)
    # deger yerine T1 proxy tahminiyle degistirilir (ADM referans projesi
    # recursive_evaluator.py'den uyarlandi - "momentum sinyali" en buyuk T+2
    # iyilestirmesi olarak dogrulanmis).
    X2_test_recursive = apply_recursive_substitution(X2[test_mask], df, t1_proxy)

    if t2_weather_forecast:
        fc = pd.read_parquet(WEATHER_FC_CACHE)
        raw_weather_cols = [c for c in fc.columns if c in X2_test_recursive.columns]
        fc_aligned = fc.reindex(X2_test_recursive.index)
        missing = fc_aligned[raw_weather_cols].isna().any(axis=1).sum()
        print(f"[GBDT] Faz 2.5b: {len(raw_weather_cols)} raw hava kolonu gercek forecast ile degistirildi "
              f"({missing}/{len(X2_test_recursive)} eksik satir - actual'a fallback)")
        fc_vals = fc_aligned[raw_weather_cols]
        for c in raw_weather_cols:
            X2_test_recursive[c] = fc_vals[c].where(fc_vals[c].notna(), X2_test_recursive[c])

    if t2_target_transform == "none":
        y2_train_fit = y2_train
    else:
        ref_train = train2[LAG168_COL] if t2_target_transform == "ratio_lag168" else None
        y2_train_fit = _apply_target_transform(y2_train, t2_target_transform, ref_train)

    pred2_all_fit, model2 = _fit_predict(train2, y2_train_fit, X2_test_recursive, weekend_split)

    if t2_target_transform == "none":
        pred2_all = pred2_all_fit
    else:
        ref_test = X2_test_recursive[LAG168_COL] if t2_target_transform == "ratio_lag168" else None
        pred2_all = pd.Series(
            _invert_target_transform(pred2_all_fit.to_numpy(), t2_target_transform,
                                     ref_test.to_numpy() if ref_test is not None else None),
            index=pred2_all_fit.index,
        )
        print(f"[GBDT] Faz C-i: T2 target_transform={t2_target_transform} uygulandi ve geri cevrildi")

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
    print(f"\n[GBDT] {len(results_df)} fold tamamlandi.")
    print(f"  T1 MAE : {results_df['T1_MAE'].mean():.1f} MWh | T1 MAPE: {results_df['T1_MAPE'].mean():.2f}%")
    print(f"  T2 MAE : {results_df['T2_MAE'].mean():.1f} MWh | T2 MAPE: {results_df['T2_MAPE'].mean():.2f}%")

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        results_df.to_parquet(GBDT_RESULTS_PATH, engine='pyarrow')
        hourly_df.to_parquet(GBDT_HOURLY_PATH, engine='pyarrow')
        print(f"[GBDT] Kaydedildi: {GBDT_RESULTS_PATH}")
        print(f"[GBDT] Kaydedildi: {GBDT_HOURLY_PATH}")

    return results_df, hourly_df, model1, model2


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GDZ GBDT-T1/T2 Walk-Forward Backtest')
    parser.add_argument('--folds', type=int, default=NUM_OF_SPLITS)
    parser.add_argument('--weekend-split', action='store_true', help='Hafta ici/sonu icin ayri modeller')
    parser.add_argument('--t2-weather', action='store_true', help='Faz 2.5a: T2 ye actual-weather forecast proxy ekle')
    parser.add_argument('--t2-weather-forecast', action='store_true', help='Faz 2.5b: test penceresinde gercek Open-Meteo forecast kullan')
    parser.add_argument('--t1-proxy-source', choices=['avg', 'stacked'], default='avg', help='Deney 2: recursive substitution icin T1 proxy kaynagi')
    parser.add_argument('--t2-target-transform', choices=['none', 'log', 'ratio_lag168'], default='none', help='Faz C-i: T2 hedef donusumu (ekstrapolasyon tavani icin)')
    args = parser.parse_args()
    run_gbdt_backtest(n_folds=args.folds, weekend_split=args.weekend_split, t2_weather=args.t2_weather,
                      t2_weather_forecast=args.t2_weather_forecast, t1_proxy_source=args.t1_proxy_source,
                      t2_target_transform=args.t2_target_transform)

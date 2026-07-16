# -*- coding: utf-8 -*-
"""
Adaptive Stacking (Faz 3) - Chronos-2 + GBDT ensemble.

"Rolling ridge" stratejisi: ADM referans projesindeki src/adaptive_stacking.py
icinde "hourly_ridge" alternatifine karsi A/B testte kazanan strateji buydu -
tum saatler icin TEK bir Ridge regresyonu, sadece gecmis fold'larin son
lookback_folds penceresiyle egitilip, siradaki fold'a uygulanir (walk-forward,
leak-safe). T1 ve T2 icin AYRI ridge fit edilir (planin 6.2'sindeki
horizon-spesifik agirlik fikriyle uyumlu - T2'de Chronos'un agirligi daha
yuksek cikmasi beklenir).
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import OUTPUT_DIR

STACKED_RESULTS_PATH = os.path.join(OUTPUT_DIR, 'STACKED_RESULTS.parquet')


def rolling_ridge_stack(
    actual: pd.Series,
    fold_ids: pd.Series,
    preds: dict,
    lookback_folds: int = 240,
    alpha: float = 10.0,
    min_history_folds: int = 30,
    fallback_mode: str = "pred_a",
) -> tuple:
    """Fold-kronolojik walk-forward ridge stacking, N model (Faz D: 2'den 3'e -
    CatBoost - genellestirildi, imzasi degisti: pred_a/pred_b yerine
    {isim: pred_series} dict'i).

    Her fold icin SADECE o fold'dan ONCEKI (en fazla lookback_folds tanesi)
    fold'larla egitilen bir Ridge(actual ~ preds[...]) modeli, o fold'un
    tahminlerini uretir. Yetersiz gecmisi olan erken fold'lar icin fallback:
      fallback_mode="pred_a" (varsayilan): preds'teki ILK model (dict sirasi
        - cagiran taraf Chronos'u ilk sıraya koyar) kullanilir - Chronos T2'de
        daha guclu model iken dogruydu.
      fallback_mode="avg": preds'teki TUM modellerin esit-agirlikli ortalamasi.
        Faz 2.5 sonrasi GBDT-T2 Chronos-T2'den guclu oldugundan erken-fold
        penceresinde ortalama daha iyi cikiyor (segment analizi 2026-07-02:
        erken T2 %2.72 -> %2.28).

    weights_log kolonlari dinamik: her preds anahtari icin "w_<isim>" (2-model
    cagrida "w_chronos"/"w_gbdt" - eski davranisla ayni isimler, geriye uyumlu).

    Returns: (stacked_preds: pd.Series, weights_log: pd.DataFrame)
    """
    assert fallback_mode in ("pred_a", "avg")
    names = list(preds.keys())
    unique_folds = sorted(fold_ids.unique())
    stacked = pd.Series(np.nan, index=actual.index, dtype=float)
    weights_log = []

    for fid in unique_folds:
        cur_mask = (fold_ids == fid).to_numpy()
        past_mask = (fold_ids < fid).to_numpy()

        if past_mask.sum() < min_history_folds * 24:
            if fallback_mode == "avg":
                stacked.loc[cur_mask] = np.mean(
                    [preds[n].loc[cur_mask].to_numpy() for n in names], axis=0
                )
                w = {f"w_{n}": 1.0 / len(names) for n in names}
            else:
                first = names[0]
                stacked.loc[cur_mask] = preds[first].loc[cur_mask].to_numpy()
                w = {f"w_{n}": (1.0 if n == first else 0.0) for n in names}
            weights_log.append({"fold": fid, **w, "intercept": 0.0, "fallback": True})
            continue

        past_folds_all = np.array(sorted(fold_ids[past_mask].unique()))
        recent_folds = past_folds_all[-lookback_folds:] if len(past_folds_all) > lookback_folds else past_folds_all
        train_mask = fold_ids.isin(recent_folds).to_numpy()

        X_train = np.column_stack([preds[n].loc[train_mask].to_numpy() for n in names])
        y_train = actual.loc[train_mask].to_numpy()

        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(X_train, y_train)

        X_cur = np.column_stack([preds[n].loc[cur_mask].to_numpy() for n in names])
        stacked.loc[cur_mask] = ridge.predict(X_cur)
        w = {f"w_{n}": float(c) for n, c in zip(names, ridge.coef_)}
        weights_log.append({"fold": fid, **w, "intercept": float(ridge.intercept_), "fallback": False})

    return stacked, pd.DataFrame(weights_log)


# NOT (2026-07-02): fallback_mode="avg" ve holiday_route_to_gbdt=True, tam
# 365-fold A/B'de dogrulanip production default'u yapildi (T2 MAPE 2.477->2.409,
# T1 notr, bayram segMAPE 9.18->7.52). Baseline Output/_result_faz2.5b/'de.
def run_stacking(lookback_folds: int = 240, alpha: float = 10.0, min_history_folds: int = 30, save: bool = True,
                 fallback_mode: str = "avg", holiday_route_to_gbdt: bool = True, use_catboost: bool = False):
    """use_catboost (Faz D): True ise Output/CATBOOST_BACKTEST_HOURLY.parquet varsa
    3. model olarak stacking'e dahil edilir (2->3 model ridge). Dosya yoksa
    uyarip 2-model davranisa duser (backward-compatible, varsayilan False)."""
    chronos = pd.read_parquet(os.path.join(OUTPUT_DIR, 'BACKTEST_HOURLY.parquet'))
    gbdt = pd.read_parquet(os.path.join(OUTPUT_DIR, 'GBDT_BACKTEST_HOURLY.parquet'))

    # NOT: 'timestamp' tek basina benzersiz DEGIL - ardisik gunluk origin'lerin
    # 48h pencereleri 24h ortustugu icin her timestamp iki kez gecer (bir
    # fold'un T1'i, bir onceki fold'un T2'si). Yanlis cift eslesmeyi (cross-join)
    # onlemek icin (timestamp, horizon_group) birlikte join anahtari olmali.
    merged = chronos[['fold', 'timestamp', 'horizon_hour', 'horizon_group', 'actual', 'pred_median']].rename(
        columns={'pred_median': 'chronos_pred'}
    ).merge(
        gbdt[['timestamp', 'horizon_group', 'pred_median']].rename(columns={'pred_median': 'gbdt_pred'}),
        on=['timestamp', 'horizon_group'], how='inner',
    )

    catboost_path = os.path.join(OUTPUT_DIR, 'CATBOOST_BACKTEST_HOURLY.parquet')
    if use_catboost and os.path.exists(catboost_path):
        catboost = pd.read_parquet(catboost_path)
        merged = merged.merge(
            catboost[['timestamp', 'horizon_group', 'pred_median']].rename(columns={'pred_median': 'catboost_pred'}),
            on=['timestamp', 'horizon_group'], how='inner',
        )
        print("[Stacking] Faz D: CatBoost dahil edildi (3-model stacking)")
    elif use_catboost:
        print(f"[Stacking] use_catboost=True ama {catboost_path} bulunamadi - 2-model stacking'e devam")
        use_catboost = False

    merged = merged.sort_values('timestamp').reset_index(drop=True)
    assert not merged.duplicated(subset=['timestamp', 'horizon_group']).any(), "Merge sonrasi duplicate (timestamp,horizon_group) var - join hatasi"
    print(f"[Stacking] Birlesik tablo: {merged.shape}")

    pred_cols = {"chronos": "chronos_pred", "gbdt": "gbdt_pred"}
    if use_catboost:
        pred_cols["catboost"] = "catboost_pred"

    results_by_group = {}
    for group in ('T1', 'T2'):
        sub = merged[merged['horizon_group'] == group].reset_index(drop=True)
        preds = {name: sub[col] for name, col in pred_cols.items()}
        stacked, weights = rolling_ridge_stack(
            actual=sub['actual'], fold_ids=sub['fold'], preds=preds,
            lookback_folds=lookback_folds, alpha=alpha, min_history_folds=min_history_folds,
            fallback_mode=fallback_mode,
        )
        sub = sub.copy()
        sub['stacked_pred'] = stacked.to_numpy()
        results_by_group[group] = (sub, weights)

    # Faz B (bayram routing): T2'de dini bayram saatlerinde stacked -> GBDT.
    # Takvimden a-priori bilinir (leak-free); global ridge bayramda berbat olan
    # Chronos'u surukledigi icin GBDT-only o segmentte daha iyi (segment analizi
    # 2026-07-02: bayram segMAPE %9.18 -> %7.52). Sadece T2 icin uygulanir.
    if holiday_route_to_gbdt:
        from config import PARQUET_CACHE
        prep_hol = pd.read_parquet(PARQUET_CACHE, columns=['is_religional_holiday'])
        sub_t2 = results_by_group['T2'][0]
        hol = prep_hol['is_religional_holiday'].reindex(sub_t2['timestamp']).fillna(0).to_numpy()
        mask = hol == 1
        sub_t2.loc[mask, 'stacked_pred'] = sub_t2.loc[mask, 'gbdt_pred'].to_numpy()
        print(f"[Stacking] Bayram routing: {int(mask.sum())} T2 saati stacked->GBDT'ye yonlendirildi")

    def _mae_mape(actual, pred):
        actual = actual.to_numpy(dtype=np.float64)
        pred = np.asarray(pred, dtype=np.float64)
        mae = float(np.mean(np.abs(actual - pred)))
        mape = float(np.mean(np.abs((actual - pred) / (actual + 1e-6))) * 100)
        return mae, mape

    print(f"\n{'Horizon':<8}{'Model':<12}{'MAE':>10}{'MAPE':>10}")
    summary = []
    for group in ('T1', 'T2'):
        sub, weights = results_by_group[group]
        # sadece fallback olmayan (gercek stacking uygulanan) fold'lar uzerinden
        # adil karsilastirma - ilk min_history_folds fold'da stacking=chronos zaten.
        model_display = [('Chronos', 'chronos_pred'), ('GBDT', 'gbdt_pred')]
        if use_catboost:
            model_display.append(('CatBoost', 'catboost_pred'))
        model_display.append(('Stacked', 'stacked_pred'))
        for label, col in model_display:
            mae, mape = _mae_mape(sub['actual'], sub[col])
            print(f"{group:<8}{label:<12}{mae:>10.1f}{mape:>9.2f}%")
            summary.append({"horizon": group, "model": label, "MAE": mae, "MAPE": mape})

        stacked_only = sub[~weights.set_index('fold').loc[sub['fold'], 'fallback'].to_numpy()]
        if len(stacked_only) > 0:
            mae, mape = _mae_mape(stacked_only['actual'], stacked_only['stacked_pred'])
            print(f"{group:<8}{'Stacked*':<12}{mae:>10.1f}{mape:>9.2f}%  (*sadece gercek stacking uygulanan fold'lar)")

    summary_df = pd.DataFrame(summary)

    if save:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        full_out = pd.concat([results_by_group['T1'][0], results_by_group['T2'][0]], ignore_index=True)
        full_out.to_parquet(STACKED_RESULTS_PATH, engine='pyarrow')
        print(f"\n[Stacking] Kaydedildi: {STACKED_RESULTS_PATH}")

    return results_by_group, summary_df


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GDZ Adaptive Stacking (Faz 3)')
    parser.add_argument('--fallback-mode', choices=['pred_a', 'avg'], default='avg',
                        help='Faz A: erken-fold fallback (avg=50/50 varsayilan/adopted, pred_a=eski Chronos)')
    parser.add_argument('--no-holiday-route-gbdt', dest='holiday_route_gbdt', action='store_false',
                        help='Faz B kapat: bayram saatlerinde stacked->GBDT yonlendirmesini devre disi birak')
    parser.add_argument('--no-save', dest='save', action='store_false')
    parser.add_argument('--use-catboost', action='store_true', help='Faz D: CatBoost i 3. model olarak stacking e dahil et')
    parser.set_defaults(save=True, holiday_route_gbdt=True)
    args = parser.parse_args()
    run_stacking(save=args.save, fallback_mode=args.fallback_mode,
                 holiday_route_to_gbdt=args.holiday_route_gbdt, use_catboost=args.use_catboost)

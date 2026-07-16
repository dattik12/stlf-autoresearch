# -*- coding: utf-8 -*-
"""
Bias Correction (Faz 4).

Post-holiday recovery multiplier: bayram sonrasi 1-3 gun tuketim normalden
sapiyor (Faz 1 segment analizi: tatil gunlerinde T2 MAPE %7.79 vs normal
%2.98). Duzeltme carpani GDZ'nin KENDI STACKED_RESULTS gecmisinden,
walk-forward (leak-safe, expanding window) turetilir - ADM referans
projesindeki sabit sayilar (POST_HOLIDAY_MULTIPLIERS_T2) KOPYALANMAZ,
PLAN.md'nin kendi talimatina uyularak GDZ verisinden hesaplanir.
"""
import os
import sys
import numpy as np
import pandas as pd

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import OUTPUT_DIR

POST_HOLIDAY_LABELS = ("religious_post_1", "religious_post_2_3")
DURING_HOLIDAY_LABELS = ("religious_day_1", "religious_day_2", "religious_day_3")


def _event_labels_for_index(index: pd.DatetimeIndex) -> pd.Series:
    from calendar_features import build_event_window_map
    years = range(index.year.min() - 1, index.year.max() + 2)
    ew_map = build_event_window_map(years=list(years))
    labels = [ew_map.get(ts.date(), "normal") for ts in index]
    return pd.Series(labels, index=index)


def compute_event_multipliers(history_df: pd.DataFrame, target_col: str, lag_col: str, labels: tuple) -> dict:
    """Post-holiday carpanlarini TAM TARIHSEL veriden (history_df - test
    penceresinden ONCEKI yillar) hesaplar. Test penceresi ici walk-forward
    denendi ama basarisiz oldu: dini bayramlar yilda ~2 kez oldugundan 365
    gunluk test penceresinde 1-2 ornekten fazlasi gorulmuyor - carpan tek
    ornekle asiri uyumlanip felaket sonuc verdi (bkz. deney notlari). Bunun
    yerine 8 yillik TUM gecmis kullanilir (14-28 ornek/etiket - stabil).

    Carpan = actual / Lag168h (bir hafta onceki ayni saat - 'normal' beklenti
    proxy'si), boylece model tahminlerine ihtiyac duymadan, sirf ham veriden
    hesaplanabilir ve test penceresine sizinti olmaz (sadece ONCEKI veri)."""
    ew_labels = _event_labels_for_index(history_df.index)
    multipliers = {}
    for label in labels:
        mask = (ew_labels == label).to_numpy()
        if mask.sum() == 0:
            multipliers[label] = 1.0
            continue
        actual_sum = history_df.loc[mask, target_col].astype(float).sum()
        lag_sum = history_df.loc[mask, lag_col].astype(float).sum()
        multipliers[label] = float(actual_sum / lag_sum) if lag_sum != 0 else 1.0
    return multipliers


def apply_event_correction(
    df: pd.DataFrame,
    multipliers: dict,
    pred_col: str = "stacked_pred",
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Test penceresindeki etiketli saatlere, TAM GECMISTEN (leak-safe)
    onceden hesaplanmis sabit carpanlari uygular."""
    out = df.copy()
    out["event_label"] = _event_labels_for_index(pd.DatetimeIndex(out[timestamp_col])).to_numpy()
    out["corrected_pred"] = out[pred_col].astype(float)
    out["applied_multiplier"] = np.nan

    for label, mult in multipliers.items():
        mask = (out["event_label"] == label).to_numpy()
        if mask.sum() == 0:
            continue
        out.loc[mask, "corrected_pred"] = out.loc[mask, pred_col].astype(float) * mult
        out.loc[mask, "applied_multiplier"] = mult

    return out


def _mae_mape(actual, pred):
    actual = np.asarray(actual, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    mae = float(np.mean(np.abs(actual - pred)))
    mape = float(np.mean(np.abs((actual - pred) / (actual + 1e-6))) * 100)
    return mae, mape


def evaluate_correction(df: pd.DataFrame, labels: tuple, actual_col="actual", before_col="stacked_pred", after_col="corrected_pred"):
    """A/B: duzeltme oncesi/sonrasi MAE/MAPE (genel + sadece etiketli segment)."""
    overall_before = _mae_mape(df[actual_col], df[before_col])
    overall_after = _mae_mape(df[actual_col], df[after_col])

    event_mask = df["event_label"].isin(labels)
    applied_mask = event_mask & df["applied_multiplier"].notna()
    seg_before = _mae_mape(df.loc[applied_mask, actual_col], df.loc[applied_mask, before_col]) if applied_mask.any() else (np.nan, np.nan)
    seg_after = _mae_mape(df.loc[applied_mask, actual_col], df.loc[applied_mask, after_col]) if applied_mask.any() else (np.nan, np.nan)

    return {
        "overall_before": overall_before, "overall_after": overall_after,
        "segment_before": seg_before, "segment_after": seg_after,
        "n_hours_total": int(event_mask.sum()),
        "n_hours_corrected": int(applied_mask.sum()),
    }


def _run_ab(name: str, labels: tuple, t2: pd.DataFrame, history_df: pd.DataFrame):
    multipliers = compute_event_multipliers(
        history_df, target_col="GDZ_Dagitilan_Enerji_MWh",
        lag_col="GDZ_Dagitilan_Enerji_MWh_Lag168h", labels=labels,
    )
    print(f"\n=== {name} ===")
    print(f"Carpanlar (tarihsel veriden): {multipliers}")

    corrected = apply_event_correction(t2, multipliers)
    report = evaluate_correction(corrected, labels)

    print(f"Etiketli saat sayisi: {report['n_hours_total']} ({report['n_hours_corrected']} duzeltildi)")
    b_mae, b_mape = report['overall_before']
    a_mae, a_mape = report['overall_after']
    print(f"Genel (T2, 8760 saat)  : MAE {b_mae:.1f}->{a_mae:.1f} | MAPE {b_mape:.2f}%->{a_mape:.2f}%")
    b_mae, b_mape = report['segment_before']
    a_mae, a_mape = report['segment_after']
    print(f"Sadece duzeltilen saatler: MAE {b_mae:.1f}->{a_mae:.1f} | MAPE {b_mape:.2f}%->{a_mape:.2f}%")
    verdict = "IYILESTIRDI" if a_mae < b_mae else "KOTULESTIRDI"
    print(f"VERDICT: {verdict}")
    return report


if __name__ == '__main__':
    from config import PARQUET_CACHE

    stacked = pd.read_parquet(os.path.join(OUTPUT_DIR, 'STACKED_RESULTS.parquet'))
    t2 = stacked[stacked['horizon_group'] == 'T2'].reset_index(drop=True)
    test_start = pd.Timestamp(t2['timestamp'].min()) - pd.Timedelta(hours=48)

    full_df = pd.read_parquet(PARQUET_CACHE)
    history_df = full_df.loc[full_df.index < test_start]

    _run_ab("Post-Holiday Recovery Multiplier", POST_HOLIDAY_LABELS, t2, history_df)
    _run_ab("During-Holiday Correction", DURING_HOLIDAY_LABELS, t2, history_df)

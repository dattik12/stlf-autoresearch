"""
05_postprocess.py — Post-Process (GDZ)
==============================================
GDZ_LIVE_PORTING_PLAN.md Faz 5. Ensemble bias correction + (ileride) holiday
substitution ve PV bias. GDZ'nin kendi `src/bias_correction.py`'sindeki İKİ
bias katmanı (post-holiday recovery multiplier, during-holiday correction)
8-yıllık A/B testinde KÖTÜLEŞTİRDİ — o katmanlar hâlâ kapalı. YENİ global
ensemble bias correction (config_live_gdz.py:ENSEMBLE_BIAS_CORRECTION_T*)
2026-07-10 eklendi: ADM'den port edilmiş, GDZ ME=-42 MWh sistematik
under-prediction'u hedefler.

Giriş:  live/data/raw_predictions.parquet
Çıkış:  live/data/postprocessed_predictions.parquet

Faz 3 (2026-07-13): ensemble bias-correction bloğu ADM'deki ortak
src/postprocess_core.py'ye taşındı (sys.path ile ADM/src'e erişip import
ediyoruz — diagnostic_core.py/deliver_core.py ile aynı desen).
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
ADM = ROOT.parent.parent / "adm live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ADM / "src"))   # ortak postprocess_core

from config_live_gdz import (
    DATA_DIR,
    ENSEMBLE_BIAS_CORRECTION_T1_MWH,
    ENSEMBLE_BIAS_CORRECTION_T2_MWH,
    ENSEMBLE_BIAS_WEEKEND_SCALE_T1,
    ENSEMBLE_BIAS_WEEKEND_SCALE_T2,
    ENSEMBLE_BIAS_SUNDAY_SCALE_T1,
    ENSEMBLE_BIAS_SUNDAY_SCALE_T2,
)
from postprocess_core import apply_ensemble_bias_correction

RAW_PREDICTIONS_PATH = DATA_DIR / "raw_predictions.parquet"
POSTPROC_PATH = DATA_DIR / "postprocessed_predictions.parquet"


def _compute_gdz_day_type(datetime_series: pd.Series) -> np.ndarray:
    """GDZ raw_predictions.parquet'te day_type kolonu yok — Datetime'dan hesapla.
    hafta_ici / cumartesi / pazar."""
    dt = pd.DatetimeIndex(datetime_series)
    dow = dt.dayofweek  # Mon=0, Sun=6
    types = np.full(len(dt), "hafta_ici", dtype=object)
    types[dow == 5] = "cumartesi"
    types[dow == 6] = "pazar"
    return types


def run() -> dict:
    """
    Adım 05 — post-process (ensemble bias correction).

    Returns:
        {"status": "ok", "pre_mean": ..., "post_mean": ..., "delta_mean": ...}
    """
    print("\n[05] Post-process (ensemble bias correction)...")

    df = pd.read_parquet(RAW_PREDICTIONS_PATH)
    preds = df["Ensemble_Pred"].copy()
    pre_mean = float(preds.mean())

    # ── Ensemble bias düzeltme (sistematik under-estimation karşıtı) ──────────
    # Ortak çekirdek (src/postprocess_core.py) — ADM ile aynı mantık.
    day_type = _compute_gdz_day_type(df["Datetime"])
    preds, bias_arr, bias_total = apply_ensemble_bias_correction(
        preds,
        df["horizon_day"].to_numpy(),
        day_type,
        t1_mwh=ENSEMBLE_BIAS_CORRECTION_T1_MWH,
        t2_mwh=ENSEMBLE_BIAS_CORRECTION_T2_MWH,
        weekend_scale_t1=ENSEMBLE_BIAS_WEEKEND_SCALE_T1,
        weekend_scale_t2=ENSEMBLE_BIAS_WEEKEND_SCALE_T2,
        sunday_scale_t1=ENSEMBLE_BIAS_SUNDAY_SCALE_T1,
        sunday_scale_t2=ENSEMBLE_BIAS_SUNDAY_SCALE_T2,
    )

    df["Final_Pred"] = preds.values
    df["bias_delta"] = bias_arr
    df["day_type"] = day_type

    post_mean = float(preds.mean())

    POSTPROC_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(POSTPROC_PATH, index=False)

    print(f"     Ham ortalama: {pre_mean:.1f} MWh  →  Final: {post_mean:.1f} MWh  "
          f"(Δ {post_mean-pre_mean:+.1f}, bias {bias_total:+.1f})")

    return {
        "status": "ok",
        "pre_mean": round(pre_mean, 2),
        "post_mean": round(post_mean, 2),
        "delta_mean": round(post_mean - pre_mean, 2),
        "bias_total": round(bias_total, 2),
    }


if __name__ == "__main__":
    result = run()
    print(result)

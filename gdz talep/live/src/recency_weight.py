"""recency_weight.py — GDZ eğitim örneklerine yaşa göre üstel azalan ağırlık
=======================================================================
ADM'den port. GBDT'ler (XGB/LGBM/CAT) 2.5 yıllık veriyi EŞİT ağırlıkla
eğitiyordu; hızlı yük rampasında model geçmiş düşük seviyeye regularize olup
sistematik düşük-tahmin üretiyordu. Bu yardımcı, en yeni örneği 1.0,
RECENCY_HALFLIFE_DAYS gün öncesini 0.5 ağırlıklayan bir sample_weight üretir.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import config_live_gdz as C


def recency_sample_weight(index) -> np.ndarray | None:
    if not getattr(C, "ENABLE_RECENCY_WEIGHTING", False):
        return None
    if not isinstance(index, pd.DatetimeIndex) or len(index) == 0:
        return None
    halflife = float(getattr(C, "RECENCY_HALFLIFE_DAYS", 60) or 60)
    if halflife <= 0:
        return None
    age_days = (index.max() - index).to_numpy(dtype="timedelta64[s]").astype("float64") / 86400.0
    return np.power(0.5, age_days / halflife)
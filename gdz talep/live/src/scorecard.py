"""
scorecard.py — GDZ ince shim (Faz 2, 2026-07-10).
=======================================================
Gerçek mantık adm live/monitoring/scorecard.py'de yaşıyor (ADM+GDZ ortak).
Bu dosya SADECE config_live_gdz.TENANT'ı bağlayıp aynı fonksiyon imzalarını
korur ki mevcut çağıranlar (run_daily.py vb.) HİÇBİR DEĞİŞİKLİK gerektirmesin.

Önceden (2026-07-10'a kadar) bu dosya HİÇ YOKTU — GDZ'nin daily_scorecard'ı
hiç üretilmiyordu, kimse fark etmemişti. monitoring/ paketinin var olma
sebebi tam olarak bu sınıf hatayı bir daha imkânsız kılmak.
"""

from __future__ import annotations

import pandas as pd

import config_live_gdz as C
from monitoring import scorecard as _shared

HOUR_BLOCKS = _shared.HOUR_BLOCKS


def build_daily_scorecard(window_days: int | None = None) -> dict:
    return _shared.build_daily_scorecard(C.TENANT, window_days)


def latest_scorecard(edas_id: str | None = None, horizon: str | None = None) -> pd.DataFrame:
    return _shared.latest_scorecard(C.TENANT, edas_id, horizon)


def window_report(windows: tuple[int, ...] | None = None, edas_id: str | None = None,
                   horizon: str | None = None) -> dict:
    return _shared.window_report(C.TENANT, windows, edas_id, horizon)


def check_alerts(z_threshold: float | None = None) -> list[dict]:
    return _shared.check_alerts(C.TENANT, z_threshold)

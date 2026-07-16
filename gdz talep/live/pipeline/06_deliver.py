"""
06_deliver.py — Müşteri Çıktısı + Arşiv (GDZ)
====================================================
GDZ_LIVE_PORTING_PLAN.md Faz 5. 48h tahmin içinden T2 (YARIN — GDZ'nin araştırma
T1/T2 tanımıyla origin+2. gün, ADM'nin "T+2" müşteri-teslim kavramının
karşılığı) gününü müşteri formatında yazar, 48h'in tümünü arşivler.

Faz 3 (2026-07-13): ince kabuk — boilerplate (sanity check, excel yazımı,
arşivleme) ADM'deki ortak src/deliver_core.py'ye taşındı (diagnostic_core.py
ile aynı desen: sys.path ile ADM/src'e erişip import ediyoruz), sadece T2
seçim stratejisi (horizon_day kolonu filtresi + boşsa raise) burada kalıyor.

Giriş:  live/data/postprocessed_predictions.parquet
Çıkış:  <DELIVERY_ROOT>/YYYY.MM/D/<YYYY-MM-DD>_gdz_forecast.xlsx  (müşteri teslim
         dosyası, YARIN — proje dışı paylaşılan klasör, ADM ile ortak — bkz.
         adm live/src/output_paths.DELIVERY_ROOT)
         live/output/archive/<YYYY-MM-DD>_run_full48h.parquet  (arşiv, yerel)
"""

import sys
import logging
import pandas as pd
from pathlib import Path
from datetime import date

ROOT = Path(__file__).parent.parent
ADM = ROOT.parent.parent / "adm live"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ADM / "src"))   # ortak deliver_core + output_paths

from config_live_gdz import (
    DATA_DIR, ARCHIVE_DIR, OUTPUT_FILENAME_TEMPLATE, DELIVERY_ROOT,
    GDZ_MASTER_PARQUET, GDZ_RAW_TARGET_COL, RAW_DATE_COL,
)
from output_paths import dated_output_path
from deliver_core import run_delivery

log = logging.getLogger("gdz_live")

POSTPROC_PATH = DATA_DIR / "postprocessed_predictions.parquet"


def _select_t2(df: pd.DataFrame, target_date: str | None):
    """GDZ: T2 = horizon_day kolonundan T2_yarin/T+2 filtresi."""
    t2_df = df[df["horizon_day"].isin(["T2_yarin", "T+2"])].copy()
    if t2_df.empty:
        raise ValueError("T2/T+2 bloğu bulunamadı (postprocessed_predictions.parquet)")
    target_str = target_date or str(t2_df["Datetime"].dt.date.iloc[0])
    return t2_df, target_str


def run(target_date: str = None, issue_date: str | date | None = None) -> dict:
    """
    Adım 06 — teslim çıktısı yaz.

    Args:
        target_date: dosya adı için "YYYY-MM-DD" (opsiyonel). Filtre her zaman
                     04'ün ürettiği T2_yarin bloğudur (origin+2. gün).
        issue_date: bu run'ın MANTIKSAL issue günü (ADM'deki asof_regen.py
                     ile aynı gerekçe — normal canlı run'da date.today() ile
                     aynıdır, sadece geçmişteymişiz gibi çalışan bir regen
                     script'i farklı geçmek isteyebilir). Arşiv dosyasına
                     issue_date bu parametreden yazılır.

    Returns:
        {"status": "ok", "output_file": "...", "target_date": "...", "n_hours": 24}
    """
    return run_delivery(
        postproc_path=POSTPROC_PATH,
        select_t2=lambda df: _select_t2(df, target_date),
        master_path=GDZ_MASTER_PARQUET,
        date_col=RAW_DATE_COL,
        target_col=GDZ_RAW_TARGET_COL,
        hour_col=None,
        delivery_root=DELIVERY_ROOT,
        archive_dir=ARCHIVE_DIR,
        output_filename_template=OUTPUT_FILENAME_TEMPLATE,
        dated_output_path_fn=dated_output_path,
        log=log,
        label="GDZ ",
        issue_date=issue_date,
    )


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    result = run(target_date=target)
    print(result)

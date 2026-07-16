"""
01_ingest_actual.py — Müşteri Gerçekleşme Verisi İngest (GDZ)
==================================================================
GDZ_LIVE_PORTING_PLAN.md Faz 1. adm live/pipeline/01_ingest_actual.py'nin
format-toleranslı CSV okuma mantığı port edilmiştir, ama ADM'nin Tarih+Saat
şeması yerine GDZ'nin TEKİL datetime şeması korunur (gdz talep/ingest_daily.py
ile birebir uyumlu master şeması).

Kaynak: LIVE_DATA_DIR / YYYY.MM / DD / DemandaBereket_Gediz_Daily.csv
        (ADM ile PAYLAŞIMLI klasör — data_scanner.py region="gediz" ile tarar,
        bu mapping ADM'de zaten tanımlıydı, aynen reuse edildi.)

Format:
    Asset Id;Starts dd.mm.YYYY HH:MM;Time zone;Energy MWh
    DemandaBereket_Gediz;29.06.2026 00:00;Europe/Istanbul;2358,65264
    ';' ayraç, ondalık ',', 24 satır = 1 gün.

Çıkış: gdz talep/Input/GDZ_MASTER.parquet upsert (Tarih anahtarıyla).
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))                   # live/  (config_live_gdz, bare)
sys.path.insert(0, str(ROOT / "src"))            # live/src/  (forecast_logger, bare)
sys.path.insert(0, str(ROOT.parent / "src"))     # gdz talep/src/  (data_scanner, bare — RAW
                                                  # entry, "src." paket ismi DEĞİL: live/src
                                                  # de "src" adında bir klasör olduğu için
                                                  # ROOT'un kendisi "src" paketi sağlayıcısı
                                                  # gibi görünüyor ve gdz talep/src'i gölgeliyor)

from config_live_gdz import (
    LIVE_DATA_DIR, INGEST_REGION,
    GDZ_MASTER_PARQUET, GDZ_RAW_TARGET_COL, RAW_DATE_COL,
)
from data_scanner import find_csv_for_date, find_latest_csv
from forecast_logger import update_actuals_log


def load_source_csv(path: Path) -> pd.DataFrame:
    """CSV'yi format toleransı ile oku, tekil Tarih (datetime) + hedef kolona çevir.

    Desteklenen format:
      - ';' ayraç (birincil), olmazsa ','
      - ondalık ',' (birincil) veya '.' (otomatik tanı)
      - BOM'lu veya BOM'suz UTF-8
      - Whitespace-tolerant header matching
    """
    if not path.exists():
        raise FileNotFoundError(f"Kaynak dosya bulunamadı: {path}")

    raw = path.read_bytes()
    has_bom = raw[:3] == b"\xef\xbb\xbf"

    sample = raw.decode("utf-8-sig" if has_bom else "utf-8")[:2000]
    sep = ";" if ";" in sample else ","

    df = pd.read_csv(
        path, sep=sep, decimal=",",
        encoding="utf-8-sig" if has_bom else "utf-8",
        dtype=str,
    )

    df.columns = df.columns.str.strip().str.replace("﻿", "", regex=False)
    header_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if "starts" in cl and ":" in cl:
            header_map[col] = "Starts dd.mm.YYYY HH:MM"
        elif "energy" in cl or "mwh" in cl:
            header_map[col] = "Energy MWh"
    df = df.rename(columns=header_map)

    required = ["Starts dd.mm.YYYY HH:MM", "Energy MWh"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Eksik kolonlar {path.name}: {missing}\n"
            f"Mevcut: {list(df.columns)}\n"
            f"Beklenen: Asset Id;Starts dd.mm.YYYY HH:MM;Time zone;Energy MWh"
        )

    energy_str = df["Energy MWh"].astype(str).str.strip()
    has_comma = bool(energy_str.str.contains(",").any())
    has_dot = bool(energy_str.str.contains(r"^\d+\.?\d*$").any())
    decimal_sep = "," if (has_comma and not has_dot) else ("." if (has_dot and not has_comma) else ",")
    if decimal_sep == ",":
        energy_vals = energy_str.str.replace(",", ".", regex=False).astype(float)
    else:
        energy_vals = energy_str.astype(float)

    date_str = df["Starts dd.mm.YYYY HH:MM"].astype(str).str.replace(",", ".", regex=False)
    dt = pd.to_datetime(date_str, format="%d.%m.%Y %H:%M")

    out = pd.DataFrame({
        RAW_DATE_COL: dt,
        GDZ_RAW_TARGET_COL: energy_vals,
    })
    return out


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Temel doğrulama: 24 saat var mı, negatif var mı, duplikasyon var mı."""
    dupes = df.duplicated(subset=[RAW_DATE_COL])
    if dupes.any():
        print(f"[Uyarı] {int(dupes.sum())} duplikasyon var, ilki alınıyor.")
        df = df[~dupes].copy()

    n = len(df)
    if n < 24:
        raise ValueError(f"Beklenen 24 saat, gelen: {n}. Veri eksik.")
    if n > 24:
        print(f"[Uyarı] 24'ten fazla satır ({n}), birden fazla gün olabilir.")

    neg = (df[GDZ_RAW_TARGET_COL] < 0).sum()
    if neg > 0:
        raise ValueError(f"{neg} adet negatif tüketim var. Veriyi kontrol et.")

    return df


def check_gap(new_date, master: pd.DataFrame):
    """master'daki son tarih ile yeni gelen tarih arasında boşluk var mı uyar."""
    if master.empty:
        return
    last_date = master[RAW_DATE_COL].max().date()
    expected_next = last_date + pd.Timedelta(days=1)
    if new_date > expected_next:
        gap_days = (new_date - last_date).days - 1
        print(
            f"[UYARI] Veri boşluğu tespit edildi! Son master tarihi: {last_date}, "
            f"gelen: {new_date} ({gap_days} gün eksik olabilir)."
        )
    elif new_date <= last_date:
        print(f"[Bilgi] {new_date} zaten master'da var, üzerine yazılacak (idempotent).")


def append_to_master(new_df: pd.DataFrame) -> pd.DataFrame:
    """Yeni satırları GDZ_MASTER.parquet'e upsert et (Tarih anahtarıyla)."""
    if GDZ_MASTER_PARQUET.exists():
        master = pd.read_parquet(GDZ_MASTER_PARQUET)
        master[RAW_DATE_COL] = pd.to_datetime(master[RAW_DATE_COL])
    else:
        print(f"[Ingest] GDZ_MASTER.parquet yok, yeni oluşturulacak: {GDZ_MASTER_PARQUET}")
        master = pd.DataFrame(columns=new_df.columns)

    check_gap(new_df[RAW_DATE_COL].iloc[0].date(), master)

    combined = pd.concat([master, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=[RAW_DATE_COL], keep="last")
    combined = combined.sort_values(RAW_DATE_COL).reset_index(drop=True)

    GDZ_MASTER_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(GDZ_MASTER_PARQUET, index=False)
    return combined


def run(target_date: Optional[date] = None) -> dict:
    """
    Adım 01 — GDZ ingest.

    Args:
        target_date: Verinin ait olduğu tarih. None = en son mevcut veri.

    Returns:
        {"status": "ok", "date": "...", "rows_added": 24, "master_total": N}
    """
    print(f"\n[01] GDZ gerçekleşme verisi ingest ediliyor...")

    if target_date is None:
        csv_path = find_latest_csv(LIVE_DATA_DIR, INGEST_REGION)
        if csv_path is None:
            raise FileNotFoundError(f"{LIVE_DATA_DIR} içinde {INGEST_REGION} CSV bulunamadı.")
    else:
        csv_path = find_csv_for_date(LIVE_DATA_DIR, target_date, INGEST_REGION)
        if csv_path is None:
            raise FileNotFoundError(f"{target_date} için {INGEST_REGION} CSV bulunamadı.")

    print(f"     Kaynak: {csv_path}")

    raw = load_source_csv(csv_path)
    validated = validate(raw)

    added_date = validated[RAW_DATE_COL].iloc[0].date()
    master = append_to_master(validated)

    print(f"     Tarih: {added_date}  |  Satır: {len(validated)}  |  Master toplam: {len(master)}")

    # Faz 6.2: actuals_log D+1 yük dalgası (y_actual + data_quality_flag)
    try:
        al_result = update_actuals_log(validated)
        print(f"     [ActualsLog] {al_result}")
    except Exception as e:
        print(f"     [ActualsLog] Uyarı: {e}")

    return {
        "status": "ok",
        "date": str(added_date),
        "rows_added": len(validated),
        "master_total": len(master),
    }


if __name__ == "__main__":
    target = None
    if len(sys.argv) > 1:
        target = date.fromisoformat(sys.argv[1])
    result = run(target_date=target)
    print(result)

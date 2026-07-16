"""
ingest_daily.py — GDZ Günlük Gerçekleşme Verisi İngest
=========================================================
C:\\Users\\datti\\talep\\DemandaBereket_Gediz_Daily.csv dosyasını okur
(her gün müşteri/senkron işi aynı dosyanın üzerine yazar), doğrular,
Input/GDZ_MASTER.parquet'e upsert eder.

adm live/pipeline/01_ingest_actual.py ile aynı mantık (ADM referans alınarak
uyarlanmıştır), ancak GDZ'nin kendi şemasına uygun: tekil 'Tarih' datetime
kolonu (Saat ayrı değil) — build_dataset.py'nin RAW_INPUT_PATH okuma şekliyle
birebir uyumlu.

Format (kaynak CSV):
    Asset Id;Starts dd.mm.YYYY HH:MM;Time zone;Energy MWh
    DemandaBereket_Gediz;29.06.2026 00:00;Europe/Istanbul;2358,65264
    ';' ayraç, ondalık ',', 24 satır = 1 gün.

Kullanım:
    python ingest_daily.py
"""

import sys
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).parent

# Growing master, raw xlsx ile AYNI şema (build_dataset.py'nin rename ETMEDEN önceki hali)
GDZ_MASTER_PATH = BASE_DIR / "Input" / "GDZ_MASTER.parquet"
GDZ_RAW_TARGET_COL = "GDZ- Dağıtılan Enerji (MWh)"  # raw xlsx / master parquet kolon adı
GDZ_DAILY_CSV = Path(r"C:\Users\datti\talep\DemandaBereket_Gediz_Daily.csv")


def load_daily_csv(path: Path) -> pd.DataFrame:
    """';' ayraçlı, ondalık ',' CSV'yi oku, Tarih (tekil datetime) + hedef kolona çevir."""
    if not path.exists():
        raise FileNotFoundError(f"Kaynak dosya bulunamadı: {path}")

    df = pd.read_csv(path, sep=";", decimal=",")

    required = ["Starts dd.mm.YYYY HH:MM", "Energy MWh"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik kolonlar {path.name}: {missing}\nMevcut: {list(df.columns)}")

    date_str = df["Starts dd.mm.YYYY HH:MM"].astype(str).str.replace(",", ".", regex=False)
    dt = pd.to_datetime(date_str, format="%d.%m.%Y %H:%M")
    out = pd.DataFrame({
        "Tarih": dt,
        GDZ_RAW_TARGET_COL: df["Energy MWh"].astype(float),
    })
    return out


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Temel doğrulama: 24 saat var mı, negatif var mı, duplikasyon var mı."""
    dupes = df.duplicated(subset=["Tarih"])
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
    last_date = master["Tarih"].max().date()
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
    if GDZ_MASTER_PATH.exists():
        master = pd.read_parquet(GDZ_MASTER_PATH)
        master["Tarih"] = pd.to_datetime(master["Tarih"])
    else:
        print(f"[Ingest] GDZ_MASTER.parquet yok, yeni oluşturulacak: {GDZ_MASTER_PATH}")
        master = pd.DataFrame(columns=new_df.columns)

    check_gap(new_df["Tarih"].iloc[0].date(), master)

    combined = pd.concat([master, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Tarih"], keep="last")
    combined = combined.sort_values("Tarih").reset_index(drop=True)

    GDZ_MASTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(GDZ_MASTER_PATH, index=False)
    return combined


def run(csv_path: Path | str | None = None) -> dict:
    """
    GDZ günlük ingest.

    Args:
        csv_path: Kaynak CSV yolu. None ise GDZ_DAILY_CSV (sabit yol) kullanılır.

    Returns:
        {"status": "ok", "date": "2026-06-29", "rows_added": 24, "master_total": N}
    """
    path = Path(csv_path) if csv_path else GDZ_DAILY_CSV
    print("\n[GDZ Ingest] Gerçekleşme verisi ingest ediliyor...")
    print(f"     Kaynak: {path}")

    raw = load_daily_csv(path)
    validated = validate(raw)

    added_date = validated["Tarih"].iloc[0].date()
    master = append_to_master(validated)

    print(f"     Tarih  : {added_date}")
    print(f"     Satır  : {len(validated)} eklendi  |  Master toplam: {len(master)}")

    return {
        "status": "ok",
        "date": str(added_date),
        "rows_added": len(validated),
        "master_total": len(master),
    }


if __name__ == "__main__":
    result = run()
    print(result)

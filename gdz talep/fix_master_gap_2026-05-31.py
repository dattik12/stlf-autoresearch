"""fix_master_gap_2026-05-31.py — GDZ_MASTER.parquet tek-saat boşluğu onarımı
================================================================================
Bir kerelik veri onarım script'i (pipeline'ın parçası DEĞİL — fix_weather_history.py'nin
GDZ-master karşılığı gibi bağımsız bir araç).

BULGU: 2026-05-31 sadece 23 saat içeriyor (24 değil). Format-geçişi noktasında
(2023-03-10 → 2026-05-31 arası eski format, saat-sonu kesirli-saniye damgalı;
2026-06-01'den itibaren temiz tam-saat damgalı) son saat kaybolmuş:
  ...05-31 21:59:59.994 (1762.727) -> 05-31 22:59:59.994 (1632.239) -> [BOŞLUK] -> 06-01 00:00:00.000 (1482.0)
Komşu iki değer arasında doğrusal interpolasyonla tek satır ekleniyor.

Kullanım:
    python fix_master_gap_2026-05-31.py            # uygula (yedek alır)
    python fix_master_gap_2026-05-31.py --dry-run   # sadece göster, yazma
"""
import sys
import shutil
import pandas as pd
from pathlib import Path

MASTER_PATH = Path(__file__).parent / "Input" / "GDZ_MASTER.parquet"
TARGET_COL = "GDZ- Dağıtılan Enerji (MWh)"
GAP_TS = pd.Timestamp("2026-05-31 23:00:00")
NEXT_TS = pd.Timestamp("2026-06-01 00:00:00")


def run(dry_run: bool = False) -> dict:
    g = pd.read_parquet(MASTER_PATH)
    g["Tarih"] = pd.to_datetime(g["Tarih"])
    g = g.sort_values("Tarih").reset_index(drop=True)

    if (g["Tarih"] == GAP_TS).any():
        print(f"[fix_master_gap] {GAP_TS} zaten mevcut — yapılacak bir şey yok.")
        return {"status": "already_fixed"}

    idx_next = g.index[g["Tarih"] == NEXT_TS]
    if len(idx_next) == 0:
        raise RuntimeError(f"Beklenen referans satırı bulunamadı: {NEXT_TS}")
    idx_next = idx_next[0]
    if idx_next == 0:
        raise RuntimeError("Referans satırından önce satır yok, interpolasyon yapılamaz.")

    prev_row = g.iloc[idx_next - 1]
    next_row = g.iloc[idx_next]
    prev_val = float(prev_row[TARGET_COL])
    next_val = float(next_row[TARGET_COL])
    interp_val = (prev_val + next_val) / 2.0

    print(f"[fix_master_gap] Komşu satırlar: {prev_row['Tarih']} = {prev_val}  |  {next_row['Tarih']} = {next_val}")
    print(f"[fix_master_gap] Eklenecek: {GAP_TS} = {interp_val:.3f} (doğrusal interpolasyon)")

    if dry_run:
        print("[fix_master_gap] --dry-run: dosyaya yazılmadı.")
        return {"status": "dry_run", "gap_ts": str(GAP_TS), "interp_val": round(interp_val, 3)}

    backup_path = MASTER_PATH.with_suffix(".parquet.bak_gap_fix")
    shutil.copy2(MASTER_PATH, backup_path)
    print(f"[fix_master_gap] Yedek alındı: {backup_path}")

    new_row = pd.DataFrame({"Tarih": [GAP_TS], TARGET_COL: [interp_val]})
    combined = pd.concat([g, new_row], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Tarih"], keep="last")
    combined = combined.sort_values("Tarih").reset_index(drop=True)
    combined.to_parquet(MASTER_PATH, index=False)

    # Doğrulama
    d = combined["Tarih"].dt.date
    per_day = combined.groupby(d).size()
    bad_days = per_day[per_day != 24]
    print(f"[fix_master_gap] Toplam satır: {len(combined)}")
    print(f"[fix_master_gap] 24'ten farklı satır sayısına sahip günler (2023-03-10 hariç beklenmez):")
    print(bad_days)

    return {
        "status": "ok",
        "gap_ts": str(GAP_TS),
        "interp_val": round(interp_val, 3),
        "total_rows": len(combined),
        "remaining_bad_days": {str(k): int(v) for k, v in bad_days.items()},
    }


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    result = run(dry_run=dry)
    print(result)

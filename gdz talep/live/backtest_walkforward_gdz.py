"""backtest_walkforward_gdz.py — GDZ walk-forward backtest + forecast_log backfill
================================================================================
F0.3 (2026-07-14): `asof_regen_gdz.py`'nin sandbox izolasyonunu kullanır — ESKİ
tasarım (gerçek GDZ_MASTER.parquet'i in-place kesip backup/restore ile geri
yükleme) TAMAMEN KALDIRILDI. Gerekçe: o desen, ADM'nin 2026-07-06 master.parquet
korupsiyon olayıyla aynı risk sınıfını taşıyordu (restore adımı en az iki gerçek
olayda güvenilmez çıktı — bkz. ADM asof_regen.py docstring'i, MODEL_AUDIT_VE_
OPTIMIZASYON_PLANI_2026-07-13.md K3). Artık GERÇEK dosyalar hiç açılıp üzerine
yazılmaz — `asof_regen_gdz.regen_one()` izole bir sandbox alt ağacında çalışır.

Kullanim:
    python backtest_walkforward_gdz.py                          # 2026-07-06..2026-07-09
    python backtest_walkforward_gdz.py --start 2026-06-01 --end 2026-07-07
    python backtest_walkforward_gdz.py --force                  # mevcut günleri yeniden uret
"""
from __future__ import annotations
import sys, json, traceback
from pathlib import Path
from datetime import datetime
import pandas as pd

LIVE_DIR = Path(__file__).parent
sys.path.insert(0, str(LIVE_DIR)); sys.path.insert(0, str(LIVE_DIR / "src"))
import config_live_gdz as C
from run_context import compute_config_hash
from forecast_logger import write_forecast_log, rebuild_duckdb_views
import asof_regen_gdz as AR


def walkforward_backtest(start_date: str = "2026-07-06", end_date: str = "2026-07-09",
                          force: bool = False) -> list[dict]:
    dates = pd.date_range(start_date, end_date)
    targets = [d.strftime("%Y-%m-%d") for d in dates]

    print(f"{'='*60}")
    print("GDZ WALK-FORWARD BACKTEST")
    print(f"Aralik: {start_date} -> {end_date}  ({len(targets)} gun)")
    print(f"{'='*60}")

    if not C.WEATHER_HISTORY_PARQUET.exists():
        print(f"HAVA DURUMU VERISI YOK: {C.WEATHER_HISTORY_PARQUET}")
        return []

    existing_runs: set[str] = set()
    fc_dir = C.FORECAST_LOG_DIR / f"edas_id={C.EDAS_ID}"
    if fc_dir.exists():
        for td_dir in fc_dir.iterdir():
            if td_dir.is_dir() and td_dir.name.startswith("target_date="):
                existing_runs.add(td_dir.name.split("=", 1)[1])

    todo = [t for t in targets if t not in existing_runs or force]
    skip = [t for t in targets if t not in todo]
    if skip:
        print(f"Zaten mevcut: {len(skip)} gun  ({skip[0]}..{skip[-1]})")
    if not todo:
        print("Tum gunler mevcut. --force ile yeniden uretebilirsiniz.")
        return []
    print(f"Uretilecek: {len(todo)} gun  ({todo[0]}..{todo[-1]})")

    ctx_bak = None
    if C.RUN_CONTEXT_PATH.exists():
        ctx_bak = json.loads(C.RUN_CONTEXT_PATH.read_text(encoding="utf-8"))

    config_hash = compute_config_hash()
    results: list[dict] = []

    try:
        for i, t in enumerate(todo):
            print(f"\n[{i+1}/{len(todo)}] {t}")
            run_id = f"{t}_backfill_{config_hash}"
            ctx = {
                "edas_id": C.EDAS_ID,
                "run_id": run_id,
                "config_hash": config_hash,
                "issue_date": t,
                "target_date": t,
                "started_at": datetime.now().isoformat(timespec="seconds"),
            }
            C.RUN_CONTEXT_PATH.parent.mkdir(parents=True, exist_ok=True)
            C.RUN_CONTEXT_PATH.write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")

            try:
                result = AR.regen_one(t)
                fc_result = write_forecast_log(
                    ctx,
                    postproc_path=Path(result["models_path"]) if result.get("models_path") else None,
                    source="backfill",
                )
                n_rows = fc_result.get("rows", 0)
                print(f"       forecast_log: {fc_result.get('status')} ({n_rows} satir)")
                results.append({"target": t, "status": "ok", "forecast_log_rows": n_rows})
            except Exception as e:
                print(f"       HATA: {e}")
                traceback.print_exc()
                results.append({"target": t, "status": "error", "error": str(e)[:200]})
    finally:
        if ctx_bak is not None:
            C.RUN_CONTEXT_PATH.write_text(json.dumps(ctx_bak, ensure_ascii=False, indent=2), encoding="utf-8")
        elif C.RUN_CONTEXT_PATH.exists():
            C.RUN_CONTEXT_PATH.unlink()
        print("\n[geri yukle] run_context.json restore edildi")

    ok_cnt = sum(1 for r in results if r["status"] == "ok")
    err_cnt = sum(1 for r in results if r["status"] != "ok")
    print(f"\n{'='*60}")
    print("BACKTEST SONUCU")
    print(f"{'='*60}")
    print(f"Basarili: {ok_cnt}  |  Hata: {err_cnt}")

    print("\nDuckDB view'lari yeniden kuruluyor...")
    try:
        r = rebuild_duckdb_views()
        print(f"DuckDB: {r}")
    except Exception as e:
        print(f"DuckDB view hatasi: {e}")

    print("\nDone.")
    return results


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(description="GDZ Walk-forward backtest")
    p.add_argument("--start", default="2026-07-06")
    p.add_argument("--end", default="2026-07-09")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    walkforward_backtest(args.start, args.end, args.force)

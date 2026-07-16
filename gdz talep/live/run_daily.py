"""
run_daily.py — GDZ Günlük Tahmin Orkestratörü
==================================================
adm live/run_daily.py'den mimari olarak port edilmiştir (GDZ_LIVE_PORTING_PLAN.md).
Her sabah çalıştırılır. 6 adımı sırayla çağırır. Her adım idempotent.

Kullanım:
    python run_daily.py                      # normal — dün ingest, yarın tahmin
    python run_daily.py --target 2026-07-01  # teslim gününü manuel belirt
    python run_daily.py --skip-ingest        # ingest atla (test / tekrar çalıştırma)
    python run_daily.py --skip-weather       # hava çekme atla (cache var)
    python run_daily.py --dry-run            # 04+05+06 atla, sadece 01-03 kontrol

Log: logs/<YYYY-MM-DD>_run.log

NOT (Faz 6.1): run_context (run_id/model arşivi/paylaşılan loglama) `adm live`'dan
port edildi — `live/src/run_context.py`. forecast_logger/scorecard/OOF henüz YOK
(GDZ_LIVE_PORTING_PLAN.md Faz 6'nın sıradaki adımları).
"""

import sys
import logging
import argparse
import traceback
import importlib.util
import subprocess
from pathlib import Path
from datetime import date, datetime

# Windows subprocess'lari sistem kodlamasi (ornegin cp1254) ile acilabilir.
# Pipeline mesajlarindaki ok/uyari karakterleri bu durumda print sirasinda
# UnicodeEncodeError uretiyor ve UI loglari mojibake gorunuyor.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent
# Script dizini Python tarafindan zaten sys.path[0]'a eklenir (bazen "" olarak).
# Bu kayit en onde kalirsa ``src`` live/src paketine yanlis cozulur.
for _entry in ("", str(ROOT)):
    while _entry in sys.path:
        sys.path.remove(_entry)
sys.path[:0] = [
    str(ROOT / "src"),          # bare run_context / forecast_logger
    str(ROOT.parent / "src"),   # bare research modules
    str(ROOT.parent),           # package: src.weather_fetch / src.gbdt_*
    str(ROOT),
]

import config_live_gdz as config_live  # noqa: E402
from run_context import start_run, archive_models, prune_archive, write_summary  # noqa: E402
from forecast_logger import write_forecast_log, rebuild_duckdb_views, backup_logs_zip, reconcile  # noqa: E402
from scorecard import build_daily_scorecard, check_alerts  # noqa: E402


def _assert_gdz_helper_binding() -> None:
    """Aynı adlı ADM helper'larının sessizce yüklenmesini başlangıçta engelle."""
    bindings = {
        "run_context": start_run,
        "forecast_logger": write_forecast_log,
        "scorecard": build_daily_scorecard,
    }
    wrong = []
    for name, fn in bindings.items():
        bound_config = fn.__globals__.get("C")
        if getattr(bound_config, "EDAS_ID", None) != "GDZ":
            wrong.append(f"{name}={getattr(bound_config, '__file__', 'bilinmiyor')}")
    if wrong:
        raise ImportError("GDZ helper import çakışması: " + ", ".join(wrong))


_assert_gdz_helper_binding()

# Handler'ları start_run() kurar (ADM ile aynı paylaşılan primitif).
log = logging.getLogger("gdz_live")


def run_step(name: str, fn, *args, **kwargs) -> dict:
    log.info(f"══ {name} BAŞLIYOR ══")
    t0 = datetime.now()
    try:
        result = fn(*args, **kwargs)
        elapsed = (datetime.now() - t0).total_seconds()
        log.info(f"══ {name} TAMAM ({elapsed:.0f}s) | {result}")
        return result
    except Exception:
        elapsed = (datetime.now() - t0).total_seconds()
        log.error(f"══ {name} HATA ({elapsed:.0f}s)\n{traceback.format_exc()}")
        raise


def _step_import(module_filename: str):
    """pipeline/<module_filename>.py'yi isim çakışması olmadan import et."""
    path = ROOT / "pipeline" / f"{module_filename}.py"
    spec = importlib.util.spec_from_file_location(module_filename, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser(description="GDZ Günlük Tahmin Pipeline")
    parser.add_argument("--target", default=None,
                        help="Teslim günü YYYY-MM-DD (varsayılan: yarın = T+2)")
    parser.add_argument("--skip-ingest", action="store_true", help="Adım 01 atla")
    parser.add_argument("--skip-weather", action="store_true", help="Adım 02 atla")
    parser.add_argument("--dry-run", action="store_true",
                        help="Sadece 01-03 çalıştır (tahmin üretme)")
    args = parser.parse_args()

    # Run kimliği + paylaşılan dosya loglaması.
    ctx = start_run(target_date=args.target)
    log.info(f"\n{'=' * 60}\nGDZ GÜNLÜK PIPELINE — {date.today()}\n{'=' * 60}")

    steps = {}
    status = "error"

    try:
        if not args.skip_ingest:
            steps["01_ingest"] = run_step("01_INGEST", _step_import("01_ingest_actual").run)
        else:
            log.info("01_INGEST atlandı (--skip-ingest)")
            steps["01_ingest"] = {"status": "skipped"}

        if not args.skip_weather:
            steps["02_weather"] = run_step("02_WEATHER", _step_import("02_fetch_weather").run)
        else:
            log.info("02_WEATHER atlandı (--skip-weather)")
            steps["02_weather"] = {"status": "skipped"}

        steps["03_features"] = run_step("03_FEATURES", _step_import("03_build_features").run)

        if args.dry_run:
            log.info("DRY-RUN: 04-06 atlandı.")
            status = "dry_run_ok"
            write_summary(ctx, steps, status)
            return

        steps["04_predict"] = run_step("04_PREDICT", _step_import("04_predict_48h").run)

        # 04 başarılı → o run'ın (T2) modellerini arşivle.
        try:
            archive_models(ctx)
            prune_archive()
        except Exception as e:
            log.warning(f"Model arşivleme hatası (tahmin etkilenmez): {e}")

        steps["05_postprocess"] = run_step("05_POSTPROCESS", _step_import("05_postprocess").run)
        steps["06_deliver"] = run_step("06_DELIVER", _step_import("06_deliver").run,
                                        target_date=args.target)

        # Ortak rapor ADM tarafinda tutuluyor. Ayri process kullanmak GDZ/ADM'nin
        # ayni adli config ve helper modullerinin sys.modules'ta carpisma riskini
        # ortadan kaldirir; yalnizca GDZ sheet'i guncellenir.
        try:
            report_script = ROOT.parent.parent / "adm live" / "pipeline" / "07_report_excel.py"
            target = steps["06_deliver"].get("target_date")
            report_proc = subprocess.run(
                [sys.executable, str(report_script), "--target", str(target), "--edas", "GDZ"],
                cwd=str(report_script.parent.parent), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=180,
            )
            if report_proc.returncode != 0:
                raise RuntimeError((report_proc.stdout + report_proc.stderr)[-2000:])
            steps["07_report"] = {"status": "ok", "target_date": target,
                                  "stdout": report_proc.stdout[-1000:]}
            log.info(f"══ 07_REPORT TAMAM | target={target} edas=GDZ")
        except Exception as e:
            log.warning(f"STLF raporu guncellenemedi (teslimi etkilemez): {e}")

        # Faz 6.2: forecast_log yaz + türetilmiş DuckDB view'ları + günlük yedek.
        try:
            steps["forecast_log"] = write_forecast_log(ctx, steps.get("04_predict"))
            rebuild_duckdb_views()
            backup_logs_zip()
        except Exception as e:
            log.warning(f"Forecast log yazımı hatası (teslimi etkilemez): {e}")

        # Faz 3 (monitoring refactor, 2026-07-11): heal (Faz 1, arşivden
        # idempotent boşluk onarımı) + tamlık kontrolü tek çağrıda — ADM'deki
        # aynı mekanizma, GDZ'ye taşındı (bkz. STLF_MONITORING_REFACTOR_PLAN.md).
        # Gerçek kayıp (arşiv de yok) varsa logs/gaps/<date>.json'a yazılır.
        try:
            steps["reconcile"] = reconcile()
            n_gaps = len(steps["reconcile"].get("gaps", []))
            if n_gaps:
                log.warning(f"[Reconcile] {n_gaps} hücre gerçek kayıp -> logs/gaps/")
        except Exception as e:
            log.warning(f"Reconcile (heal+tamlık) hatası (teslimi etkilemez): {e}")

        # Faz 6.4: daily_scorecard + alarm kontrolü (ADM run_daily.py ile aynı — bu
        # adım eklenene kadar GDZ'de daily_scorecard tablosu HİÇ oluşmuyordu,
        # İzleme & Analiz'deki MAPE Trend sekmesi GDZ için hep boş kalıyordu).
        try:
            steps["scorecard"] = build_daily_scorecard()
            alerts = check_alerts()
            steps["alerts"] = {"count": len(alerts)}
        except Exception as e:
            log.warning(f"Scorecard/alarm hatası (teslimi etkilemez): {e}")

        # 08_diagnostic (2026-07-10, bug fix): bu adım eklenene kadar GDZ'nin
        # diagnostic_gdz_<tarih>.html'i günlük pipeline'da HİÇ üretilmiyordu —
        # yalnızca kökteki bağımsız `diagnostic.py --edas GDZ` elle çalıştırılırsa
        # oluşuyordu. Sonuç: adm live/pipeline/09_email_report.py'nin müşteriye
        # gönderdiği email GDZ diagnostic'i olmadan gidebiliyordu, UI hiç uyarmıyordu
        # (bkz. check_readiness — 06_deliver'a bakıyor, 08'e bakmıyordu, ayrıca
        # düzeltildi). Artık ADM'nin 07_report_excel.py'sindeki 08 tetiklemesiyle
        # simetrik: GDZ da kendi diagnostic'ini kendi pipeline'ının sonunda üretir.
        try:
            steps["08_diagnostic"] = run_step("08_DIAGNOSTIC", _step_import("08_diagnostic_html").run)
        except Exception as e:
            log.warning(f"GDZ Diagnostic HTML hatası (teslimi etkilemez): {e}")

        status = "ok"
        log.info(f"\n✓ Pipeline tamamlandı. Teslim: {steps['06_deliver'].get('output_file', '?')}")

    except Exception:
        status = "error"
        log.exception("Pipeline HATA ile durdu.")
    finally:
        write_summary(ctx, steps, status)

    if status == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

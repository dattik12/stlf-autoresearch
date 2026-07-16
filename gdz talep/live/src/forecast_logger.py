"""
forecast_logger.py — GDZ ince shim (Faz 2, 2026-07-10)
=============================================================
Paylaşımlı mantık (rebuild_duckdb_views, heal_forecast_log_gaps, schema,
compute_calendar_fields, upsert yardımcıları, backup) artık
adm live/monitoring/forecast_logger.py'de yaşıyor (ADM+GDZ ortak — bkz. o
paketin docstring'i). Burada SADECE GDZ'ye ÖZGÜ kalan iki şey var:

  1. write_forecast_log() — GDZ'nin T1/T2 AYRI kolon şeması (XGB_T1_Pred/
     XGB_T2_Pred vb, coalesce gerektirir) + predict_result dict'ten
     chronos_ok/cat_present (ADM'deki raw_predictions_meta.json sidecar'ı
     GDZ'de yok).
  2. update_actuals_log() / update_actuals_log_weather() — GDZ'nin tekil
     Tarih datetime kolonu (RAW_HOUR_COL yok) + GHI_W_m2 istasyon ortalaması.

Diğer her şey monitoring/'den re-export edilir — eski çağıranlar
(run_daily.py) HİÇBİR DEĞİŞİKLİK gerektirmez, imzalar birebir aynı.

GDZ ↔ ADM şema farkları (bu port'ta ele alınanlar):
  - GDZ'de RAW_HOUR_COL YOK — `Tarih` tekil datetime.
  - GDZ'nin 04'ü tahminleri T1(bugün)/T2(yarın) ayrı kolonlarda üretir.
  - GDZ'nin ensemble'ı basit ortalama + bayram-routing (Ridge stacker YOK).
  - GDZ'de raw_predictions_meta.json sidecar'ı YOK.

Çağrı sırası:
  04_predict_48h  -> (GDZ zaten horizon_day/Datetime üretiyor, ek adım yok)
  05_postprocess  -> (kendi delta hesaplarını yapar, forecast_logger'a dokunmaz)
  run_daily       -> write_forecast_log(ctx, predict_result)   (06'dan sonra)
  01_ingest       -> update_actuals_log(...)                    (D+1 yük dalgası)
  02_fetch_weather-> update_actuals_log_weather()                (~D+6 hava dalgası)
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config_live_gdz as C
from monitoring import forecast_logger as _shared
from monitoring.schema import FORECAST_LOG_SCHEMA, ACTUALS_LOG_SCHEMA

log = logging.getLogger("gdz_live")

DATA_DIR = C.DATA_DIR
RAW_TARGET_COL = C.GDZ_RAW_TARGET_COL
RAW_DATE_COL = C.RAW_DATE_COL

RAW_PREDICTIONS_PATH = DATA_DIR / "raw_predictions.parquet"
POSTPROC_PATH = DATA_DIR / "postprocessed_predictions.parquet"

WEATHER_STATION_TEMP_COLS = [f"{s}_app_temp_actual" for s in C.GDZ_WEATHER_POINTS]
WEATHER_STATION_GHI_COLS = [f"{s}_GHI_W_m2" for s in C.GDZ_WEATHER_POINTS]

# ── Paylaşımlı katmandan re-export (geriye-uyumluluk — çağıranlar değişmedi) ───
_write_typed_parquet = _shared._write_typed_parquet
compute_calendar_fields = _shared.compute_calendar_fields
derive_data_quality_flags = _shared.derive_data_quality_flags


def _forecast_log_path(edas_id: str, target_date: str, run_id: str) -> Path:
    return _shared._forecast_log_path(C.TENANT, target_date, run_id)


def _upsert_by_date(edas_id: str, updates: pd.DataFrame) -> int:
    return _shared.upsert_by_date(C.TENANT, updates)


def _upsert_actuals(edas_id: str, target_date: str, updates: pd.DataFrame) -> None:
    _shared.upsert_actuals(C.TENANT, target_date, updates)


def rebuild_duckdb_views() -> dict:
    return _shared.rebuild_duckdb_views(C.TENANT)


def heal_forecast_log_gaps(edas_id: Optional[str] = None) -> dict:
    return _shared.heal_forecast_log_gaps(C.TENANT)


def backup_logs_zip(keep_days: int = 30) -> Path:
    return _shared.backup_logs_zip(C.TENANT, keep_days)


def reconcile() -> dict:
    """Faz 3: heal + tamlık kontrolü. Gerçek kayıp (arşiv de yok) varsa
    logs/gaps/<date>.json'a yazar (bkz. monitoring/reconcile.py)."""
    from monitoring.reconcile import reconcile as _reconcile
    return _reconcile(C.TENANT)


# ── forecast_log yazımı (GDZ'ye özgü — T1/T2 ayrı kolon coalesce'i) ────────────

def write_forecast_log(
    ctx: dict,
    predict_result: Optional[dict] = None,
    postproc_path: Optional[Path] = None,
    source: str = "live",
) -> dict:
    """postprocessed_predictions.parquet -> forecast_log parquet (target_date
    başına partition, 06'dan sonra çağrılır).

    `predict_result`: run_daily.py'nin steps["04_predict"] sonucu — ADM'deki
    raw_predictions_meta.json sidecar'ının yerine, chronos_ok/cat_present
    bilgisini doğrudan taşır (GDZ'de sidecar dosyası yok).

    `postproc_path`/`source`: F0.3 (2026-07-14) — asof_regen_gdz.py sandbox'ının
    ürettiği `*_models_REGEN.parquet` kopyasından okumak için (ADM
    forecast_logger.py'deki postproc_path/meta_path deseniyle aynı gerekçe).
    Varsayılan (None/'live') canlı `run_daily.py` çağrısıyla BİREBİR AYNI —
    davranış değişikliği yok.
    """
    path = postproc_path or POSTPROC_PATH
    if not path.exists():
        return {"status": "no_postproc"}

    df = pd.read_parquet(path)
    if "Datetime" not in df.columns:
        return {"status": "no_datetime_col"}
    df["Datetime"] = pd.to_datetime(df["Datetime"])

    predict_result = predict_result or {}

    manifest = {}
    manifest_path = C.MODEL_ARCHIVE_DIR / ctx["run_id"] / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_snapshot = manifest.get("feature_snapshot_ref")

    n = len(df)

    def col(name, default=None):
        return df[name] if name in df.columns else pd.Series([default] * n, index=df.index)

    def coalesce(t1_col, t2_col):
        """GDZ'nin T1/T2 ayrı kolonlarını (concat sonrası her satırda biri NaN)
        tek bir 'o satırın kullandığı model tahmini' kolonuna birleştir."""
        t1 = col(t1_col)
        t2 = col(t2_col)
        return t1.combine_first(t2) if (t1_col in df.columns or t2_col in df.columns) else t1

    issue_ts = pd.Timestamp(ctx["started_at"])
    lead_time_h = ((df["Datetime"] - issue_ts) / pd.Timedelta(hours=1)).round().astype("int32")

    cal = compute_calendar_fields(pd.DatetimeIndex(df["Datetime"]))
    cal = cal.reset_index(drop=True)

    issue_date = pd.Timestamp(ctx["issue_date"]).date()
    horizon_days = (df["Datetime"].dt.date - issue_date).apply(lambda d: d.days).astype("int8")

    out = pd.DataFrame({
        "edas_id": ctx["edas_id"],
        "run_id": ctx["run_id"],
        "config_hash": ctx["config_hash"],
        "issue_ts": issue_ts,
        "target_ts": df["Datetime"],
        "target_date": df["Datetime"].dt.strftime("%Y-%m-%d"),
        "horizon_day": col("horizon_day"),
        "issue_date": issue_date,
        "horizon_days": horizon_days,
        "source": source,
        "lead_time_h": lead_time_h,
        "y_pred_xgb": coalesce("XGB_T1_Pred", "XGB_T2_Pred"),
        "y_pred_lgbm": coalesce("LGBM_T1_Pred", "LGBM_T2_Pred"),
        "y_pred_cat": coalesce("CAT_T1_Pred", "CAT_T2_Pred"),
        "y_pred_chronos": coalesce("CHRONOS_T1_Pred", "CHRONOS_T2_Pred"),
        "cat_present": True,
        "chronos_ok": bool(predict_result.get("chronos_ok", False)),
        "y_pred_ens_raw": col("Ensemble_Pred"),
        "meta_method": "avg_holiday_route",   # bkz. 04_predict_48h.py — Ridge stacker Faz 6.5
        "meta_w_xgb": None,
        "meta_w_lgbm": None,
        "meta_w_cat": None,
        "meta_w_chronos": None,
        "meta_intercept": None,
        "override_active": col("override_active", False),
        "override_delta": col("override_delta", 0.0),
        "subst_active": col("subst_active", False),
        "subst_delta": col("subst_delta", 0.0),
        "pv_bias_delta": col("pv_bias_delta", 0.0),
        "y_pred_final": col("Final_Pred"),
        "wx_temp_fcst": col("wx_temp_fcst"),
        "wx_ghi_fcst": col("wx_ghi_fcst"),
        "day_type": cal["day_type"],
        "flag_holiday": cal["flag_holiday"],
        "flag_bridge": cal["flag_bridge"],
        "flag_ramadan": cal["flag_ramadan"],
        "model_versions": json.dumps(manifest.get("model_versions", {}), ensure_ascii=False),
        "feature_snapshot_ref": feature_snapshot,
    })

    n_written = 0
    for target_date, part in out.groupby("target_date"):
        path = _forecast_log_path(ctx["edas_id"], target_date, ctx["run_id"])
        _write_typed_parquet(part, FORECAST_LOG_SCHEMA, path)
        n_written += len(part)

    log.info(f"[ForecastLog] {n_written} satır yazıldı -> {C.FORECAST_LOG_DIR}")
    return {"status": "ok", "rows": n_written, "target_dates": sorted(out["target_date"].unique().tolist())}


# ── actuals_log: D+1 yük dalgası (GDZ'ye özgü — tekil Tarih datetime kolonu) ───

def update_actuals_log(day_df: pd.DataFrame, edas_id: Optional[str] = None) -> dict:
    """01_ingest_actual'dan çağrılır. day_df: RAW_DATE_COL (tekil datetime) +
    RAW_TARGET_COL, tek bir günün (genelde 24) satırı — validate() sonrası.

    ADM'den fark: RAW_HOUR_COL yok — target_ts = RAW_DATE_COL'un kendisi."""
    edas_id = edas_id or C.EDAS_ID
    if day_df.empty:
        return {"status": "no_data"}

    target_ts = pd.to_datetime(day_df[RAW_DATE_COL])
    quality = derive_data_quality_flags(day_df[RAW_TARGET_COL])
    events = _shared.load_known_events(C.TENANT)

    updates = pd.DataFrame({
        "target_ts": target_ts.to_numpy(),
        "y_actual": day_df[RAW_TARGET_COL].to_numpy(),
        "data_quality_flag": quality.to_numpy(),
        "known_event": [_shared.known_event_for(edas_id, ts, events) for ts in target_ts],
    })

    n_written = _shared.upsert_by_date(C.TENANT, updates)

    log.info(f"[ActualsLog] {n_written} satır (y_actual) upsert edildi")
    return {"status": "ok", "rows": n_written}


# ── actuals_log: hava gerçekleşme dalgası (~D+6, GDZ'ye özgü GHI ortalaması) ───

def update_actuals_log_weather(edas_id: Optional[str] = None, lookback_days: int = 30) -> dict:
    """02_fetch_weather'dan çağrılır. GDZ_WEATHER.parquet'teki (DatetimeIndex,
    Tarih kolonu YOK) dolu (_actual) satırları actuals_log'a upsert eder.
    Sadece son `lookback_days` günü tarar."""
    edas_id = edas_id or C.EDAS_ID
    if not C.WEATHER_HISTORY_PARQUET.exists():
        return {"status": "no_weather_history"}

    wh = pd.read_parquet(C.WEATHER_HISTORY_PARQUET)
    wh = wh.reset_index().rename(columns={wh.index.name or "index": RAW_DATE_COL})
    wh[RAW_DATE_COL] = pd.to_datetime(wh[RAW_DATE_COL])

    cutoff = pd.Timestamp(date.today() - timedelta(days=lookback_days))
    wh = wh[wh[RAW_DATE_COL] >= cutoff].copy()

    temp_cols = [c for c in WEATHER_STATION_TEMP_COLS if c in wh.columns]
    ghi_cols = [c for c in WEATHER_STATION_GHI_COLS if c in wh.columns]
    if not temp_cols:
        return {"status": "missing_weather_cols"}

    wx_temp_actual = wh[temp_cols].mean(axis=1)
    # GHI_GDZ_Weighted stoklanmıyor — gbdt_features'ın kendi tanımıyla aynı
    # basit ortalama (ağırlıklı değil).
    wx_ghi_actual = wh[ghi_cols].mean(axis=1) if ghi_cols else pd.Series(np.nan, index=wh.index)
    has_actual = wx_temp_actual.notna() | wx_ghi_actual.notna()
    if not has_actual.any():
        return {"status": "no_actuals_yet"}

    wh = wh[has_actual]
    target_ts = wh[RAW_DATE_COL]

    updates = pd.DataFrame({
        "target_ts": target_ts.to_numpy(),
        "wx_temp_actual": wx_temp_actual[has_actual].to_numpy(),
        "wx_ghi_actual": wx_ghi_actual[has_actual].to_numpy(),
    })

    n_written = _shared.upsert_by_date(C.TENANT, updates)

    log.info(f"[ActualsLog] {n_written} satır (wx_actual) upsert edildi")
    return {"status": "ok", "rows": n_written}

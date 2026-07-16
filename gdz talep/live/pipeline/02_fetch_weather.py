"""
02_fetch_weather.py — Gelecek 48h+ Hava Tahmini (GDZ)
==========================================================
GDZ_LIVE_PORTING_PLAN.md Faz 2. GDZ'nin 19 istasyonu (İZMİR 12 + MANİSA 7)
için GERÇEK issue-time forecast (Open-Meteo `/v1/forecast`) çeker — GDZ'nin
araştırma tarafındaki `fetch_forecast_point` (Historical-Forecast-API) BU İŞ
İÇİN KULLANILAMAZ: o endpoint geçmiş tarihler için arşivlenmiş forecast döner,
henüz gerçekleşmemiş T+1/T+2 için veri döndürmez (bkz. config_live_gdz.py notu).

Ayrıca GDZ_WEATHER.parquet (araştırma tarafının actual-weather arşivi, Archive
API) günlük backfill ile güncel tutulur — ADM'nin weather_history.parquet
dayanıklılık deseniyle aynı gerekçe: bir istasyon bir gün boş dönerse NaN
kalıcılaşıp 03'ün NaN guard'ını tetiklememesi için her run'da son N günü tazeler.

Çıkış:
  - Output/GDZ_WEATHER.parquet         (upsert: actual, Archive API, raw {nokta}_{var} kolonları)
  - live/data/weather_fc_live.parquet  (gelecek forecast, GDZ_WEATHER.parquet ile AYNI ham şema)
"""

import sys
import time
import requests
import pandas as pd
from pathlib import Path
from datetime import date, timedelta

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "src"))
sys.path.insert(0, str(ROOT / "src"))   # live/src/ (forecast_logger, bare — Faz 6.2)

from config_live_gdz import DATA_DIR, WEATHER_HISTORY_PARQUET, WEATHER_FC_PARQUET
from config import GDZ_WEATHER_POINTS, OPEN_METEO_VARIABLES, WEATHER_COLUMN_MAP
from weather_fetch import OPEN_METEO_ARCHIVE_URL, _aggregate_weather_by_province  # gdz talep/src
from forecast_logger import update_actuals_log_weather

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS = 3          # bugün (T+0, geçmiş saatler dahil) + T+1 + T+2
BACKFILL_DAYS = 10         # her run'da actual arşivin son N günü tazelenir
HOURLY_PARAM = ",".join(OPEN_METEO_VARIABLES)


def _fetch_point(url: str, lat: float, lon: float, extra_params: dict,
                  point_name: str, retries: int = 3) -> pd.DataFrame:
    """Tek nokta için hava API çağrısı (forecast ya da archive) — GDZ WEATHER_COLUMN_MAP ile rename."""
    params = {
        "latitude": lat, "longitude": lon,
        "hourly": HOURLY_PARAM,
        "timezone": "Europe/Istanbul",
        "wind_speed_unit": "kmh",
        **extra_params,
    }
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            data = r.json()
            if "hourly" not in data:
                print(f"     [{point_name}] UYARI: 'hourly' yok: {list(data.keys())}")
                return pd.DataFrame()
            df = pd.DataFrame(data["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df = df.set_index("time")
            if df.index.tz is not None:
                df.index = df.index.tz_convert("Europe/Istanbul").tz_localize(None)
            df = df.rename(columns=WEATHER_COLUMN_MAP)
            df = df.rename(columns={c: f"{point_name}_{c}" for c in df.columns})
            return df
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** attempt
                print(f"     [{point_name}] hata ({e}), {wait}s bekleniyor...")
                time.sleep(wait)
            else:
                print(f"     [{point_name}] {retries} denemede başarısız: {e}")
                return pd.DataFrame()


def fetch_all_forecast() -> pd.DataFrame:
    """19 GDZ istasyonu için gerçek issue-time forecast (bugün+T+1+T+2)."""
    combined = None
    n = len(GDZ_WEATHER_POINTS)
    for i, (name, (lat, lon)) in enumerate(GDZ_WEATHER_POINTS.items()):
        print(f"   [{i+1}/{n}] {name}")
        df = _fetch_point(OPEN_METEO_FORECAST_URL, lat, lon,
                           {"forecast_days": FORECAST_DAYS}, name)
        if df.empty:
            print(f"   [Uyarı] {name} atlandı!")
            continue
        combined = df if combined is None else combined.join(df, how="outer")
        time.sleep(0.3)
    if combined is None:
        raise RuntimeError("Hava tahmini çekilemedi — tüm istasyonlar başarısız.")
    return combined.sort_index()


def backfill_actual_history(start: str, end: str) -> int:
    """Son BACKFILL_DAYS günü Archive API'den tazele, GDZ_WEATHER.parquet'e upsert et."""
    combined = None
    n = len(GDZ_WEATHER_POINTS)
    for i, (name, (lat, lon)) in enumerate(GDZ_WEATHER_POINTS.items()):
        df = _fetch_point(OPEN_METEO_ARCHIVE_URL, lat, lon,
                           {"start_date": start, "end_date": end}, name)
        if df.empty:
            continue
        combined = df if combined is None else combined.join(df, how="outer")
        time.sleep(0.3)
    if combined is None:
        print("     [Backfill] Uyarı: hiçbir istasyondan veri alınamadı.")
        return 0
    combined = combined.sort_index()

    if WEATHER_HISTORY_PARQUET.exists():
        hist = pd.read_parquet(WEATHER_HISTORY_PARQUET)
    else:
        hist = pd.DataFrame(columns=combined.columns)

    common_cols = [c for c in hist.columns if c in combined.columns]
    combined_aligned = combined.reindex(columns=hist.columns if len(hist.columns) else combined.columns)
    merged = pd.concat([hist, combined_aligned])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    WEATHER_HISTORY_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(WEATHER_HISTORY_PARQUET)
    return len(combined)


def run() -> dict:
    """
    Adım 02 — GDZ hava tahmini.

    Returns:
        {"status": "ok", "rows": N, "date_range": ["...", "..."]}
    """
    print("\n[02] GDZ hava tahmini çekiliyor (Open-Meteo /v1/forecast)...")

    forecast = fetch_all_forecast()

    today_start = pd.Timestamp(date.today())
    forecast = forecast[forecast.index >= today_start]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fc_path = DATA_DIR / "weather_fc_live.parquet"
    forecast.to_parquet(fc_path)

    print(f"     {len(forecast)} satır  |  {forecast.index.min()} → {forecast.index.max()}  |  kayıt: {fc_path.name}")

    # Actual arşiv backfill (Archive API, son N gün — dayanıklılık guard'ı)
    backfill_start = (date.today() - timedelta(days=BACKFILL_DAYS)).isoformat()
    backfill_end = (date.today() - timedelta(days=1)).isoformat()   # Archive API bugünü kapsamaz
    try:
        n_backfilled = backfill_actual_history(backfill_start, backfill_end)
        print(f"     [Backfill] {n_backfilled} satır güncellendi ({backfill_start} → {backfill_end})")
    except Exception as e:
        print(f"     [Backfill] Uyarı (pipeline devam ediyor): {e}")

    # Faz 6.2: actuals_log hava gerçekleşme dalgası (~D+6)
    try:
        wx_result = update_actuals_log_weather()
        print(f"     [ActualsLog] {wx_result}")
    except Exception as e:
        print(f"     [ActualsLog] Uyarı: {e}")

    return {
        "status": "ok",
        "rows": len(forecast),
        "date_range": [str(forecast.index.min().date()), str(forecast.index.max().date())],
    }


if __name__ == "__main__":
    result = run()
    print(result)

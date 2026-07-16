"""
config_live_gdz.py — GDZ Canlı Pipeline Yapılandırması
==========================================================
adm live/config_live.py'den mimari olarak türetilmiş (GDZ_LIVE_PORTING_PLAN.md,
Mimari B), ancak GDZ'nin KENDİ motorunu (gbdt_features, chronos_bridge,
weather_fetch, stacking, bias_correction) referans alır — Boray DataManager
motoru port edilmedi.

GDZ şema farkları (ADM'ye göre):
  - Master tekil `Tarih` datetime kolonu (Saat AYRI değil).
  - Hedef kolon master'da ham/raw isimle (`GDZ- Dağıtılan Enerji (MWh)`) durur;
    build_dataset.GDZDataPreparator.load_raw() bunu `GDZ_Dagitilan_Enerji_MWh`
    olarak yeniden adlandırır — canlı pipeline da aynı iki-isim akışını izler.
  - İstasyonlar: İZMİR (12) + MANİSA (7) = 19 nokta (config.GDZ_WEATHER_POINTS).
"""

import os
import sys
from pathlib import Path

# ── Üst proje (gdz talep/) — mevcut config.py, src/, Input/, Output/ reuse ────
LIVE_DIR  = Path(__file__).parent
GDZ_ROOT  = LIVE_DIR.parent

if str(GDZ_ROOT) not in sys.path:
    sys.path.insert(0, str(GDZ_ROOT))
from config import (  # noqa: E402  (GDZ araştırma config'i — reuse)
    RAW_TARGET_COL, GDZ_WEATHER_POINTS, PROVINCE_WEATHER_MAP,
    OPEN_METEO_VARIABLES, WEATHER_COLUMN_MAP,
    WARMUP_PERIOD, MAX_TRAIN_SIZE, TEST_SIZE,
    COLS_TO_DROP,
    ENABLE_A1_FEATURES, ENABLE_A2_FEATURES, ENABLE_A3_FEATURES,
    ENABLE_THERMAL_FEATURES, ENABLE_HUMIDITY_FEATURES, ENABLE_WIND_INTERACTION,
    ENABLE_HOLIDAY_SUBSTITUTION, ENABLE_HOLIDAY_LAG_CLEAN,
    CHRONOS_MODEL_ID, CHRONOS_ADAPTER_PATH, CHRONOS_CONTEXT_LENGTH,
    CHRONOS_FORCE_CPU, CHRONOS_USE_COVARIATES, CHRONOS_T2_LAG_STRATEGY,
)

# ── Dizin yapısı (canlı) ───────────────────────────────────────────────────────
DATA_DIR         = LIVE_DIR / "data"
MODELS_DIR       = LIVE_DIR / "models"           # günlük yeniden eğitilen GBDT'ler
OUTPUT_DIR       = LIVE_DIR / "output"            # müşteri teslim dosyaları
ARCHIVE_DIR      = OUTPUT_DIR / "archive"
LOGS_DIR         = LIVE_DIR / "logs"
SRC_DIR          = GDZ_ROOT / "src"               # ADM'deki gibi ayrı kopya DEĞİL — reuse

# DELIVERY_ROOT: ADM+GDZ ortak paylasilan musteri teslim klasoru. GDZ'nin kendi
# output_paths.py'si yok — ADM'nin (adm live/src/output_paths.py) reuse edilir,
# config_live_gdz uzerinden re-export edilir (ADM'deki config_live.py ile ayni desen).
_ADM_SRC = GDZ_ROOT.parent / "adm live" / "src"
# Ortak modülü bulmak için ADM src erişilebilir olmalı; fakat listenin başına
# alınırsa GDZ subprocess'i `run_context`/`forecast_logger` gibi aynı adlı ADM
# modüllerini yükler. GDZ yolları her zaman öncelikli kalmalı.
if str(_ADM_SRC) not in sys.path:
    sys.path.append(str(_ADM_SRC))
from output_paths import DELIVERY_ROOT  # noqa: E402

# Araştırma tarafındaki büyüyen master + hava cache'leri (reuse, tek kaynak).
GDZ_MASTER_PARQUET      = GDZ_ROOT / "Input" / "GDZ_MASTER.parquet"
GDZ_RAW_TARGET_COL      = "GDZ- Dağıtılan Enerji (MWh)"   # master'daki ham kolon adı
WEATHER_HISTORY_PARQUET = GDZ_ROOT / "Output" / "GDZ_WEATHER.parquet"       # actual (Archive API)
WEATHER_FC_PARQUET      = GDZ_ROOT / "Output" / "GDZ_WEATHER_FC_LIVE.parquet"  # canlı 48h+ forecast
# NOT: GDZ_WEATHER_FC.parquet (config.WEATHER_FC_CACHE) Historical-Forecast-API
# çıktısı — GEÇMİŞ tarihler için arşivlenmiş forecast (backtest'te look-ahead
# bias'ı önlemek için). Canlıda T+1/T+2 GERÇEK gelecek olduğundan Historical-
# Forecast-API bu tarihler için veri DÖNDÜRMEZ — 02_fetch_weather.py gerçek
# /v1/forecast (issue-time) endpoint'ini kullanmalı, ayrı bir dosyaya yazar.

RAW_DATE_COL = "Tarih"   # GDZ tekil datetime kolonu — ADM'nin Saat ayrımı YOK

# ── Chronos adapter (varsa GDZ'nin kendi LoRA'sı, Faz 4) ──────────────────────
GDZ_CHRONOS_LORA_DIR = GDZ_ROOT / "Output" / "Model" / "gdz_chronos_lora"

# ── Run-context / reprodüksiyon (Faz 6'da aktifleşir) ─────────────────────────
EDAS_ID              = "GDZ"
MODEL_ARCHIVE_DIR    = MODELS_DIR / "archive"
RUN_CONTEXT_PATH     = DATA_DIR / "run_context.json"
ARCHIVE_RETENTION_DAYS = 90

# ── Forecast/actuals log deposu (Faz 6) — ADM ile aynı gerekçe: OneDrive DIŞI ─
LOG_ROOT           = Path(r"C:\dev\stlf-lab\_logs\gdz")  # STLF-LAB yamasi
FORECAST_LOG_DIR   = LOG_ROOT / "forecast_log"
ACTUALS_LOG_DIR    = LOG_ROOT / "actuals_log"
MONITORING_DB      = LOG_ROOT / "monitoring.duckdb"
KNOWN_EVENTS_CSV   = LOG_ROOT / "known_events.csv"     # Faz 6.4+'da aktifleşir
LOG_BACKUP_DIR     = LOGS_DIR / "backup"
ALERTS_DIR         = LOG_ROOT / "alerts"

# ── Scorecard (adm live/src/scorecard.py'den port — ADM ile ayni degerler) ────
HEADLINE_HORIZON            = "T+2"    # GDZ'de musteri-teslim gunu (T2=yarin)
SCORECARD_REBUILD_WINDOW_DAYS = 400
SCORECARD_WINDOWS           = (7, 30, 365)
Z_THRESHOLD                 = 3.0
Z_BASELINE_WINDOW_DAYS       = 30
Z_WARMUP_MIN_DAYS           = 30

# ── Günlük veri kaynağı (ADM ile PAYLAŞIMLI YYYY.MM/DD klasör yapısı) ─────────
# data_scanner.py zaten "gediz": "DemandaBereket_Gediz_Daily.csv" mapping'ine
# sahip (ADM'den reuse) — region="gediz" ile çağrılır.
LIVE_DATA_DIR = GDZ_ROOT.parent.parent.parent / "02_Alınan Veriler" / "gdz-adm live" / "talep"
INGEST_REGION = "gediz"

# ── Model dosyaları (canlı, günlük retrain) ───────────────────────────────────
MODEL_LGBM_PATH = MODELS_DIR / "live_lightgbm_gdz.txt"
MODEL_CAT_PATH  = MODELS_DIR / "live_catboost_gdz.cbm"
MODEL_XGB_PATH  = MODELS_DIR / "live_xgboost_gdz.json"
MODEL_STACKER_T1_PATH = MODELS_DIR / "stacking_ridge_t1.joblib"
MODEL_STACKER_T2_PATH = MODELS_DIR / "stacking_ridge_t2.joblib"

# ── Recency (yakınlık) ağırlıklandırma ────────────────────────────────────────
# ADM'den port: GBDT eğitiminde örneklere yaşına göre üstel azalan sample_weight,
# w = 0.5 ** (yaş_gün / RECENCY_HALFLIFE_DAYS). Amaç: yaz rampasında modelin
# güncel yük seviyesini takip etmesi — eşit ağırlıkla 2.5 yıl eğitim, rampada
# sistematik düşük-tahmine yol açıyordu. GDZ ME=-42 MWh'nin bir kısmı da bu
# kaynaklı olabilir.
ENABLE_RECENCY_WEIGHTING = True
RECENCY_HALFLIFE_DAYS    = 60

# ── Çıktı ──────────────────────────────────────────────────────────────────────
OUTPUT_FILENAME_TEMPLATE = "GDZ_forecast_{date}.xlsx"

# ── Ensemble ağırlıkları (2026-07-07 kalibrasyon turu) ────────────────────────
# DEFAULT_ENSEMBLE_WEIGHTS: 90-günlük (2026-03-30->06-28), include_weather=True
# (production'la elma-elma) T2 backtest'inden ters-MAPE ağırlıklandırma
# (train MAPE: LGBM 2.73/XGB 2.81/CAT 3.13/CHRONOS 3.35 -> normalize edilmiş
# 1/MAPE). Out-of-sample doğrulama (70/30 kronolojik split): eşit-ağırlık
# TEST MAPE 3.50% -> ters-MAPE TEST MAPE 3.45% (küçük ama tutarlı kazanç;
# Chronos-ağırlıklı/Chronos+CAT-only şemaları TEST'te belirgin KÖTÜ çıktı,
# ~4.0-4.2% — kullanılmamalı). Statik global bias-correction ayrıca test
# edildi, kanıtsız (yıl-boyu STACKED_RESULTS 70/30 split: MAPE 3.05%->3.03%,
# aylık kırılımda işaret değiştiriyor — reddedildi, uygulanmadı).
# compute_ensemble_weights() bu sabiti SADECE yeterli canlı log geçmişi
# birikene kadar (ROLLING_WEIGHT_MIN_ROWS) fallback olarak kullanır.
DEFAULT_ENSEMBLE_WEIGHTS = {"LGBM": 0.27, "CAT": 0.24, "XGB": 0.27, "CHRONOS": 0.22}
ROLLING_WEIGHT_LOOKBACK_DAYS = 60
ROLLING_WEIGHT_MIN_ROWS = 14 * 24  # >=14 gün T2 verisi birikmeden rolling'e geçme
ROLLING_RIDGE_MIN_SAMPLES = 168

# ── Arşivlenecek / hash'lenecek artefaktlar (Faz 6.1, run_context.py) ─────────
# 04'ün canlıda eğittiği tahmini üreten model — T2 (yarın, müşteri-teslim) fit'i
# persist edilir (T1 sadece recursive ara adım, arşivlenmez).
FEATURE_MATRIX_PATH = DATA_DIR / "feature_matrix.parquet"
DAILY_RETRAINED_MODELS = [
    MODEL_LGBM_PATH,
    MODEL_CAT_PATH,
    MODEL_XGB_PATH,
]
# ── Ensemble bias düzeltme (sistematik under-estimation karşıtı) ──────────────────
# GDZ as-of backtest ME=-42 MWh (sistematik under-prediction, bkz.
# ensemble_opt_report_GDZ.json). ADM modeli port edildi: T+2 +15 MWh, T+1 +10 MWh,
# haftasonu scale ile. 2026-07-10 ensemble optimizasyonu holdout(3gün)'da
# doğrulayamadı (holdout çok kısa), ancak ME işareti/büyüklüğü aynı yönde —
# uzun vadede bias faydalı. Gerektiğinde kapatılabilir (ENABLE_ENSEMBLE_BIAS=False).
ENSEMBLE_BIAS_CORRECTION_T1_MWH = 10
ENSEMBLE_BIAS_CORRECTION_T2_MWH = 15
ENSEMBLE_BIAS_WEEKEND_SCALE_T1 = 0.30
ENSEMBLE_BIAS_WEEKEND_SCALE_T2 = 0.30
ENSEMBLE_BIAS_SUNDAY_SCALE_T1   = 0.00
ENSEMBLE_BIAS_SUNDAY_SCALE_T2   = 0.00

# ── GDZ'de henüz donmuş/git-tracked kalibrasyon artefaktı yok (bias correction
# kapalı, bkz. pipeline/05_postprocess.py) — ADM'nin FROZEN_ARTEFACTS'ının
# GDZ karşılığı boş.
FROZEN_ARTEFACTS: list = []
# Büyük donmuş adapter (kullanılmıyor ama varsa parmak izi manifest'e düşer).
CHRONOS_ADAPTER_DIR = GDZ_CHRONOS_LORA_DIR

# STLF-LAB P6 (kampanya, LAB_PLAN.md §B-L5) — canlıda HER ZAMAN False, sadece
# GBDT tek-model kampanyalarında evaluate.py bunu geçici olarak True'ya çeker
# (bkz. ADM config_live.py:SKIP_CHRONOS — aynı desen, aynı gerekçe). True
# olduğunda 04_predict_48h.py ZATEN VAR OLAN "Chronos çöktü" fallback yolunu
# (chronos_ok=False, GBDT-only ensemble) tetikler.
SKIP_CHRONOS = False

# ── Faz 2 (monitoring refactor, 2026-07-10): ortak monitoring/ paketi için ────
# monitoring/ "adm live/" altında yaşıyor (git-tracked orada) — GDZ buraya
# sys.path ile erişir. TenantConfig instance'ı — src/forecast_logger.py ve
# src/scorecard.py bunu monitoring.forecast_logger / monitoring.scorecard'a
# parametre olarak geçirir.
_ADM_LIVE_DIR = GDZ_ROOT.parent / "adm live"
if str(_ADM_LIVE_DIR) not in sys.path:
    sys.path.append(str(_ADM_LIVE_DIR))
from monitoring.tenant_config import TenantConfig  # noqa: E402

TENANT = TenantConfig(
    edas_id=EDAS_ID,
    logger_name="gdz_live",
    log_root=LOG_ROOT,
    archive_dir=ARCHIVE_DIR,
    weather_history_parquet=WEATHER_HISTORY_PARQUET,
    known_events_csv=KNOWN_EVENTS_CSV,
    alerts_dir=ALERTS_DIR,
    log_backup_dir=LOG_BACKUP_DIR,
    weather_station_temp_cols=[f"{s}_app_temp_actual" for s in GDZ_WEATHER_POINTS],
    # Gece/akşam under-forecast + sabah over-forecast deseni (bkz. Faz 2b-5
    # model_segment_breakdown bulguları, 2026-07-13) sıcaklığa daha duyarlı bir
    # tenant işaret ediyor. Betimleyici metadata, bkz. monitoring/tenant_config.py.
    feature_profile="weather_weighted",
    horizon_day_label_offset=1,   # GDZ: horizon_days=0 -> "T+1" (T1=bugun), 1 gecikmeli
    z_baseline_window_days=Z_BASELINE_WINDOW_DAYS,
    z_warmup_min_days=Z_WARMUP_MIN_DAYS,
    z_threshold=Z_THRESHOLD,
    scorecard_rebuild_window_days=SCORECARD_REBUILD_WINDOW_DAYS,
    scorecard_windows=SCORECARD_WINDOWS,
    headline_horizon=HEADLINE_HORIZON,
)

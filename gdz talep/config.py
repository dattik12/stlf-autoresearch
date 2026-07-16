# -*- coding: utf-8 -*-
"""
GDZ Talep Tahmini - Konfigürasyon
==================================
GDZ: İzmir + Manisa elektrik dağıtım bölgesi
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- DOSYA YOLLARI ---
RAW_INPUT_PATH = os.path.join(BASE_DIR, 'raw input', 'Gdz 2018-2026 Mayıs Saatlik Dağıtılan Enerji.xlsx')
OUTPUT_DIR = os.path.join(BASE_DIR, 'Output')
PARQUET_CACHE = os.path.join(OUTPUT_DIR, 'GDZ_PREPARED.parquet')
WEATHER_CACHE = os.path.join(OUTPUT_DIR, 'GDZ_WEATHER.parquet')
WEATHER_FC_CACHE = os.path.join(OUTPUT_DIR, 'GDZ_WEATHER_FC.parquet')

# --- KRİTİK KOLON İSİMLERİ ---
RAW_TARGET_COL = "GDZ_Dagitilan_Enerji_MWh"
RAW_DATE_COL = "Tarih"

# --- ZAMANSAL FİLTRELEME ---
DATA_START_DATE = None
DATA_END_DATE = None

# --- CV PARAMETRELERİ ---
# NOT (PLAN.md Faz 0.3): TEST_SIZE/NUM_OF_SPLITS/MAX_TRAIN_SIZE şu an hiçbir
# pipeline tarafından tüketilmiyor (dead config) — Faz 1'in rolling backtest
# çerçevesinde (src/backtest_framework.py) gerçek implementasyona bağlanacak.
TEST_SIZE = 48
WARMUP_PERIOD = 504
NUM_OF_SPLITS = 365
MAX_TRAIN_SIZE = 22000

# --- MODEL ADI ---
MODEL_NAME = 'xgboost_model_gdz.json'
REPORT_FILENAME = "GDZ_FINAL_ENSEMBLE.xlsx"

# ============================================================================
# GDZ METEOROLOJİ NOKTALARI (İZMİR + MANİSA)
# ============================================================================
GDZ_WEATHER_POINTS = {
    # İZMİR (12 nokta)
    'IZMIR_Merkez':             (38.4192, 27.1287),
    'IZMIR_Aliaga_Sanayi':      (38.7957, 26.9707),
    'IZMIR_Bornova':            (38.4556, 27.2120),
    'IZMIR_Cigli_AOSB':         (38.4961, 27.0622),
    'IZMIR_Gaziemir':           (38.3306, 27.1427),
    'IZMIR_Torbali_Sanayi':     (38.1526, 27.3719),
    'IZMIR_Kemalpasa_Sanayi':   (38.4257, 27.4111),
    'IZMIR_Cesme_Kiyi':         (38.3243, 26.3068),
    'IZMIR_Bergama':            (39.1208, 27.1804),
    'IZMIR_Odemis_Ic':          (38.2276, 27.9686),
    'IZMIR_Menemen':            (38.6070, 27.0692),
    'IZMIR_Karsiyaka':          (38.4609, 27.1131),
    # MANİSA (7 nokta)
    'MANISA_Merkez':            (38.6155, 27.4256),
    'MANISA_Turgutlu':          (38.4933, 27.7083),
    'MANISA_Salihli':           (38.4790, 28.1349),
    'MANISA_Akhisar':           (38.9206, 27.8375),
    'MANISA_Soma':              (39.1848, 27.6094),
    'MANISA_Alasehir':          (38.3500, 28.5167),
    'MANISA_OSB':               (38.6300, 27.4500),
}

# İl bazlı ortalama sütun map'i (aggregation sonrası)
PROVINCE_WEATHER_MAP = {
    'IZMIR':  'IZMIR_app_temp_actual',
    'MANISA': 'MANISA_app_temp_actual',
}

# Open-Meteo API değişkenleri
OPEN_METEO_VARIABLES = [
    'temperature_2m',
    'apparent_temperature',
    'precipitation',
    'cloud_cover',
    'shortwave_radiation_instant',
    'relative_humidity_2m',
    'wind_speed_10m',
    'wind_gusts_10m',
    'weather_code',
    'sunshine_duration',
]

# Kolon ismi mapping: open-meteo -> bizim format
WEATHER_COLUMN_MAP = {
    'temperature_2m':               'temp_actual',
    'apparent_temperature':          'app_temp_actual',
    'precipitation':                 'precip_actual',
    'cloud_cover':                   'cloud_actual',
    'shortwave_radiation_instant':   'GHI_W_m2',
    'relative_humidity_2m':          'humidity_actual',
    'wind_speed_10m':                'wind_speed_actual',
    'wind_gusts_10m':                'wind_gusts_actual',
    'weather_code':                  'weather_code',
    'sunshine_duration':             'sunshine_min',
}

# ============================================================================
# A-FAMILY FEATURES (A1: momentum, A2: volatility, A3: ratio)
# ============================================================================
ENABLE_A1_FEATURES = True
ENABLE_A2_FEATURES = True
ENABLE_A3_FEATURES = True

# ============================================================================
# THERMAL FEATURES
# ============================================================================
ENABLE_THERMAL_FEATURES = True
ENABLE_THERMAL_ADAPTATION = True
ENABLE_HUMIDITY_FEATURES = True
ENABLE_WIND_INTERACTION = True

CDD_STREAK_THRESHOLD = 5.0
HDD_STREAK_THRESHOLD = 5.0
TROPICAL_NIGHT_THRESHOLD = 20.0
HOT_THRESHOLD = 28.0
HIGH_HUMIDITY_THRESHOLD = 70.0
WIND_STILL_THRESHOLD = 1.5

# ============================================================================
# SOLAR FEATURES
# ============================================================================
ENABLE_SOLAR_CLEARSKY_FEATURES = False  # Hava durumu verisi yokken False
ENABLE_SOLAR_ERA_FEATURE = False

# ============================================================================
# CHRONOS-2 CONFIG
# ============================================================================
CHRONOS_MODEL_ID = "amazon/chronos-2"
CHRONOS_ADAPTER_PATH = None
CHRONOS_CONTEXT_LENGTH = 2048
CHRONOS_FORCE_CPU = False
CHRONOS_USE_COVARIATES = True
CHRONOS_T2_LAG_STRATEGY = "non-recursive"  # 'recursive' veya 'non-recursive'

# ============================================================================
# HOLIDAY SUBSTITUTION (Bayram sonrası düzeltme)
# NOT (PLAN.md Faz 0.3): Bu iki flag şu an hiçbir yerde okunmuyor (dead config)
# — Faz 4'te holiday lag substitution implementasyonuna bağlanacak.
# ============================================================================
ENABLE_HOLIDAY_SUBSTITUTION = True
ENABLE_HOLIDAY_LAG_CLEAN = True

# ============================================================================
# DROP LIST (Model öncesi çıkarılacak kolonlar)
# ============================================================================
COLS_TO_DROP = [
    "After_Bayram",
    "Haftanin_gunu_Sin", "Haftanin_gunu_Cos",
    "Gun_Sin", "Gun_Cos",
    "Ay_Sin", "Ay_Cos",
    "Saat_Sin", "Saat_Cos",
    "Rolling_Mean_3h",
    "Rolling_Mean_168h",
    "OzelGun_Adi",
]

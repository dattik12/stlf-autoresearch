"""
03_build_features.py — Feature Matrisi Kurulumu (GDZ)
==========================================================
GDZ_LIVE_PORTING_PLAN.md Faz 3. Büyüyen GDZ_MASTER (geçmiş actual) +
GDZ_WEATHER.parquet (geçmiş actual hava) + weather_fc_live.parquet (gelecek
hava tahmini) birleştirir, GDZ'nin KENDİ `GDZDataPreparator`/`_aggregate_weather_by_province`
motorunu kullanarak (Boray DataManager DEĞİL — Mimari B) feature mühendisliğini çalıştırır.

DataPreparator.final_cleanup()'ın `dropna()`'sı ATLANIR — hedefi NaN olan
(gelecek 48-72h tahmin penceresi) satırlar hayatta kalmalı. ADM 03'teki
_suppress_dropna hack'i yerine burada GDZDataPreparator hiç çağrılmıyor; onun
yerine adımlar tek tek (calendar, lag, rolling, temp, a-family, solar,
interaction) çağrılıp özel bir final-cleanup uygulanıyor.

Giriş:  Input/GDZ_MASTER.parquet, Output/GDZ_WEATHER.parquet, live/data/weather_fc_live.parquet
Çıkış:  live/data/feature_matrix.parquet
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "src"))

from config_live_gdz import (
    DATA_DIR, GDZ_MASTER_PARQUET, GDZ_RAW_TARGET_COL, RAW_DATE_COL,
    WEATHER_HISTORY_PARQUET, WARMUP_PERIOD, COLS_TO_DROP,
)
from config import RAW_TARGET_COL
from weather_fetch import _aggregate_weather_by_province
from build_dataset import GDZDataPreparator

FEATURE_MATRIX_PATH = DATA_DIR / "feature_matrix.parquet"
WEATHER_FC_LIVE_PATH = DATA_DIR / "weather_fc_live.parquet"


def merge_actual_and_forecast() -> pd.DataFrame:
    """Geçmiş actual (master+weather) + gelecek forecast hava birleşimi.

    Tam saatlik index kurulup (master.min -> weather_fc.max) hedef ve hava
    bu index'e reindex edilir: hedef gelecek saatlerde otomatik NaN kalır,
    hava geçmişte actual'dan, boşluklarda (ve gelecekte) forecast'tan doldurulur.
    """
    master = pd.read_parquet(GDZ_MASTER_PARQUET)
    master[RAW_DATE_COL] = pd.to_datetime(master[RAW_DATE_COL])
    master = master.set_index(RAW_DATE_COL).sort_index()
    master = master.rename(columns={GDZ_RAW_TARGET_COL: RAW_TARGET_COL})
    # Excel floating-point hassasiyet hatası (10:59:59.999 -> 11:00:00) — bkz.
    # build_dataset.GDZDataPreparator.load_raw() docstring'i. GDZ_MASTER.parquet
    # bu düzeltme OLMADAN seed edilmiş (28285 satır .999 milisaniye taşıyor);
    # burada SADECE okuma anında (dosya değiştirilmeden) düzeltiliyor.
    master.index = master.index.round("h")
    master = master.groupby(level=0).mean()

    weather_actual = pd.read_parquet(WEATHER_HISTORY_PARQUET)
    weather_fc = pd.read_parquet(WEATHER_FC_LIVE_PATH)

    full_index = pd.date_range(start=master.index.min(), end=weather_fc.index.max(), freq="h")

    target = master[RAW_TARGET_COL].reindex(full_index)

    common_cols = [c for c in weather_actual.columns if c in weather_fc.columns]
    wa = weather_actual[common_cols].reindex(full_index)
    wf = weather_fc[common_cols].reindex(full_index)
    weather = wa.combine_first(wf)

    combined = weather.copy()
    combined[RAW_TARGET_COL] = target
    combined = _aggregate_weather_by_province(combined)
    return combined


def _final_cleanup_no_dropna(prep: GDZDataPreparator) -> pd.DataFrame:
    """GDZDataPreparator.final_cleanup()'ın canlıya uyarlanmış hali: COLS_TO_DROP +
    WARMUP_PERIOD kırpma uygulanır, ama dropna() ATLANIR (tahmin penceresi
    hedefi NaN — hayatta kalmalı). Binary kolonlar int'e çevrilir."""
    df = prep.df

    existing_drop = [c for c in COLS_TO_DROP if c in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop)

    if WARMUP_PERIOD > 0:
        df = df.iloc[WARMUP_PERIOD:]

    for col in df.columns:
        if col.startswith("Is_") or col in [
            "weekday_after_bayram", "is_religional_holiday",
            "before_yilbasi", "weekday_after_yilbasi",
            "Secim_Gunu", "Milli_Bayram", "Yilbasi",
        ]:
            df[col] = df[col].astype("float64")  # NaN-safe (predict penceresinde bazı takvim kolonları NaN olabilir)

    return df


def run() -> dict:
    """
    Adım 03 — feature matrisini kur.

    Returns:
        {"status": "ok", "n_rows": N, "n_features": F, "last_actual_ts": "..."}
    """
    print("\n[03] Feature matrisi kuruluyor...")

    combined = merge_actual_and_forecast()

    actual_mask = combined[RAW_TARGET_COL].notna()
    last_actual_ts = str(combined.index[actual_mask][-1])
    print(f"     Son actual: {last_actual_ts}")

    prep = GDZDataPreparator(add_weather=False)
    prep.df = combined
    prep.add_calendar_features()
    prep.add_lag_features()
    prep.add_rolling_features()
    prep.add_temperature_derived_features()
    prep.add_a_family_features()
    prep.add_solar_features()
    prep.add_interaction_features()

    feature_df = _final_cleanup_no_dropna(prep)

    FEATURE_MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(FEATURE_MATRIX_PATH)

    # NaN GUARD — eğitim satırlarında (hedef dolu) NaN feature varsa pipeline durur
    train_mask = feature_df[RAW_TARGET_COL].notna()
    if train_mask.any():
        nan_count = int(feature_df.loc[train_mask].isna().sum().sum())
        if nan_count > 0:
            nan_cols = feature_df.loc[train_mask].isna().sum()
            nan_cols = nan_cols[nan_cols > 0].sort_values(ascending=False)
            msg = f"CRITICAL: {nan_count} NaN cells in training data!\n"
            for c, n in nan_cols.head(10).items():
                msg += f"  {c}: {n} NaN\n"
            raise RuntimeError(msg)
        print("     NaN guard: OK (0 NaN)")

    n_predict = int((~train_mask).sum())
    n_features = feature_df.select_dtypes(include=["number", "bool"]).shape[1]
    print(f"     {len(feature_df)} satır ({n_predict} tahmin penceresi)  |  {n_features} feature  |  kayıt: {FEATURE_MATRIX_PATH.name}")

    return {
        "status": "ok",
        "n_rows": len(feature_df),
        "n_predict": n_predict,
        "n_features": n_features,
        "last_actual_ts": last_actual_ts,
    }


if __name__ == "__main__":
    result = run()
    print(result)

# -*- coding: utf-8 -*-
"""
GDZ Talep Tahmini - Hava Durumu Verisi Çekme (Open-Meteo Archive API)
======================================================================
İzmir + Manisa için 19 noktadan 2018-2026 dönemi meteorolojik veri çeker.

Open-Meteo Archive API: https://archive-api.open-meteo.com/
Ücretsiz, rate-limited (10,000 calls/day)
"""

import pandas as pd
import numpy as np
import time
import os
import sys
import requests
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    GDZ_WEATHER_POINTS,
    OPEN_METEO_VARIABLES,
    WEATHER_COLUMN_MAP,
    WEATHER_CACHE,
    WEATHER_FC_CACHE,
)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def fetch_single_point(lat: float, lon: float, start_date: str, end_date: str,
                       max_retries: int = 3) -> pd.DataFrame:
    """
    Tek bir koordinat noktası için Open-Meteo Archive API'den veri çeker.
    Returns: DataFrame with hourly weather data.
    """
    params = {
        'latitude': lat,
        'longitude': lon,
        'start_date': start_date,
        'end_date': end_date,
        'hourly': ','.join(OPEN_METEO_VARIABLES),
        'timezone': 'Europe/Istanbul',
        'wind_speed_unit': 'kmh',
    }

    for attempt in range(max_retries):
        try:
            resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=120)
            resp.raise_for_status()
            data = resp.json()

            if 'hourly' not in data:
                print(f"  UYARI: API yanıtında 'hourly' yok. Yanıt: {list(data.keys())}")
                return pd.DataFrame()

            hourly = data['hourly']
            df = pd.DataFrame(hourly)
            df['time'] = pd.to_datetime(df['time'])
            df.set_index('time', inplace=True)
            df.index = df.index.tz_convert('Europe/Istanbul').tz_localize(None)

            # Kolon isimlerini dönüştür
            df.rename(columns=WEATHER_COLUMN_MAP, inplace=True)
            return df

        except Exception as e:
            print(f"  Deneme {attempt+1}/{max_retries} başarısız: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))

    print(f"  Tüm denemeler başarısız oldu!")
    return pd.DataFrame()


def fetch_forecast_point(lat: float, lon: float, start_date: str, end_date: str,
                         max_retries: int = 3) -> pd.DataFrame:
    """
    Tek bir koordinat noktası için Open-Meteo Historical Forecast API'den
    (gerçekte o tarihte üretilmiş olan forecast verisi, actual DEĞİL) veri çeker.
    Faz 2.5b - Faz 2.5a'daki actual-weather-proxy'nin yerini alacak gerçek
    forecast sinyali. Aynı fetch/retry deseni fetch_single_point ile paylaşılıyor,
    sadece endpoint farklı.
    """
    params = {
        'latitude': lat,
        'longitude': lon,
        'start_date': start_date,
        'end_date': end_date,
        'hourly': ','.join(OPEN_METEO_VARIABLES),
        'timezone': 'Europe/Istanbul',
        'wind_speed_unit': 'kmh',
    }

    for attempt in range(max_retries):
        try:
            resp = requests.get(OPEN_METEO_HISTORICAL_FORECAST_URL, params=params, timeout=120)
            resp.raise_for_status()
            data = resp.json()

            if 'hourly' not in data:
                print(f"  UYARI: API yanıtında 'hourly' yok. Yanıt: {list(data.keys())}")
                return pd.DataFrame()

            hourly = data['hourly']
            df = pd.DataFrame(hourly)
            df['time'] = pd.to_datetime(df['time'])
            df.set_index('time', inplace=True)
            df.index = df.index.tz_convert('Europe/Istanbul').tz_localize(None) if df.index.tz is not None else df.index

            df.rename(columns=WEATHER_COLUMN_MAP, inplace=True)
            return df

        except Exception as e:
            print(f"  Deneme {attempt+1}/{max_retries} başarısız: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))

    print(f"  Tüm denemeler başarısız oldu!")
    return pd.DataFrame()


def fetch_all_gdz_forecast(start_date: str, end_date: str, save_cache: bool = True) -> dict:
    """
    GDZ bölgesindeki tüm noktalar için Historical Forecast API'den veri çeker
    (Faz 2.5b). fetch_all_gdz_weather ile aynı iskelet, sadece tekil-nokta
    fetch fonksiyonu ve kaydedilen cache yolu farklı.
    """
    os.makedirs(os.path.dirname(WEATHER_FC_CACHE), exist_ok=True)

    forecast_data = {}
    total_points = len(GDZ_WEATHER_POINTS)

    print(f"[WeatherFetch] (FORECAST) Toplam {total_points} nokta için veri çekiliyor...")
    print(f"[WeatherFetch] Tarih aralığı: {start_date} -> {end_date}")

    for i, (point_name, (lat, lon)) in enumerate(GDZ_WEATHER_POINTS.items()):
        print(f"\n  [{i+1}/{total_points}] {point_name} ({lat:.4f}, {lon:.4f})", end=' ', flush=True)

        df = fetch_forecast_point(lat, lon, start_date, end_date)
        if len(df) > 0:
            forecast_data[point_name] = df
            print(f"-> {len(df)} satır ({df.index.min()} - {df.index.max()})")
        else:
            print("-> VERİ ALINAMADI!")

        if i < total_points - 1:
            time.sleep(0.5)

    if save_cache and forecast_data:
        _save_forecast_combined(forecast_data)

    return forecast_data


def _save_forecast_combined(forecast_data: dict):
    """fetch_all_gdz_forecast çıktısını tek DataFrame'de birleştirip WEATHER_FC_CACHE'e kaydeder."""
    combined_dfs = []
    for point_name, df in forecast_data.items():
        cols = {col: f"{point_name}_{col}" for col in df.columns}
        combined_dfs.append(df.rename(columns=cols))

    if combined_dfs:
        full_forecast = pd.concat(combined_dfs, axis=1)
        full_forecast.sort_index(inplace=True)
        os.makedirs(os.path.dirname(WEATHER_FC_CACHE), exist_ok=True)
        full_forecast.to_parquet(WEATHER_FC_CACHE, engine='pyarrow')
        print(f"\n[WeatherFetch] (FORECAST) Kaydedildi: {WEATHER_FC_CACHE}")
        print(f"  -> Boyut: {full_forecast.shape}")


def fetch_all_gdz_weather(start_date: str = '2018-01-01',
                          end_date: str = '2026-06-30',
                          save_cache: bool = True) -> dict:
    """
    GDZ bölgesindeki tüm noktalar için hava durumu verisi çeker.

    Returns: dict {nokta_adı: DataFrame}
    """
    os.makedirs(os.path.dirname(WEATHER_CACHE), exist_ok=True)

    weather_data = {}
    total_points = len(GDZ_WEATHER_POINTS)

    print(f"[WeatherFetch] Toplam {total_points} nokta için veri çekiliyor...")
    print(f"[WeatherFetch] Tarih aralığı: {start_date} -> {end_date}")

    for i, (point_name, (lat, lon)) in enumerate(GDZ_WEATHER_POINTS.items()):
        print(f"\n  [{i+1}/{total_points}] {point_name} ({lat:.4f}, {lon:.4f})", end=' ', flush=True)

        df = fetch_single_point(lat, lon, start_date, end_date)
        if len(df) > 0:
            weather_data[point_name] = df
            print(f"-> {len(df)} satır ({df.index.min()} - {df.index.max()})")
        else:
            print("-> VERİ ALINAMADI!")

        # Rate limiting (Open-Meteo önerisi: saniyede max 10 istek)
        if i < total_points - 1:
            time.sleep(0.5)

    if save_cache and weather_data:
        save_weather_combined(weather_data)

    return weather_data


def save_weather_combined(weather_data: dict):
    """Tüm noktaların verilerini tek bir DataFrame'de birleştirip kaydeder."""
    print(f"\n[WeatherFetch] Veriler birleştiriliyor ve kaydediliyor...")

    combined_dfs = []
    for point_name, df in weather_data.items():
        cols = {col: f"{point_name}_{col}" for col in df.columns}
        renamed = df.rename(columns=cols)
        combined_dfs.append(renamed)

    if combined_dfs:
        full_weather = pd.concat(combined_dfs, axis=1)
        full_weather.sort_index(inplace=True)
        os.makedirs(os.path.dirname(WEATHER_CACHE), exist_ok=True)
        full_weather.to_parquet(WEATHER_CACHE, engine='pyarrow')
        print(f"  -> Kaydedildi: {WEATHER_CACHE}")
        print(f"  -> Boyut: {full_weather.shape}")

        # Kolon özeti
        print(f"  -> Değişken tipleri: {list(WEATHER_COLUMN_MAP.values())}")
        print(f"  -> Nokta sayısı: {len(weather_data)}")
        print(f"  -> Toplam kolon: {len(full_weather.columns)}")


def load_weather_cache() -> pd.DataFrame:
    """Önbellekten hava durumu verisini yükler."""
    if os.path.exists(WEATHER_CACHE):
        print(f"[WeatherFetch] Önbellekten yükleniyor: {WEATHER_CACHE}")
        df = pd.read_parquet(WEATHER_CACHE)
        print(f"  -> {df.shape[0]} satır, {df.shape[1]} kolon")
        return df
    else:
        print(f"[WeatherFetch] Önbellek bulunamadı: {WEATHER_CACHE}")
        return pd.DataFrame()


def add_weather_to_gdz(df_target: pd.DataFrame) -> pd.DataFrame:
    """
    GDZ tüketim verisine hava durumu verisini ekler.
    - 19 nokta -> İzmir/Manisa province ortalamalarına çekilir (noise azaltma)
    """
    weather_df = load_weather_cache()
    if weather_df.empty:
        print("[WeatherFetch] Hava durumu verisi çekiliyor...")
        weather_dict = fetch_all_gdz_weather(
            start_date=str(df_target.index.min().date()),
            end_date=str(df_target.index.max().date()),
        )
        weather_df = load_weather_cache()
        if weather_df.empty:
            print("[WeatherFetch] HATA: Hava durumu verisi alınamadı!")
            return df_target

    # GDZ tüketim indexiyle birleştir
    df_out = df_target.join(weather_df, how='left')
    if len(weather_df.columns) > 0:
        missing_weather = df_out[weather_df.columns[0]].isnull().sum()
        print(f"[WeatherFetch] Birleştirme sonrası eksik hava durumu: {missing_weather} / {len(df_out)}")

    # 19 tekil nokta -> province ortalamaları (noise azaltma)
    df_out = _aggregate_weather_by_province(df_out)

    return df_out


def _aggregate_weather_by_province(df: pd.DataFrame) -> pd.DataFrame:
    """
    19 nokta × 9 variable → province bazında ortalama (IZMIR, MANISA).
    - cloud_actual: %
    - GHI_W_m2: W/m²
    - weather_code: mod (en sık kod)
    - Diğer tüm variable'lar: mean
    Orijinal tekil kolonlar düşülür.
    """
    print("[WeatherFetch] 19 nokta -> province ortalamalarına indirgeniyor...")

    PROVINCES = ['IZMIR', 'MANISA']
    AGG_VARS = ['temp_actual', 'app_temp_actual', 'precip_actual',
                'cloud_actual', 'GHI_W_m2', 'humidity_actual',
                'wind_speed_actual', 'wind_gusts_actual']

    cols_before = df.shape[1]
    station_cols = [c for c in df.columns if any(p in c for p in PROVINCES)]
    original_count = len(station_cols)

    aggregated = {}
    for province in PROVINCES:
        for var in AGG_VARS:
            matching = [c for c in station_cols if c.startswith(province) and c.endswith(var)]
            if len(matching) > 0:
                col_name = f'{province}_{var}'
                aggregated[col_name] = df[matching].mean(axis=1)

        # weather_code -> mod
        wc_matching = [c for c in station_cols if c.startswith(province) and c.endswith('weather_code')]
        if len(wc_matching) > 0:
            col_name = f'{province}_weather_code'
            df_wc = df[wc_matching]
            aggregated[col_name] = df_wc.mode(axis=1)[0] if len(wc_matching) > 0 else df_wc.iloc[:, 0]

    # Aggregated kolonları ekle
    for col_name, values in aggregated.items():
        df[col_name] = values

    # Orijinal station kolonlarını düş
    drop_targets = [c for c in station_cols if not any(
        c == f'{p}_{v}' for p in PROVINCES for v in AGG_VARS + ['weather_code']
    )]
    if drop_targets:
        df.drop(columns=drop_targets, inplace=True)

    # GDZ geneli ortalamalar
    for var in AGG_VARS:
        prov_cols = [f'{p}_{var}' for p in PROVINCES if f'{p}_{var}' in df.columns]
        if len(prov_cols) > 0:
            df[f'GDZ_Mean_{var}'] = df[prov_cols].mean(axis=1)

    cols_after = df.shape[1]
    removed = original_count - (cols_after - (cols_before - original_count))
    print(f"[WeatherFetch] {original_count} raw -> {len(aggregated)} agg kolon ({removed} raw düşüldü)")
    print(f"[WeatherFetch] Final weather kolonları: {list(aggregated.keys())[:5]}... ({len(aggregated)} adet)")

    return df


# ============================================================================
# CLI
# ============================================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GDZ Hava Durumu Verisi Çekme')
    parser.add_argument('--start', default='2018-01-01', help='Başlangıç tarihi')
    parser.add_argument('--end', default='2026-06-30', help='Bitiş tarihi')
    args = parser.parse_args()

    print("=" * 70)
    print("GDZ ELEKTRİK - HAVA DURUMU VERİSİ ÇEKME (Open-Meteo Archive)")
    print("=" * 70)
    weather = fetch_all_gdz_weather(start_date=args.start, end_date=args.end)
    print(f"\nTamamlandı: {len(weather)} nokta başarıyla çekildi.")

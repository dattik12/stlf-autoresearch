# -*- coding: utf-8 -*-
"""
GDZ Talep Tahmini - Veri Hazırlama Pipeline (v1)
=================================================
ADM p0_updated projesi referans alınarak GDZ için uyarlanmıştır.

Pipeline adımları:
  1. Ham GDZ verisini yükle (xlsx)
  2. Datetime index oluştur, saat=0 -> 24 düzeltmesi
  3. Takvim özelliklerini ekle (calendar_features)
  4. Havadurumu verisini ekle (weather_fetch - opsiyonel)
  5. Lag özellikleri
  6. Rolling istatistikler
  7. Sıcaklık türevli özellikler
  8. A-family features (momentum, volatility, ratio)
  9. GHI/Solar proxy
  10. Eksik veri temizliği ve warmup-period
"""

import pandas as pd
import numpy as np
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = current_dir
sys.path.insert(0, project_root)

from config import (
    RAW_INPUT_PATH,
    RAW_TARGET_COL,
    RAW_DATE_COL,
    OUTPUT_DIR,
    PARQUET_CACHE,
    WARMUP_PERIOD,
    TEST_SIZE,
    DATA_START_DATE,
    DATA_END_DATE,
    COLS_TO_DROP,
    ENABLE_A1_FEATURES,
    ENABLE_A2_FEATURES,
    ENABLE_A3_FEATURES,
    ENABLE_THERMAL_FEATURES,
)


class GDZDataPreparator:
    """GDZ talep tahmini için veri hazırlama sınıfı."""

    def __init__(self, add_weather: bool = False):
        self.add_weather = add_weather
        self.df = None
        self.target_col = RAW_TARGET_COL

    def load_raw(self) -> pd.DataFrame:
        """Ham GDZ verisini yükler."""
        print("[DataPrep] Ham veri yükleniyor...")

        df = pd.read_excel(RAW_INPUT_PATH, engine='openpyxl')
        df.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')

        # Kolon isimlerini standardize et
        df.rename(columns={
            'Tarih': 'Datetime',
            'GDZ- Dağıtılan Enerji (MWh)': self.target_col
        }, inplace=True)

        df['Datetime'] = pd.to_datetime(df['Datetime'])

        # Zaman indeksi oluştur
        # Excel'de Saat alanı yok - Datetime'tan çekiyoruz
        df.set_index('Datetime', inplace=True)
        df.sort_index(inplace=True)

        # Excel floating-point precision hatası: 10:59:59.999 -> 11:00:00 düzeltmesi
        df.index = df.index.round('h')
        # Round sonrası duplicate olursa ortalamasını al
        df = df.groupby(level=0).mean()

        print(f"  -> {len(df)} satır yüklendi")
        print(f"  -> Tarih aralığı: {df.index.min()} - {df.index.max()}")
        print(f"  -> Hedef kolon: {self.target_col}")

        # Eksik timestamp kontrolü
        full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='h')
        missing = len(full_range) - len(df)
        if missing > 0:
            print(f"  -> UYARI: {missing} eksik timestamp var. Reindex yapılıyor...")
            df = df.reindex(full_range)
        else:
            print(f"  -> Tam seri, eksik timestamp yok.")

        self.df = df
        return df

    def add_calendar_features(self):
        """Takvim özelliklerini ekler."""
        from calendar_features import add_calendar_features
        self.df = add_calendar_features(self.df)
        return self.df

    def add_weather_features(self):
        """Hava durumu verisini ekler."""
        if not self.add_weather:
            print("[DataPrep] Hava durumu atlanıyor (add_weather=False).")
            return self.df

        from weather_fetch import add_weather_to_gdz
        self.df = add_weather_to_gdz(self.df)
        return self.df

    def add_lag_features(self):
        """Tüketim lag (gecikme) özelliklerini ekler."""
        print("[DataPrep] Lag özellikleri ekleniyor...")
        target = self.target_col

        # Ana lag'ler
        lag_hours = {
            f'{target}_Lag1h': 1,
            f'{target}_Lag2h': 2,
            f'{target}_Lag3h': 3,
            f'{target}_Lag6h': 6,
            f'{target}_Lag12h': 12,
            f'{target}_Lag24h': 24,
            f'{target}_Lag25h': 25,
            f'{target}_Lag26h': 26,
            f'{target}_Lag27h': 27,
            f'{target}_Lag48h': 48,
            f'{target}_Lag72h': 72,
            f'{target}_Lag168h': 168,
            f'{target}_Lag336h': 336,
            f'{target}_Lag504h': 504,
        }

        for col_name, lag in lag_hours.items():
            self.df[col_name] = self.df[target].shift(lag)

        # Last_Workday_Lag (Pazartesi için Cuma, Pazar için Cuma)
        dow = self.df.index.dayofweek
        lwd = self.df[target].shift(24).copy()
        monday_mask = dow == 0
        sunday_mask = dow == 6
        lwd.loc[monday_mask] = self.df[target].shift(72).loc[monday_mask]
        lwd.loc[sunday_mask] = self.df[target].shift(48).loc[sunday_mask]
        self.df['Last_Workday_Lag'] = lwd

        # Mean_Last_3_Days_Same_Hour
        self.df['Mean_Last_3_Days_Same_Hour'] = (
            self.df[target].shift(24) +
            self.df[target].shift(48) +
            self.df[target].shift(72)
        ) / 3

        n_lags = len(lag_hours) + 2
        print(f"  -> {n_lags} lag özelliği eklendi (L1h-L504h + LastWorkday + Mean3D)")

        return self.df

    def add_rolling_features(self):
        """Rolling (kayan) istatistik özelliklerini ekler."""
        print("[DataPrep] Rolling özellikler ekleniyor...")
        target = self.target_col

        # Kısa dönem rolling
        self.df['Rolling_Mean_3h'] = self.df[target].shift(1).rolling(window=3, min_periods=1).mean()
        self.df['Rolling_Std_3h'] = self.df[target].shift(1).rolling(window=3, min_periods=1).std()
        self.df['Rolling_Min_3h'] = self.df[target].shift(1).rolling(window=3, min_periods=1).min()
        self.df['Rolling_Max_3h'] = self.df[target].shift(1).rolling(window=3, min_periods=1).max()

        # Orta dönem
        self.df['Rolling_Mean_24h'] = self.df[target].shift(1).rolling(window=24, min_periods=6).mean()
        self.df['Rolling_Std_24h'] = self.df[target].shift(1).rolling(window=24, min_periods=6).std()

        # Uzun dönem
        self.df['Rolling_Mean_168h'] = self.df[target].shift(1).rolling(window=168, min_periods=24).mean()

        # T+1 tahmini için özel: Rolling_Mean_3h_Lag24h
        self.df['Rolling_Mean_3h_Lag24h'] = (
            self.df[target].shift(24).rolling(window=3, min_periods=1).mean()
        )

        print("  -> 8 rolling özelliği eklendi")

        return self.df

    def add_temperature_derived_features(self):
        """Sıcaklık türevli özellikleri ekler (hava durumu varsa)."""
        from config import PROVINCE_WEATHER_MAP

        print("[DataPrep] Sıcaklık türevli özellikler kontrol ediliyor...")

        available_means = [col for name, col in PROVINCE_WEATHER_MAP.items()
                          if col in self.df.columns]

        if not available_means:
            print("  -> Hava durumu sütunları bulunamadı, sıcaklık özellikleri atlanıyor.")
            return self.df

        BASE_TEMP_COL = available_means[0]
        print(f"  -> Baz sıcaklık sütunu: {BASE_TEMP_COL}")

        T = self.df[BASE_TEMP_COL]

        # Temel sıcaklık özellikleri
        self.df['Temp_Squared_18'] = (T - 18) ** 2

        for lag in [3, 6, 12]:
            self.df[f'Temp_Lag{lag}h'] = T.shift(lag)

        self.df['Temp_Diff_24h'] = T - T.shift(24)
        self.df['Temp_Diff_3h'] = T.diff(3)

        # HDD ve CDD (Isıtma/Soğutma Gün-Derece)
        self.df['HDD_Heating_Stress'] = np.maximum(0, 16 - T)
        self.df['CDD_Cooling_Stress'] = np.maximum(0, T - 24)
        self.df['Extreme_Heat_Impact'] = self.df['CDD_Cooling_Stress'] ** 2
        self.df['Extreme_Cold_Impact'] = self.df['HDD_Heating_Stress'] ** 2

        print("  -> Sıcaklık türevli özellikler eklendi (HDD, CDD, delta, squared)")

        # İleri termal özellikler (konfigürasyona bağlı)
        if ENABLE_THERMAL_FEATURES:
            from thermal_features import add_thermal_features
            self.df = add_thermal_features(self.df, config_override={
                'base_col': BASE_TEMP_COL,
                'hdd_col': 'HDD_Heating_Stress',
                'cdd_col': 'CDD_Cooling_Stress',
            })

        return self.df

    def add_a_family_features(self):
        """A1 (momentum), A2 (volatility), A3 (ratio) özellikleri."""
        print("[DataPrep] A-family features ekleniyor...")
        target = self.target_col
        lag24 = f'{target}_Lag24h'
        lag48 = self.df[target].shift(48)
        lag72 = self.df[target].shift(72)

        if ENABLE_A1_FEATURES:
            self.df['Load_Chg_24h'] = self.df[target].shift(24) - self.df[target].shift(48)
            self.df['Load_Chg_168h'] = self.df[target].shift(24) - self.df[target].shift(168)
            if 'Mean_Last_3_Days_Same_Hour' in self.df.columns:
                self.df['Load_Dev_3d'] = self.df[target].shift(24) - self.df['Mean_Last_3_Days_Same_Hour']
            print("  -> A1 (momentum) eklendi")

        if ENABLE_A2_FEATURES:
            l48 = self.df[target].shift(48)
            l72 = self.df[target].shift(72)
            l96 = self.df[target].shift(96)
            self.df['Load_Vol_3d'] = pd.concat([l48, l72, l96], axis=1).std(axis=1)
            self.df['Load_Range_3d'] = (
                pd.concat([l48, l72, l96], axis=1).max(axis=1) -
                pd.concat([l48, l72, l96], axis=1).min(axis=1)
            )
            lags_1w = [self.df[target].shift(h) for h in [48, 72, 96, 120, 144, 168, 192]]
            self.df['Load_Vol_1w'] = pd.concat(lags_1w, axis=1).std(axis=1)
            print("  -> A2 (volatility) eklendi")

        if ENABLE_A3_FEATURES:
            eps = 1.0
            if 'Mean_Last_3_Days_Same_Hour' in self.df.columns:
                self.df['Load_Ratio_3d'] = self.df[target].shift(24) / (self.df['Mean_Last_3_Days_Same_Hour'] + eps)
            self.df['Load_Ratio_168h'] = self.df[target].shift(24) / (self.df[target].shift(168) + eps)
            if 'Last_Workday_Lag' in self.df.columns:
                self.df['Load_Ratio_Workday'] = self.df[target].shift(24) / (self.df['Last_Workday_Lag'] + eps)
            print("  -> A3 (ratio) eklendi")

        return self.df

    def add_solar_features(self):
        """Solar/GHI türevli özellikleri ekler."""
        print("[DataPrep] Solar özellikler kontrol ediliyor...")

        ghi_cols = [c for c in self.df.columns if 'GHI_W_m2' in c]
        if ghi_cols:
            self.df['GHI_GDZ_Weighted'] = self.df[ghi_cols].mean(axis=1)

            cloud_cols = [c for c in self.df.columns if 'cloud_actual' in c]
            if cloud_cols:
                cloud_mean = self.df[cloud_cols].mean(axis=1)
                self.df['Solar_Shaving_Proxy'] = self.df['GHI_GDZ_Weighted'] * (1.0 - (cloud_mean / 100.0))
                print("  -> GHI_GDZ_Weighted + Solar_Shaving_Proxy eklendi")
            else:
                print("  -> GHI_GDZ_Weighted eklendi (cloud_actual yok)")
        else:
            print("  -> GHI sütunu bulunamadı, solar özellikler atlanıyor.")

        return self.df

    def add_interaction_features(self):
        """Etkileşim özellikleri (saat x mevsim, saat x haftaiçi vb.)."""
        print("[DataPrep] Etkileşim özellikleri ekleniyor...")

        # Saat x Haftasonu
        self.df['Hour_x_Weekend'] = self.df['Hour'] * self.df['Is_Weekend']

        # Saat x Mevsim (Month kullanarak yaklaşık)
        self.df['Hour_x_Month'] = self.df['Hour'] * self.df['Month']

        # Haftanın günü x Saat
        self.df['Weekday_x_Hour'] = self.df['Weekday'] * self.df['Hour']

        # Mevsim flagleri (one-hot benzeri)
        self.df['Is_Summer'] = (self.df['Month'].isin([6, 7, 8, 9])).astype(int)
        self.df['Is_Winter'] = (self.df['Month'].isin([12, 1, 2])).astype(int)

        print("  -> 6 etkileşim özelliği eklendi")

        return self.df

    def final_cleanup(self):
        """Son temizlik: drop, warmup, eksik veri."""
        print("[DataPrep] Son temizlik yapılıyor...")

        # Konfigürasyondan gelen gereksiz sütunları at
        if COLS_TO_DROP:
            existing_drop = [c for c in COLS_TO_DROP if c in self.df.columns]
            if existing_drop:
                self.df.drop(columns=existing_drop, inplace=True)
                print(f"  -> {len(existing_drop)} sütun silindi (config COLS_TO_DROP)")

        # Warmup period (lag'lerin NaN olduğu başlangıç)
        if WARMUP_PERIOD > 0:
            print(f"  -> Warmup period atılıyor ({WARMUP_PERIOD} satır)...")
            self.df = self.df.iloc[WARMUP_PERIOD:]

        # Kalan NaN'leri temizle
        before = len(self.df)
        self.df.dropna(inplace=True)
        after = len(self.df)
        print(f"  -> NaN temizliği: {before - after} satır atıldı ({after} kaldı)")

        # Binary sütunları int yap
        for col in self.df.columns:
            if col.startswith('Is_') or col in [
                'weekday_after_bayram', 'is_religional_holiday',
                'before_yilbasi', 'weekday_after_yilbasi',
                'Secim_Gunu', 'Milli_Bayram', 'Yilbasi',
            ]:
                if col in self.df.columns:
                    self.df[col] = self.df[col].astype(int)

        print(f"  -> Final shape: {self.df.shape}")
        return self.df

    def run_full_pipeline(self) -> pd.DataFrame:
        """Tüm veri hazırlama pipeline'ını çalıştırır."""
        print("=" * 70)
        print("GDZ VERİ HAZIRLAMA PIPELINE")
        print("=" * 70)

        self.load_raw()
        self.add_calendar_features()
        self.add_weather_features()
        self.add_lag_features()
        self.add_rolling_features()
        self.add_temperature_derived_features()
        self.add_a_family_features()
        self.add_solar_features()
        self.add_interaction_features()
        self.final_cleanup()

        return self.df

    def save(self, path: str = None):
        """Hazırlanan veriyi parquet olarak kaydeder."""
        if path is None:
            path = PARQUET_CACHE
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.df.to_parquet(path, engine='pyarrow')
        print(f"[DataPrep] Veri kaydedildi: {path} ({self.df.shape})")
        return path

    def summary(self):
        """Veri seti özeti."""
        print("\n" + "=" * 70)
        print("HAZIRLANAN VERİ SETİ ÖZETİ")
        print("=" * 70)
        print(f"  Shape: {self.df.shape}")
        print(f"  Index: {self.df.index.min()} -> {self.df.index.max()}")
        print(f"  Hedef: {self.target_col}")
        print(f"  Kolonlar ({len(self.df.columns)}):")

        # Kolonları gruplandırarak göster
        col_groups = {
            'Zaman': ['Year', 'Month', 'Day', 'Hour', 'Weekday', 'Week', 'Day_of_Year'],
            'Tatil': ['Is_Ramadan', 'Is_Sahur', 'Ramazan_Bayram', 'Kurban_Bayram',
                      'Milli_Bayram', 'Yilbasi', 'Secim_Gunu', 'is_religional_holiday',
                      'weekday_after_bayram', 'before_yilbasi', 'weekday_after_yilbasi'],
            'Okul': ['Is_Semester', 'Is_Summer_Break'],
            'Cyclic': ['Saat_Sin', 'Saat_Cos', 'Gun_Sin', 'Gun_Cos',
                       'Ay_Sin', 'Ay_Cos', 'Haftanin_gunu_Sin', 'Haftanin_gunu_Cos',
                       'Yil_Sin', 'Yil_Cos'],
            'Lag': [c for c in self.df.columns if '_Lag' in c and c.startswith(self.target_col)],
            'Rolling': [c for c in self.df.columns if c.startswith('Rolling_')],
            'A_Family': [c for c in self.df.columns if c.startswith('Load_')],
            'Temp': [c for c in self.df.columns if 'Temp_' in c or 'HDD' in c or 'CDD' in c],
            'Solar': [c for c in self.df.columns if 'GHI' in c or 'Solar' in c],
            'Weather': [c for c in self.df.columns if any(p in c for p in ['app_temp', 'precip', 'cloud', 'humidity', 'wind', 'weather_code', 'sunshine'])],
        }

        for group, keywords in col_groups.items():
            cols_in_group = [c for c in self.df.columns if c in keywords]
            if cols_in_group:
                print(f"\n  [{group}] ({len(cols_in_group)}):")
                for c in cols_in_group[:10]:
                    non_null = self.df[c].notna().sum()
                    print(f"    - {c}")
                if len(cols_in_group) > 10:
                    print(f"    ... ve {len(cols_in_group) - 10} tane daha")

        # Target istatistikleri
        print(f"\n  --- Target ---")
        print(f"    Mean: {self.df[self.target_col].mean():.2f} MWh")
        print(f"    Std:  {self.df[self.target_col].std():.2f} MWh")
        print(f"    Min:  {self.df[self.target_col].min():.2f} MWh")
        print(f"    Max:  {self.df[self.target_col].max():.2f} MWh")


# ============================================================================
# CLI
# ============================================================================
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GDZ Veri Hazırlama')
    parser.add_argument('--weather', action='store_true', help='Hava durumu verisi ekle')
    parser.add_argument('--save', action='store_true', default=True, help='Parquet kaydet')
    parser.add_argument('--no-save', dest='save', action='store_false', help='Kaydetme')
    args = parser.parse_args()

    prep = GDZDataPreparator(add_weather=args.weather)
    df = prep.run_full_pipeline()
    prep.summary()

    if args.save:
        prep.save()

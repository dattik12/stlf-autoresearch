# -*- coding: utf-8 -*-
"""
GDZ Talep Tahmini - Termal Özellikler
======================================
ADM projesinden uyarlanmıştır.
Termal adaptasyon, nem etkileşimi ve rüzgar soğutma bastırma feature'ları.

Grup A — Termal Adaptasyon (app_temp bazlı)
Grup B — Nem Etkileşimi (RH kolonu varsa)
Grup C — Rüzgar Soğutma Bastırma (wind_speed kolonu varsa)
"""

import numpy as np
import pandas as pd


def _streak(binary: pd.Series) -> pd.Series:
    groups = (~binary).cumsum()
    return (binary.groupby(groups).cumsum() * binary).astype(int)


def _daily_to_hourly(daily_series: pd.Series, hourly_index: pd.DatetimeIndex) -> pd.Series:
    return hourly_index.floor("D").map(daily_series)


def _add_group_a(df, base_col, hdd_col, cdd_col, cfg):
    """Termal adaptasyon feature'ları."""
    added = []

    if base_col not in df.columns:
        print(f"[ThermalFeatures-A] UYARI: {base_col} bulunamadi, Grup A atlanıyor.")
        return df, added

    T = df[base_col]
    HDD = df[cdd_col] if hdd_col in df.columns else None
    CDD = df[cdd_col] if cdd_col in df.columns else None

    # A1: 30 günlük sıcaklık anomalisi
    rolling_mean_30d = T.shift(1).rolling(window=30 * 24, min_periods=168).mean()
    df["Temp_Anomaly_30d"] = T - rolling_mean_30d
    added.append("Temp_Anomaly_30d")

    # A2 & A3: Kümülatif CDD/HDD son 72 saat
    if CDD is not None:
        df["CDD_72h_Cum"] = CDD.shift(1).rolling(window=72, min_periods=24).sum()
        added.append("CDD_72h_Cum")
    if HDD is not None:
        df["HDD_72h_Cum"] = HDD.shift(1).rolling(window=72, min_periods=24).sum()
        added.append("HDD_72h_Cum")

    # A4: Art arda sıcak/soğuk gün sayısı
    if CDD is not None:
        daily_cdd = CDD.resample("D").sum()
        hot_flag = (daily_cdd.shift(1) > cfg.CDD_STREAK_THRESHOLD)
        streak_hot = _streak(hot_flag)
        df["Consecutive_Hot_Days"] = _daily_to_hourly(streak_hot, df.index)
        added.append("Consecutive_Hot_Days")

    if HDD is not None:
        daily_hdd = HDD.resample("D").sum()
        cold_flag = (daily_hdd.shift(1) > cfg.HDD_STREAK_THRESHOLD)
        streak_cold = _streak(cold_flag)
        df["Consecutive_Cold_Days"] = _daily_to_hourly(streak_cold, df.index)
        added.append("Consecutive_Cold_Days")

    # A5: Sezonal başlangıç dummy (ilk CDD>5 gününden sonraki 7 gün)
    if CDD is not None:
        daily_cdd_shifted = CDD.resample("D").sum().shift(1)
        onset_flag = pd.Series(0, index=daily_cdd_shifted.index, dtype="int8")
        years = daily_cdd_shifted.index.year.unique()
        for year in years:
            year_series = daily_cdd_shifted[daily_cdd_shifted.index.year == year]
            hot_days = year_series[year_series > cfg.CDD_STREAK_THRESHOLD]
            if len(hot_days) > 0:
                onset_date = hot_days.index[0]
                window = pd.date_range(onset_date, periods=7, freq="D")
                mask = onset_flag.index.isin(window)
                onset_flag.loc[mask] = 1
        df["Season_Onset_Cooling"] = _daily_to_hourly(onset_flag, df.index).fillna(0).astype("int8")
        added.append("Season_Onset_Cooling")

    # A6: Tropikal gece flag
    night_mask = df.index.hour <= 6
    if base_col in df.columns:
        night_min_daily = df.loc[night_mask, base_col].resample("D").min()
        night_min_yesterday = night_min_daily.shift(1)
        tropical = (night_min_yesterday > cfg.TROPICAL_NIGHT_THRESHOLD).astype("int8")
        df["Tropical_Night"] = _daily_to_hourly(tropical, df.index).fillna(0).astype("int8")
        added.append("Tropical_Night")

    # A7: Günlük sıcaklık genliği
    daily_max = T.resample("D").max().shift(1)
    daily_min = T.resample("D").min().shift(1)
    daily_range = daily_max - daily_min
    df["Daily_Temp_Range"] = _daily_to_hourly(daily_range, df.index)
    added.append("Daily_Temp_Range")

    return df, added


def _add_group_b(df, base_col, cdd_col, cfg):
    """Nem etkileşim feature'ları."""
    added = []
    T = df.get(base_col)
    CDD = df.get(cdd_col)

    rh_candidates = ["humidity_actual", "RH", "Humidity", "relative_humidity"]
    cloud_cols = [c for c in df.columns if c.endswith("_cloud_actual")]
    cloud_mean = df[cloud_cols].mean(axis=1) if cloud_cols else None

    # Nem kolonu ara
    rh_col = None
    for cand in rh_candidates:
        matching = [c for c in df.columns if cand.lower() in c.lower()]
        if matching:
            rh_col = matching[0]
            break

    has_rh = rh_col is not None

    if has_rh:
        RH = df[rh_col]
        df["Dew_Point"] = T - ((100 - RH) / 5.0)
        added.append("Dew_Point")

        Tarr, RHarr = T.values, RH.values
        wb = (
            Tarr * np.arctan(0.151977 * (RHarr + 8.313659) ** 0.5)
            + np.arctan(Tarr + RHarr)
            - np.arctan(RHarr - 1.676331)
            + 0.00391838 * RHarr ** 1.5 * np.arctan(0.023101 * RHarr)
            - 4.686035
        )
        df["Wet_Bulb_Temp"] = pd.Series(wb, index=df.index)
        added.append("Wet_Bulb_Temp")

        if CDD is not None:
            df["CDD_x_Humidity"] = CDD * RH
            df["CDD_x_DewPoint"] = CDD * df["Dew_Point"]
            added.extend(["CDD_x_Humidity", "CDD_x_DewPoint"])

        df["High_Humidity_Hot"] = (
            (RH > cfg.HIGH_HUMIDITY_THRESHOLD) & (T > cfg.HOT_THRESHOLD)
        ).astype("int8")
        added.append("High_Humidity_Hot")
    else:
        if cloud_mean is not None and T is not None:
            df["Cloud_x_Temp"] = cloud_mean * T
            added.append("Cloud_x_Temp")
            if CDD is not None:
                df["CDD_x_Cloud"] = CDD * cloud_mean
                added.append("CDD_x_Cloud")
            df["Overcast_Hot"] = (
                (cloud_mean > 70) & (T > cfg.HOT_THRESHOLD)
            ).astype("int8")
            added.append("Overcast_Hot")

        if T is not None and CDD is not None:
            for ghi_col in ["GHI_GDZ_Weighted", "GHI_W_m2"]:
                ghi_matches = [c for c in df.columns if ghi_col in c]
                if ghi_matches:
                    ghi_norm = df[ghi_matches[0]].clip(0, 1000) / 1000.0
                    df["CDD_x_LowGHI"] = CDD * (1.0 - ghi_norm)
                    added.append("CDD_x_LowGHI")
                    break

    return df, added


def _add_group_c(df, cdd_col, cfg):
    """Rüzgar soğutma bastırma feature'ları."""
    added = []

    wind_candidates = ["wind_speed_actual", "wind_speed", "WindSpeed", "wind_speed_10m"]
    wind_col = None
    for cand in wind_candidates:
        matching = [c for c in df.columns if cand.lower() in c.lower()]
        if matching:
            wind_col = matching[0]
            break

    if wind_col is None:
        print("[ThermalFeatures-C] wind_speed kolonu bulunamadi - Grup C atlandi.")
        return df, added

    W = df[wind_col]
    T_cols = [c for c in df.columns if c.endswith('app_temp_actual') and ('IZMIR' in c or 'MANISA' in c)]
    T = df[T_cols[0]] if T_cols else None
    CDD = df.get(cdd_col)

    if CDD is not None:
        df["Wind_x_CDD"] = W * CDD
        added.append("Wind_x_CDD")

    if T is not None:
        df["Still_Hot_Air"] = (
            (T > cfg.HOT_THRESHOLD) & (W < cfg.WIND_STILL_THRESHOLD)
        ).astype("int8")
        added.append("Still_Hot_Air")

    df["Wind_Lag3h"] = W.shift(3)
    df["Wind_Lag24h"] = W.shift(24)
    added.extend(["Wind_Lag3h", "Wind_Lag24h"])

    return df, added


def add_thermal_features(df, config_override=None):
    """Ana termal feature engineering fonksiyonu."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config as cfg_module

    if not getattr(cfg_module, "ENABLE_THERMAL_FEATURES", False):
        return df

    print("[ThermalFeatures] Feature engineering başlıyor...")

    if config_override:
        base_col = config_override.get('base_col', 'IZMIR_app_temp_actual')
        hdd_col = config_override.get('hdd_col', 'HDD_Heating_Stress')
        cdd_col = config_override.get('cdd_col', 'CDD_Cooling_Stress')
    else:
        base_col = "IZMIR_app_temp_actual"
        hdd_col = "HDD_Heating_Stress"
        cdd_col = "CDD_Cooling_Stress"

    total_added = []

    if getattr(cfg_module, "ENABLE_THERMAL_ADAPTATION", True):
        df, feats = _add_group_a(df, base_col, hdd_col, cdd_col, cfg_module)
        total_added.extend(feats)
        print(f"[ThermalFeatures-A] {len(feats)} özellik eklendi: {feats}")

    if getattr(cfg_module, "ENABLE_HUMIDITY_FEATURES", True):
        df, feats = _add_group_b(df, base_col, cdd_col, cfg_module)
        total_added.extend(feats)
        print(f"[ThermalFeatures-B] {len(feats)} özellik eklendi: {feats}")

    if getattr(cfg_module, "ENABLE_WIND_INTERACTION", True):
        df, feats = _add_group_c(df, cdd_col, cfg_module)
        total_added.extend(feats)
        if feats:
            print(f"[ThermalFeatures-C] {len(feats)} özellik eklendi: {feats}")

    print(f"[ThermalFeatures] Toplam {len(total_added)} yeni özellik eklendi.")
    return df

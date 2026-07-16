# -*- coding: utf-8 -*-
"""
GDZ -> Chronos-2 predict_df formatı için kovaryat panel bridg'i.
ADM'nin chronos_bridge.py'sinden uyarlanmıştır.
"""

import numpy as np
import pandas as pd
from datetime import timedelta
from typing import Optional

CHRONOS_SERIES_ID = "GDZ"

# Kovaryat listeleri
PAST_ONLY = ["y_Lag24h", "Mean_Last_3Days_Same_Hour"]

FUTURE_KNOWN = [
    "hour_of_day", "day_of_week",
    "sin_hour", "cos_hour",
    "is_sunset_flag",
    "Temp_Avg", "HDD_Stress", "CDD_Stress", "Temp_Diff_3h", "Temp_Diff_24h",
    "GHI",
    "days_until_next_holiday", "days_since_last_holiday",
    "holiday_type", "holiday_duration_remaining",
    "is_de_facto_bridge",
    "Is_Semester", "Is_Summer_Break",
    "Is_Sahur", "Is_Ramadan",
    "Ramazan_Bayram", "Kurban_Bayram",
    "Milli_Bayram", "Yilbasi", "Secim_Gunu",
    "weekday_after_bayram", "is_religional_holiday",
    "Cloud_Mean_GDZ",
    "is_t2_position",
]

ALL_COV_COLS = list(dict.fromkeys(PAST_ONLY + FUTURE_KNOWN))

# Yillik/haftalik covariate'lar (Faz 5.2 - context uzunlugu ile BIRLIKTE
# denenmesi gerekiyor, bkz. memory'deki invalidated not: bunlar TEK BASINA
# eklendiginde CHRONOS_CONTEXT_LENGTH=2048 (~85 gun) tam yillik dongu
# gostermedigi icin T2'yi kotulestirmisti - context_length=8760 ile
# eslestirilmis pilot icin flag arkasinda geri eklendi.
YEARLY_PAST_ONLY = ["y_Lag168h"]
YEARLY_FUTURE_KNOWN = ["month", "Yil_Sin", "Yil_Cos", "Day_of_Year", "sin_dow", "cos_dow"]


def get_cov_cols(add_yearly_covariates: bool = False) -> tuple[list, list, list]:
    past_only = list(PAST_ONLY) + (list(YEARLY_PAST_ONLY) if add_yearly_covariates else [])
    future_known = list(FUTURE_KNOWN) + (list(YEARLY_FUTURE_KNOWN) if add_yearly_covariates else [])
    all_cols = list(dict.fromkeys(past_only + future_known))
    return past_only, future_known, all_cols

_HOLIDAY_TYPE_MAP = {
    "normal": 0, "official_pre_1": 1, "official_day": 1, "official_post_1": 1,
    "religious_pre_2": 2, "religious_pre_1": 2,
    "religious_day_1": 3, "religious_day_2": 3, "religious_day_3": 3,
    "religious_post_1": 4, "religious_post_2_3": 4,
}


def _compute_holiday_distance(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    from calendar_features import build_holiday_calendar

    years = range(index.year.min() - 1, index.year.max() + 2)
    hcal = build_holiday_calendar(years=list(years))
    hard_dates = {
        d for d, m in hcal.items()
        if m["holiday_type"] in ("religious", "official", "bridge")
    }

    unique_dates = sorted({ts.date() for ts in index})
    date_to_until = {}
    date_to_since = {}

    for d in unique_dates:
        n = 0
        while n <= 365 and (d + timedelta(days=n)) not in hard_dates:
            n += 1
        date_to_until[d] = min(n, 365)
        s = 0
        while s <= 365 and (d - timedelta(days=s)) not in hard_dates:
            s += 1
        date_to_since[d] = min(s, 365)

    dates = [ts.date() for ts in index]
    days_until = np.array([date_to_until[d] for d in dates], dtype="float32")
    days_since = np.array([date_to_since[d] for d in dates], dtype="float32")
    return days_until, days_since


def _compute_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    from calendar_features import build_holiday_calendar, build_event_window_map

    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        return df

    years = range(idx.year.min() - 1, idx.year.max() + 2)
    event_map = build_event_window_map(years=list(years))

    HOLIDAY_BLOCK = {
        "religious_pre_2", "religious_pre_1",
        "religious_day_1", "religious_day_2", "religious_day_3",
        "official_pre_1", "official_day",
    }

    dates = [ts.date() for ts in idx]
    labels = [event_map.get(d, "normal") for d in dates]

    duration = np.zeros(len(df), dtype="float32")
    for i in range(len(df)):
        lbl = labels[i]
        if lbl in HOLIDAY_BLOCK:
            remaining = 0
            j = i
            while j + 24 < len(df) and idx[j + 24].hour == idx[j].hour:
                j += 24
                jlbl = event_map.get(idx[j].date(), "normal")
                if jlbl in HOLIDAY_BLOCK:
                    remaining += 1
                else:
                    break
            duration[i] = float(remaining + 1)

    htype = np.zeros(len(df), dtype="float32")
    for i in range(len(df)):
        htype[i] = float(_HOLIDAY_TYPE_MAP.get(labels[i], 0))

    is_t2 = np.zeros(len(df), dtype="float32")
    for i in range(len(df)):
        if i % 48 >= 24:
            is_t2[i] = 1.0

    out = df.copy()
    out["holiday_duration_remaining"] = duration
    out["holiday_type"] = htype
    out["is_t2_position"] = is_t2
    return out


def _pick_temp_series(df: pd.DataFrame) -> pd.Series:
    for c in ["IZMIR_app_temp_actual", "MANISA_app_temp_actual"]:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce").astype("float64")
    tcols = [c for c in df.columns if "app_temp_actual" in c]
    if tcols:
        return df[tcols].mean(axis=1).astype("float64")
    return pd.Series(20.0, index=df.index, dtype="float64")


def prepare_panel_for_chronos(df: pd.DataFrame, target_col: str = "GDZ_Dagitilan_Enerji_MWh",
                              add_yearly_covariates: bool = False) -> pd.DataFrame:
    """
    DataManager çıktısı (GDZ_PREPARED.parquet) üzerinde
    Chronos-2 için gerekli kovaryat sütunlarını üretir.

    add_yearly_covariates: Faz 5.2 pilotu - True ise YEARLY_* kolonlarini da
    hesaplar (bkz. get_cov_cols).
    """
    out = df.copy()
    out["y"] = pd.to_numeric(out[target_col], errors="coerce").astype("float32")

    # PAST_ONLY kovaryatlar
    out["y_Lag24h"] = out["y"].shift(24)
    if "Mean_Last_3_Days_Same_Hour" in out.columns:
        out["Mean_Last_3Days_Same_Hour"] = pd.to_numeric(
            out["Mean_Last_3_Days_Same_Hour"], errors="coerce"
        ).astype("float32")
    else:
        out["Mean_Last_3Days_Same_Hour"] = (
            (out["y"].shift(24) + out["y"].shift(48) + out["y"].shift(72)) / 3.0
        ).astype("float32")

    idx = out.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise TypeError("Panel DatetimeIndex bekleniyor.")

    out["hour_of_day"] = idx.hour.astype("float32")
    out["day_of_week"] = idx.dayofweek.astype("float32")
    out["sin_hour"] = np.sin(2 * np.pi * out["hour_of_day"] / 24.0).astype("float32")
    out["cos_hour"] = np.cos(2 * np.pi * out["hour_of_day"] / 24.0).astype("float32")
    out["is_sunset_flag"] = ((out["hour_of_day"] >= 15) & (out["hour_of_day"] <= 20)).astype("float32")
    out["is_weekend"] = (idx.dayofweek >= 5).astype("float32")

    # Binary flag'leri doldur
    binary_flags = [
        "Is_Sahur", "Is_Ramadan", "Ramazan_Bayram", "Kurban_Bayram",
        "Milli_Bayram", "Yilbasi", "Secim_Gunu",
        "weekday_after_bayram", "is_religional_holiday",
        "Is_Semester", "Is_Summer_Break",
    ]
    for c in binary_flags:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype("float32")
        else:
            out[c] = np.float32(0)

    # De facto bridge
    if "is_de_facto_bridge" not in out.columns:
        try:
            from calendar_features import build_event_window_map
            em = build_event_window_map()
            out["is_de_facto_bridge"] = np.array(
                [float(em.get(ts.date(), "normal") == "de_facto_bridge") for ts in idx],
                dtype="float32",
            )
        except:
            out["is_de_facto_bridge"] = np.float32(0)

    # Sıcaklık türevlileri
    temp = _pick_temp_series(out).ffill().bfill()
    out["Temp_Avg"] = temp.astype("float32")
    out["HDD_Stress"] = np.maximum(0.0, 16.0 - temp).astype("float32")
    out["CDD_Stress"] = np.maximum(0.0, temp - 24.0).astype("float32")
    out["Temp_Diff_3h"] = (temp - temp.shift(3)).fillna(0).astype("float32")
    out["Temp_Diff_24h"] = (temp - temp.shift(24)).fillna(0).astype("float32")

    if "HDD_Heating_Stress" in out.columns and "HDD_Stress" not in out.columns:
        out["HDD_Stress"] = pd.to_numeric(out["HDD_Heating_Stress"], errors="coerce").fillna(0).astype("float32")
    if "CDD_Cooling_Stress" in out.columns:
        out["CDD_Stress"] = pd.to_numeric(out["CDD_Cooling_Stress"], errors="coerce").fillna(0).astype("float32")

    # GHI
    ghi_cols = [c for c in out.columns if "GHI_W_m2" in c and c.startswith("GDZ_Mean") or c.startswith("IZMIR_")]
    if ghi_cols:
        out["GHI"] = pd.to_numeric(out[ghi_cols[0]], errors="coerce").fillna(0).astype("float32")
    elif "GHI_GDZ_Weighted" in out.columns:
        out["GHI"] = pd.to_numeric(out["GHI_GDZ_Weighted"], errors="coerce").fillna(0).astype("float32")
    else:
        out["GHI"] = np.float32(0)

    # Cloud
    if "Cloud_Mean_GDZ" in out.columns:
        out["Cloud_Mean_GDZ"] = pd.to_numeric(out["Cloud_Mean_GDZ"], errors="coerce").fillna(0).astype("float32")
    else:
        cloud_c = [c for c in out.columns if "cloud_actual" in c]
        out["Cloud_Mean_GDZ"] = out[cloud_c].mean(axis=1).fillna(0).astype("float32") if cloud_c else np.float32(0)

    # Tatil mesafeleri
    _days_until, _days_since = _compute_holiday_distance(out.index)
    out["days_until_next_holiday"] = _days_until.astype("float32")
    out["days_since_last_holiday"] = _days_since.astype("float32")

    out = _compute_holiday_features(out)

    if add_yearly_covariates:
        out["y_Lag168h"] = out["y"].shift(168)
        out["month"] = idx.month.astype("float32")
        out["sin_dow"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0).astype("float32")
        out["cos_dow"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0).astype("float32")
        for c in ("Yil_Sin", "Yil_Cos", "Day_of_Year"):
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float32") if c in out.columns else np.float32(0)

    out = out.fillna(0)

    return out


def panel_slice_to_predict_frames(
    panel: pd.DataFrame,
    train_positions: np.ndarray,
    test_positions: np.ndarray,
    context_length: int,
    add_yearly_covariates: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test split -> context_df + future_df for Chronos."""
    last_train_pos = int(train_positions[-1])
    ctx = panel.iloc[: last_train_pos + 1]
    if len(ctx) > context_length:
        ctx = ctx.iloc[-context_length:]
    fut = panel.iloc[test_positions]

    _, future_known, all_cols = get_cov_cols(add_yearly_covariates)
    ctx_df = _rows_to_context_df(ctx, all_cols)
    fut_df = _rows_to_future_df(fut, future_known)
    return ctx_df, fut_df


def slice_for_prediction(
    panel: pd.DataFrame,
    origin_idx: int,
    prediction_length: int = 48,
    context_length: int = 2048,
    add_yearly_covariates: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast origin'den context + future frame'leri keser."""
    ctx = panel.iloc[:origin_idx]
    if len(ctx) > context_length:
        ctx = ctx.iloc[-context_length:]
    fut = panel.iloc[origin_idx: origin_idx + prediction_length]

    _, future_known, all_cols = get_cov_cols(add_yearly_covariates)
    ctx_df = _rows_to_context_df(ctx, all_cols)
    fut_df = _rows_to_future_df(fut, future_known)
    return ctx_df, fut_df


def _rows_to_context_df(rows: pd.DataFrame, cov_cols: list = None) -> pd.DataFrame:
    ds = rows.index
    data = {
        "unique_id": CHRONOS_SERIES_ID,
        "ds": ds,
        "y": rows["y"].values.astype("float32"),
    }
    for c in (cov_cols if cov_cols is not None else ALL_COV_COLS):
        data[c] = rows[c].values.astype("float32") if c in rows.columns else np.zeros(len(rows), np.float32)
    return pd.DataFrame(data)


def _rows_to_future_df(rows: pd.DataFrame, cov_cols: list = None) -> pd.DataFrame:
    ds = rows.index
    data = {"unique_id": CHRONOS_SERIES_ID, "ds": ds}
    for c in (cov_cols if cov_cols is not None else FUTURE_KNOWN):
        data[c] = rows[c].values.astype("float32") if c in rows.columns else np.zeros(len(rows), np.float32)
    return pd.DataFrame(data)

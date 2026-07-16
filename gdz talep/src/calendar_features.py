# -*- coding: utf-8 -*-
"""
GDZ Talep Tahmini - Takvim Özellikleri
=======================================
Tatiller, Ramazan, özel günler, okul tatilleri, saat dilimi vb.
ADM projesindeki `holiday_calendar.py` ve `data_manager.py`'dan uyarlanmıştır.
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta
from typing import Any

# ============================================================================
# TATİL TAKVİMİ (2018-2026+)
# ============================================================================

OFFICIAL_RULES = [
    (1, 1, "Yilbasi"),
    (4, 23, "Ulusal_Egemenlik"),
    (5, 1, "Emek_ve_Dayanisma"),
    (5, 19, "Ataturk_Genclik_Spor"),
    (7, 15, "Demokrasi_Birlik_Gunu"),
    (8, 30, "Zafer_Bayrami"),
    (10, 29, "Cumhuriyet_Bayrami"),
    (12, 31, "Yilbasi_Eve"),
]

# Dini bayramlar (Ramazan + Kurban) - Diyanet takvimi
_RELIGIOUS_ROWS = [
    # Ramazan Bayramı
    (2018, 6, 14, 0), (2018, 6, 15, 1), (2018, 6, 16, 2), (2018, 6, 17, 3),
    (2019, 6, 3, 0), (2019, 6, 4, 1), (2019, 6, 5, 2), (2019, 6, 6, 3),
    (2020, 5, 23, 0), (2020, 5, 24, 1), (2020, 5, 25, 2), (2020, 5, 26, 3),
    (2021, 5, 12, 0), (2021, 5, 13, 1), (2021, 5, 14, 2), (2021, 5, 15, 3),
    (2022, 5, 1, 0), (2022, 5, 2, 1), (2022, 5, 3, 2), (2022, 5, 4, 3),
    (2023, 4, 20, 0), (2023, 4, 21, 1), (2023, 4, 22, 2), (2023, 4, 23, 3),
    (2024, 4, 9, 0), (2024, 4, 10, 1), (2024, 4, 11, 2), (2024, 4, 12, 3),
    (2025, 3, 29, 0), (2025, 3, 30, 1), (2025, 3, 31, 2), (2025, 4, 1, 3),
    (2026, 3, 19, 0), (2026, 3, 20, 1), (2026, 3, 21, 2), (2026, 3, 22, 3),
    # Kurban Bayramı
    (2018, 8, 20, 0), (2018, 8, 21, 1), (2018, 8, 22, 2), (2018, 8, 23, 3), (2018, 8, 24, 4),
    (2019, 8, 10, 0), (2019, 8, 11, 1), (2019, 8, 12, 2), (2019, 8, 13, 3), (2019, 8, 14, 4),
    (2020, 7, 30, 0), (2020, 7, 31, 1), (2020, 8, 1, 2), (2020, 8, 2, 3), (2020, 8, 3, 4),
    (2021, 7, 19, 0), (2021, 7, 20, 1), (2021, 7, 21, 2), (2021, 7, 22, 3), (2021, 7, 23, 4),
    (2022, 7, 8, 0), (2022, 7, 9, 1), (2022, 7, 10, 2), (2022, 7, 11, 3), (2022, 7, 12, 4),
    (2023, 6, 27, 0), (2023, 6, 28, 1), (2023, 6, 29, 2), (2023, 6, 30, 3), (2023, 7, 1, 4),
    (2024, 6, 15, 0), (2024, 6, 16, 1), (2024, 6, 17, 2), (2024, 6, 18, 3), (2024, 6, 19, 4),
    (2025, 6, 5, 0), (2025, 6, 6, 1), (2025, 6, 7, 2), (2025, 6, 8, 3), (2025, 6, 9, 4),
    (2026, 5, 26, 0), (2026, 5, 27, 1), (2026, 5, 28, 2), (2026, 5, 29, 3), (2026, 5, 30, 4),
]

# Ramazan dönemleri (sahur/iftar etkisi)
RAMADAN_PERIODS = [
    (2018, date(2018, 5, 16), date(2018, 6, 14)),
    (2019, date(2019, 5, 6),  date(2019, 6, 3)),
    (2020, date(2020, 4, 24), date(2020, 5, 23)),
    (2021, date(2021, 4, 13), date(2021, 5, 12)),
    (2022, date(2022, 4, 2),  date(2022, 5, 1)),
    (2023, date(2023, 3, 23), date(2023, 4, 20)),
    (2024, date(2024, 3, 11), date(2024, 4, 9)),
    (2025, date(2025, 3, 1),  date(2025, 3, 29)),
    (2026, date(2026, 2, 19), date(2026, 3, 19)),
]

# Köprü günleri
BRIDGE_DATES = {
    date(2019, 8, 9), date(2021, 7, 16), date(2022, 7, 7),
    date(2024, 4, 8), date(2025, 6, 4), date(2026, 5, 25),
}

# Seçim günleri
ELECTION_DATES = [
    date(2018, 6, 24),    # Cumhurbaşkanlığı ve Genel Seçim
    date(2019, 3, 31),    # Yerel Seçim
    date(2023, 5, 14),    # Cumhurbaşkanlığı ve Genel Seçim
    date(2023, 5, 28),    # Cumhurbaşkanlığı 2. Tur
    date(2024, 3, 31),    # Yerel Seçim
]

# --- Takvim oluşturma ---

def _official_for_year(y: int) -> list:
    out = []
    for m, d, name in OFFICIAL_RULES:
        try:
            out.append((date(y, m, d), name))
        except ValueError:
            pass
    return out


def build_holiday_calendar(years=None):
    """Tarih -> metadata dict"""
    if years is None:
        years = range(2018, 2028)
    years = set(years)
    cal = {}

    for y, m, d, hnum in _RELIGIOUS_ROWS:
        if y not in years:
            continue
        dd = date(y, m, d)
        root = "Ramazan_Bayram" if m in [3, 4, 5, 6] else "Kurban_Bayram"
        cal[dd] = {
            "holiday_type": "religious",
            "holiday_name": f"{root}_{hnum}" if hnum else f"{root}_Arife",
            "holiday_day_number": hnum,
            "category": root,
        }

    for y in years:
        for dd, name in _official_for_year(y):
            if dd not in cal:
                cal[dd] = {
                    "holiday_type": "official",
                    "holiday_name": name,
                    "holiday_day_number": 0,
                    "category": name,
                }

    for bd in BRIDGE_DATES:
        if bd.year not in years:
            continue
        if bd not in cal:
            cal[bd] = {
                "holiday_type": "bridge",
                "holiday_name": "Kopru_Gunu",
                "holiday_day_number": 0,
                "category": "bridge",
            }

    for y, s, e in RAMADAN_PERIODS:
        if y not in years:
            continue
        d = s
        day_i = 1
        while d <= e:
            if d not in cal:
                cal[d] = {
                    "holiday_type": "ramadan_period",
                    "holiday_name": "Ramazan_Gunu",
                    "holiday_day_number": day_i,
                    "category": "Ramazan",
                }
            d += timedelta(days=1)
            day_i += 1

    return cal


# ============================================================================
# FEATURE EKLEME FONKSİYONLARI
# ============================================================================

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    DataFrame'e tüm takvim özelliklerini ekler:
    - Time features (Year, Month, Day, Hour, Weekday, Week, Is_Weekend)
    - Cyclic encodings (sin/cos)
    - Holiday flags
    - Ramadan flags
    - School break flags
    - Election flags
    - Special day name
    """
    print("[CalendarFeatures] Takvim özellikleri ekleniyor...")

    # ---------------------------------------------------------------
    # 1. TEMEL ZAMANSAL ÖZELLİKLER
    # ---------------------------------------------------------------
    df['Year']    = df.index.year.astype(int)
    df['Month']   = df.index.month.astype(int)
    df['Day']     = df.index.day.astype(int)
    df['Hour']    = df.index.hour.astype(int)
    df['Weekday'] = df.index.dayofweek.astype(int)  # 0=Pzt, 6=Paz
    df['Week']    = df.index.isocalendar().week.astype(int)
    df['Is_Weekend'] = (df['Weekday'] >= 5).astype(int)
    df['Day_of_Year'] = df.index.dayofyear.astype(int)

    # ---------------------------------------------------------------
    # 2. CYCLIC ENCODINGS (Saat, Gün, Ay, Haftanın Günü)
    # ---------------------------------------------------------------
    df['Saat_Sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Saat_Cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    df['Gun_Sin']  = np.sin(2 * np.pi * df['Day'] / 31)
    df['Gun_Cos']  = np.cos(2 * np.pi * df['Day'] / 31)
    df['Ay_Sin']   = np.sin(2 * np.pi * df['Month'] / 12)
    df['Ay_Cos']   = np.cos(2 * np.pi * df['Month'] / 12)
    df['Haftanin_gunu_Sin'] = np.sin(2 * np.pi * df['Weekday'] / 7)
    df['Haftanin_gunu_Cos'] = np.cos(2 * np.pi * df['Weekday'] / 7)
    df['Yil_Sin'] = np.sin(2 * np.pi * df['Day_of_Year'] / 365.25)
    df['Yil_Cos'] = np.cos(2 * np.pi * df['Day_of_Year'] / 365.25)

    # ---------------------------------------------------------------
    # 3. TATİL TAKVİMİ
    # ---------------------------------------------------------------
    years = list(range(df.index.year.min() - 1, df.index.year.max() + 2))
    cal = build_holiday_calendar(years)
    dates = df.index.map(lambda ts: ts.date())

    # Her tarih için takvim metadata'sı
    cal_series = pd.Series([cal.get(d) for d in dates], index=df.index)

    # Dini bayram gün sayısı
    df['Ramazan_Bayram'] = 0
    df['Kurban_Bayram']  = 0
    df['Is_Ramadan'] = 0
    df['Is_Sahur'] = 0
    df['Milli_Bayram'] = 0
    df['Yilbasi'] = 0
    df['Secim_Gunu'] = 0
    df['OzelGun_Adi'] = 'Normal'

    for i, (ts, meta) in enumerate(cal_series.items()):
        if meta is None:
            continue
        tp = meta['holiday_type']
        cat = meta['category']

        if tp == 'religious':
            if cat == 'Ramazan_Bayram':
                day_num = meta['holiday_day_number']
                df.at[ts, 'Ramazan_Bayram'] = day_num
                df.at[ts, 'OzelGun_Adi'] = f'Ramazan_Bayram_Gun{day_num}'
            elif cat == 'Kurban_Bayram':
                day_num = meta['holiday_day_number']
                df.at[ts, 'Kurban_Bayram'] = day_num
                df.at[ts, 'OzelGun_Adi'] = f'Kurban_Bayram_Gun{day_num}'

        elif tp == 'official':
            df.at[ts, 'Milli_Bayram'] = 1
            name = meta['holiday_name']
            if name == 'Yilbasi':
                df.at[ts, 'Yilbasi'] = 1
                df.at[ts, 'OzelGun_Adi'] = 'Yilbasi'
            elif name == 'Yilbasi_Eve':
                df.at[ts, 'OzelGun_Adi'] = 'Yilbasi_Eve'
            else:
                df.at[ts, 'OzelGun_Adi'] = name

        elif tp == 'bridge':
            df.at[ts, 'OzelGun_Adi'] = 'Kopru_Gunu'

        elif tp == 'ramadan_period':
            df.at[ts, 'Is_Ramadan'] = 1
            hour = ts.hour
            if 3 <= hour <= 5:
                df.at[ts, 'Is_Sahur'] = 1

    # Yılbaşı akşamı ekleme (sabit tarih değil, takvime dayalı)
    for y in range(df['Year'].min(), df['Year'].max() + 1):
        try:
            eve_ts = pd.Timestamp(f'{y}-12-31')
            if eve_ts in df.index:
                df.loc[df.index.normalize() == eve_ts.normalize(), 'OzelGun_Adi'] = 'Yilbasi_Eve'
        except:
            pass

    # Seçim günleri
    for ed in ELECTION_DATES:
        mask = dates == ed
        if mask.any():
            df.loc[mask, 'Secim_Gunu'] = 1
            df.loc[mask, 'OzelGun_Adi'] = 'Secim_Gunu'

    # ---------------------------------------------------------------
    # 4. BAYRAM SONRASI İŞ GÜNÜ (weekday_after_bayram)
    # ---------------------------------------------------------------
    df['weekday_after_bayram'] = 0
    df['After_Bayram'] = 0.0

    for i in range(len(df)):
        ts = df.index[i]
        d = ts.normalize()
        # Dün bayram mıydı?
        yesterday = d - timedelta(days=1)
        yesterday_ts = ts - timedelta(days=1)
        yesterday_meta = cal.get(yesterday.date())

        if yesterday_meta and yesterday_meta['holiday_type'] == 'religious' \
                and yesterday_meta['holiday_day_number'] >= 1:
            if ts.dayofweek < 5:  # hafta içi
                df.iloc[i, df.columns.get_loc('weekday_after_bayram')] = 1
                # After_Bayram: bayram kaç gün sürmüş bilgisi
                holiday_days = yesterday_meta.get('holiday_day_number', 0)
                df.iloc[i, df.columns.get_loc('After_Bayram')] = float(holiday_days)

    # ---------------------------------------------------------------
    # 5. YILBAŞI ÖNCESİ/SONRASI İŞ GÜNÜ
    # ---------------------------------------------------------------
    df['before_yilbasi'] = 0
    df['weekday_after_yilbasi'] = 0

    for i in range(len(df)):
        ts = df.index[i]
        d = ts.normalize()
        # 31 Aralık mı? -> before_yilbasi
        if d.month == 12 and d.day == 31 and d.weekday() < 5:
            df.iloc[i, df.columns.get_loc('before_yilbasi')] = 1
        # 2 Ocak mı? (1 Ocak sonrası ilk iş günü)
        if d.month == 1 and d.day == 2 and d.weekday() < 5:
            df.iloc[i, df.columns.get_loc('weekday_after_yilbasi')] = 1

    # ---------------------------------------------------------------
    # 6. DİNİ TATİL FLAG'I (is_religional_holiday)
    # ---------------------------------------------------------------
    df['is_religional_holiday'] = (
        (df['Ramazan_Bayram'] > 0) | (df['Kurban_Bayram'] > 0)
    ).astype(int)

    # ---------------------------------------------------------------
    # 7. OKUL TATİLLERİ (Sömestr + Yaz)
    # ---------------------------------------------------------------
    semester_ranges = [
        ('2018-01-22', '2018-02-04'), ('2019-01-21', '2019-02-03'),
        ('2020-01-20', '2020-02-02'), ('2021-01-25', '2021-02-14'),
        ('2022-01-24', '2022-02-06'), ('2023-01-23', '2023-02-19'),
        ('2024-01-22', '2024-02-04'), ('2025-01-20', '2025-02-02'),
        ('2026-01-26', '2026-02-08'),
    ]
    df['Is_Semester'] = 0
    for start, end in semester_ranges:
        mask = (df.index >= start) & (df.index <= end)
        df.loc[mask, 'Is_Semester'] = 1

    summer_ranges = [
        ('2018-06-09', '2018-09-16'), ('2019-06-15', '2019-09-08'),
        ('2020-03-16', '2020-09-20'),
        ('2021-07-03', '2021-09-05'), ('2022-06-18', '2022-09-11'),
        ('2023-06-17', '2023-09-10'), ('2024-06-15', '2024-09-08'),
        ('2025-06-21', '2025-09-08'), ('2026-06-20', '2026-09-07'),
    ]
    df['Is_Summer_Break'] = 0
    for start, end in summer_ranges:
        mask = (df.index >= start) & (df.index <= end)
        df.loc[mask, 'Is_Summer_Break'] = 1

    df['Is_Semester'] = df['Is_Semester'].astype(int)
    df['Is_Summer_Break'] = df['Is_Summer_Break'].astype(int)

    # ---------------------------------------------------------------
    # 8. TİP DÜZELTMELERİ
    # ---------------------------------------------------------------
    binary_cols = ['Is_Ramadan', 'Is_Sahur', 'Yilbasi', 'weekday_after_bayram',
                   'is_religional_holiday', 'before_yilbasi', 'weekday_after_yilbasi',
                   'Secim_Gunu', 'Milli_Bayram', 'Is_Weekend',
                   'Is_Semester', 'Is_Summer_Break']

    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(int)

    df['OzelGun_Adi'] = df['OzelGun_Adi'].fillna('Normal').astype('category')

    n_flags = len(binary_cols)
    print(f"   -> {n_flags} binary flag, cyclic encodings, okul tatilleri eklendi.")

    return df


# ============================================================================
# EVENT WINDOW LABELS (Chronos bridge / holiday distance için)
# ADM holiday_calendar.py'den port edildi
# ============================================================================

EVENT_WINDOW_LABELS = [
    "religious_pre_2", "religious_pre_1",
    "religious_day_1", "religious_day_2", "religious_day_3",
    "religious_post_1", "religious_post_2_3",
    "official_pre_1", "official_day",
    "official_midweek_pre_1", "official_midweek_day",
    "official_midweek_post_1",
    "de_facto_bridge",
    "official_post_1",
    "yilbasi_eve", "yilbasi_day",
    "normal",
]


def _is_workday_ew(d: date, holiday_dates: set) -> bool:
    return d.weekday() < 5 and d not in holiday_dates


def _next_workday_ew(d: date, holiday_dates: set, n: int = 1) -> date:
    cur = d
    count = 0
    while count < n:
        cur += timedelta(days=1)
        if _is_workday_ew(cur, holiday_dates):
            count += 1
    return cur


def collect_hard_holiday_dates(years_set: set[int]) -> set[date]:
    out = set()
    for y, m, d, hnum in _RELIGIOUS_ROWS:
        if y in years_set:
            out.add(date(y, m, d))
    for y in years_set:
        for mo, dd, _name in OFFICIAL_RULES:
            try:
                out.add(date(y, mo, dd))
            except ValueError:
                pass
    for bd in BRIDGE_DATES:
        if bd.year in years_set:
            out.add(bd)
    return out


DeFactoBridgeKind = str  # "A" | "B" | "C" | None


def classify_de_facto_bridge_day(d: date) -> str | None:
    if d.weekday() > 4:
        return None
    yw = {d.year - 1, d.year, d.year + 1}
    hard = collect_hard_holiday_dates(yw)
    if d in hard:
        return None
    if d.weekday() == 0:
        next4 = [d + timedelta(days=i) for i in (1, 2, 3, 4)]
        n_hard_4 = sum(1 for x in next4 if x in hard)
        if n_hard_4 >= 3:
            return "B"
        t1, t2 = d + timedelta(days=1), d + timedelta(days=2)
        if t1 in hard or t2 in hard:
            return "A"
        return None
    if d.weekday() == 4:
        thu = d - timedelta(days=1)
        if thu in hard:
            return "C"
    return None


def is_de_facto_bridge_day(d: date) -> bool:
    return classify_de_facto_bridge_day(d) is not None


def build_event_window_map(years=None) -> dict[date, str]:
    """{date: event_window_label} — 'normal' olmayan tüm tarihler."""
    if years is None:
        years = range(2017, 2029)
    years_set = set(years)

    hard_holiday_dates = collect_hard_holiday_dates(years_set)

    candidates: dict[date, list[tuple[int, str]]] = {}

    def _add(dd: date, label: str) -> None:
        idx = EVENT_WINDOW_LABELS.index(label)
        candidates.setdefault(dd, []).append((idx, label))

    # Dini tatil periodları
    religious_periods: dict = {}
    for y, m, d, hnum in _RELIGIOUS_ROWS:
        if y not in years_set:
            continue
        key = (y, "Ramazan_Bayram" if m in [3,4,5,6] else "Kurban_Bayram")
        religious_periods.setdefault(key, []).append((date(y, m, d), hnum))

    for (_y, _root), entries in religious_periods.items():
        entries.sort(key=lambda x: x[1])
        arefe_date = next((d for d, h in entries if h == 0), None)
        holiday_days = [(d, h) for d, h in entries if h >= 1]

        if arefe_date:
            _add(arefe_date, "religious_pre_1")
            pre2 = arefe_date - timedelta(days=2)
            _add(pre2, "religious_pre_2")

        for d, h in holiday_days:
            if h == 1:
                _add(d, "religious_day_1")
            elif h == 2:
                _add(d, "religious_day_2")
            else:
                _add(d, "religious_day_3")

        if holiday_days:
            last_d = max(d for d, _ in holiday_days)
            post1 = _next_workday_ew(last_d, hard_holiday_dates, 1)
            _add(post1, "religious_post_1")
            post2 = _next_workday_ew(last_d, hard_holiday_dates, 2)
            _add(post2, "religious_post_2_3")
            post3 = _next_workday_ew(last_d, hard_holiday_dates, 3)
            _add(post3, "religious_post_2_3")

    # Resmi tatiller
    for y in years_set:
        for mo, dd, name in OFFICIAL_RULES:
            try:
                od = date(y, mo, dd)
            except ValueError:
                continue

            if name == "Yilbasi_Eve":
                day_lbl = "yilbasi_eve"
                pre_lbl = "official_pre_1"
                post_lbl = "normal"
            elif name == "Yilbasi":
                day_lbl = "yilbasi_day"
                pre_lbl = "normal"
                post_lbl = "official_post_1"
            else:
                is_midweek = od.weekday() in (1, 2, 3)
                day_lbl = "official_midweek_day" if is_midweek else "official_day"
                pre_lbl = "official_midweek_pre_1" if is_midweek else "official_pre_1"
                post_lbl = "official_midweek_post_1" if is_midweek else "official_post_1"

            _add(od, day_lbl)

            if name != "Yilbasi":
                pre1 = od - timedelta(days=1)
                if _is_workday_ew(pre1, hard_holiday_dates):
                    _add(pre1, pre_lbl)

            if name != "Yilbasi_Eve":
                post1 = _next_workday_ew(od, hard_holiday_dates, 1)
                _add(post1, post_lbl)

    # Köprü günleri
    for bd in BRIDGE_DATES:
        if bd.year not in years_set:
            continue
        _add(bd, "official_day")
        pre1 = bd - timedelta(days=1)
        if _is_workday_ew(pre1, hard_holiday_dates):
            _add(pre1, "official_pre_1")
        post1 = _next_workday_ew(bd, hard_holiday_dates, 1)
        _add(post1, "official_post_1")

    # Çakışmaları çöz
    label_map: dict[date, str] = {}
    for d, lst in candidates.items():
        label_map[d] = min(lst, key=lambda x: x[0])[1]

    # De facto köprü günleri
    for y in years_set:
        start, end = date(y, 1, 1), date(y, 12, 31)
        d = start
        while d <= end:
            if d.weekday() < 5 and d not in label_map and d not in hard_holiday_dates:
                kind = classify_de_facto_bridge_day(d)
                if kind is not None:
                    label_map[d] = "de_facto_bridge"
            d += timedelta(days=1)

    return label_map

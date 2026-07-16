# -*- coding: utf-8 -*-
"""
GBDT için origin-bazlı, horizon-farkında (leakage-free) feature setleri (Faz 2).

Güvenlik kuralı: bir origin O'dan T+h tahmini için kullanılan bir feature,
referans ettiği en eski zaman damgası O'dan sonra olmamalı. Bir satırın kendi
zaman damgası t=O+h olduğuna göre, "Lag k" (=t-k) feature'ı güvenlidir ancak ve
ancak k >= h. Bloktaki EN KÖTÜ durum (h_max) baz alınmalı:
  - T1 (h=1..24): sadece k >= 24 olan lag/rolling feature'lar kullanılabilir.
  - T2 (h=25..48): sadece k >= 48 olan feature'lar kullanılabilir (planın
    kendi önerisiyle uyumlu olarak haftalık lag'ler, yani k>=168, tercih edildi).

Bu modül PLAN.md'nin T1 feature listesini (Lag1h..Lag24h hepsi birden) olduğu
gibi almıyor: o liste tek bir origin'den 24 saatlik blok tahmin edilirken
geç saatler için (örn. h=24) Lag1h..Lag23h gelecek veriye referans olur — Faz
0'da düzeltilen sınıftan bir sızıntı. Onun yerine min-lag>=h_max kuralı
uygulanıyor.
"""
import re
import numpy as np
import pandas as pd

TARGET_COL = "GDZ_Dagitilan_Enerji_MWh"

CALENDAR_COLS = [
    "Year", "Month", "Day", "Hour", "Weekday", "Week", "Is_Weekend", "Day_of_Year",
    "Yil_Sin", "Yil_Cos",
    "Ramazan_Bayram", "Kurban_Bayram", "Is_Ramadan", "Is_Sahur", "Milli_Bayram",
    "Yilbasi", "Secim_Gunu", "weekday_after_bayram", "before_yilbasi",
    "weekday_after_yilbasi", "is_religional_holiday", "Is_Semester", "Is_Summer_Break",
    "Hour_x_Weekend", "Hour_x_Month", "Weekday_x_Hour", "Is_Summer", "Is_Winter",
]

WEATHER_COLS_PATTERNS = [
    "IZMIR_", "MANISA_", "GDZ_Mean_", "Temp_", "HDD_", "CDD_", "Extreme_",
    "Dew_Point", "Wet_Bulb_Temp", "Wind_", "GHI", "Solar_", "Consecutive_",
    "Season_Onset_Cooling", "Tropical_Night", "Daily_Temp_Range",
    "High_Humidity_Hot", "Still_Hot_Air",
]

# Min referans lag = 24 (T1 icin guvenli, worst-case h=24)
T1_SAFE_LOAD_COLS = [
    f"{TARGET_COL}_Lag24h", f"{TARGET_COL}_Lag25h", f"{TARGET_COL}_Lag26h",
    f"{TARGET_COL}_Lag27h", f"{TARGET_COL}_Lag48h", f"{TARGET_COL}_Lag72h",
    f"{TARGET_COL}_Lag168h", f"{TARGET_COL}_Lag336h", f"{TARGET_COL}_Lag504h",
    "Last_Workday_Lag", "Mean_Last_3_Days_Same_Hour", "Rolling_Mean_3h_Lag24h",
    "Load_Chg_24h", "Load_Chg_168h", "Load_Dev_3d", "Load_Vol_3d", "Load_Range_3d",
    "Load_Vol_1w", "Load_Ratio_3d", "Load_Ratio_168h", "Load_Ratio_Workday",
]

# Min referans lag = 48 (T2 icin guvenli, worst-case h=48; substitutionsuz kullanilabilir)
T2_SAFE_LOAD_COLS = [
    f"{TARGET_COL}_Lag168h", f"{TARGET_COL}_Lag336h", f"{TARGET_COL}_Lag504h",
    "Load_Vol_3d", "Load_Range_3d", "Load_Vol_1w",
    "Mean_Last_3_Days_Lag48h", "Trend_48_vs_168",
]

# "Recursive/plug-in" kolonlar: EGITIMDE gercek (tarihsel) deger guvenlidir
# (o zaman gecmis bir olgu, sizinti degil). TAHMIN (test) zamaninda origin+h
# > origin oldugundan gercek deger BILINMIYOR - T1 modelinin tahminiyle
# degistirilmesi sart (bkz. apply_recursive_substitution). Bu, ADM referans
# projesindeki recursive_evaluator.py'nin A1-momentum bulgusundan uyarlandi:
# "swing" donemlerinde hatanin %54'u momentum/degisim sinyali eksikliginden
# geliyor - sadece 'seviye' (Lag168h vb.) yetersiz kaliyor.
#
# 2026-07-07 kalibrasyon turu bulgusu: Load_Chg_24h/168h, Load_Dev_3d,
# Load_Ratio_3d/168h/Workday, Last_Workday_Lag — HEPSI ayni biased T1-proxy
# lag24h degerinin turevi (dogrudan fonksiyonu). Ayni hatali sinyalin 7 farkli
# korelasyonlu kolonda tekrarlanmasi GBDT'nin bu sinyale asiri guvenmesine
# (T1'in hatasini T2'de 2-7x buyutmesine) yol aciyordu — 90 gunluk out-of-
# sample backtest'te bu turetilmis kolonlar cikarilinca T2 MAPE olcumu:
# LGBM 2.97%->2.93%, CatBoost 3.29%->3.13% (akşam-piki bias'i de ~20%
# azaldi: -19.4->-15.4 MWh). Sadece ham Lag24-27h + Mean_Last_3_Days_Same_Hour
# birakiliyor (tek, temiz bir T1-proxy temsili).
T2_RECURSIVE_LOAD_COLS = [
    f"{TARGET_COL}_Lag24h", f"{TARGET_COL}_Lag25h", f"{TARGET_COL}_Lag26h", f"{TARGET_COL}_Lag27h",
    "Mean_Last_3_Days_Same_Hour",
]

# Leakage testi icin: kolon adindan lag regex ile cikarilamayan turetilmis
# feature'larin bilinen min-referans-lag degerleri.
_DERIVED_MIN_LAG = {
    "Mean_3_Weeks_Same_Hour": 168, "Last_Workday_Lag_T2": 168,
    "Load_Vol_3d": 48, "Load_Range_3d": 48, "Load_Vol_1w": 48,
    "Mean_Last_3_Days_Lag48h": 48, "Trend_48_vs_168": 48,
    "Last_Workday_Lag": 24, "Mean_Last_3_Days_Same_Hour": 24,
    "Rolling_Mean_3h_Lag24h": 24,
    "Load_Chg_24h": 24, "Load_Chg_168h": 24, "Load_Dev_3d": 24,
    "Load_Ratio_3d": 24, "Load_Ratio_168h": 24, "Load_Ratio_Workday": 24,
}


def _weather_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if any(c.startswith(p) or p in c for p in WEATHER_COLS_PATTERNS)]


def _mean_3_weeks_same_hour(df: pd.DataFrame) -> pd.Series:
    l168 = df[f"{TARGET_COL}_Lag168h"]
    l336 = df[f"{TARGET_COL}_Lag336h"]
    l504 = df[f"{TARGET_COL}_Lag504h"]
    return ((l168 + l336 + l504) / 3.0).astype("float64")


def _last_workday_lag_t2(df: pd.DataFrame) -> pd.Series:
    """Haftalik lag'ler (168/336/504h) arasindan t ile ayni hafta-ici/sonu
    tipinde VE tatil gunune denk gelmeyen en yakin degeri secer (T2-guvenli,
    holiday-kaba-filtreli versiyon). Tam holiday substitution Faz 4'te."""
    is_weekend_t = df["Is_Weekend"]
    holiday_flag = df["is_religional_holiday"] if "is_religional_holiday" in df.columns else pd.Series(0, index=df.index)

    result = pd.Series(np.nan, index=df.index, dtype="float64")
    for k in (168, 336, 504):
        lag_col = f"{TARGET_COL}_Lag{k}h"
        if lag_col not in df.columns:
            continue
        cand_weekend = df["Is_Weekend"].shift(k)
        cand_holiday = holiday_flag.shift(k)
        still_missing = result.isna()
        match = still_missing & (cand_weekend == is_weekend_t) & (cand_holiday == 0)
        result.loc[match] = df.loc[match, lag_col]
    result = result.fillna(df[f"{TARGET_COL}_Lag168h"])
    return result


def _clean_weekly_reference(full_df: pd.DataFrame, idx: pd.DatetimeIndex, k: int, candidates: tuple) -> np.ndarray:
    """idx'teki her t icin t-k saatindeki deger bir dini bayrama denk
    geliyorsa, ayni hafta-ici/sonu tipinde VE bayram olmayan en yakin
    referans (candidates icinden, k'ye en yakin olani onceleyerek) ile
    degistirilmis dizi dondurur.

    Holiday LAG SUBSTITUTION (PLAN.md Faz 4.2) - src/bias_correction.py'deki
    basarisiz post-hoc TAHMIN duzeltmesinden (Faz 4.3) farkli bir mekanizma:
    o, modelin CIKTISINI duzeltmeye calisiyordu ve model zaten tatili kismen
    bildigi icin fazla-duzeltme yapiyordu. Bu ise MODELE GIREN feature'i
    temizliyor - model hicbir zaman gormedigi/yanlis gordugu bir sinyali
    (kirli lag) hic almiyor, cakisma riski yok."""
    target = full_df[TARGET_COL]
    weekend = full_df["Is_Weekend"]
    holiday = full_df["is_religional_holiday"] if "is_religional_holiday" in full_df.columns else pd.Series(0, index=full_df.index)

    ref_ts = idx - pd.Timedelta(hours=k)
    result = target.reindex(ref_ts).to_numpy()
    ref_is_holiday = (holiday.reindex(ref_ts).fillna(0).to_numpy() > 0)
    is_weekend_t = weekend.reindex(idx).to_numpy()

    if not ref_is_holiday.any():
        return result

    remaining = ref_is_holiday.copy()
    other_candidates = sorted([c for c in candidates if c != k], key=lambda c: abs(c - k))
    for c in other_candidates:
        if not remaining.any():
            break
        cand_ts = idx - pd.Timedelta(hours=c)
        cand_val = target.reindex(cand_ts).to_numpy()
        cand_weekend = weekend.reindex(cand_ts).to_numpy()
        cand_holiday = (holiday.reindex(cand_ts).fillna(0).to_numpy() > 0)
        fixable = remaining & (cand_weekend == is_weekend_t) & (~cand_holiday)
        result[fixable] = cand_val[fixable]
        remaining = remaining & ~fixable
    return result


def build_t1_dataset(df: pd.DataFrame) -> tuple:
    """T+1:T+24 icin leakage-free feature matrisi. Returns (X, y)."""
    cols = list(T1_SAFE_LOAD_COLS) + list(CALENDAR_COLS) + _weather_cols(df)
    cols = [c for c in dict.fromkeys(cols) if c in df.columns]
    X = df[cols].copy()
    y = df[TARGET_COL].copy()
    return X, y


def build_t2_dataset(df: pd.DataFrame, clean_holiday_lags: bool = False,
                     include_weather: bool = False) -> tuple:
    """T+25:T+48 icin feature matrisi. EGITIMDE T2_RECURSIVE_LOAD_COLS gercek
    tarihsel degerleriyle kullanilir (guvenli - gecmis olgu). TAHMIN zamaninda
    bu kolonlar apply_recursive_substitution() ile T1 modelinin tahminine
    degistirilmeden kullanilMAMALI (bkz. o fonksiyonun docstring'i).
    Returns (X, y).

    clean_holiday_lags: Faz 4.2 holiday lag substitution (A/B'de KOTU cikti -
    overall/holiday/normal segmentlerin HEPSINDE hafif kotulesme, bkz. deney
    notlari - varsayilan False, denemek icin True yapilabilir).

    include_weather: Faz 2.5a teshis - T1'deki gibi actual hava'yi 'forecast
    proxy' olarak T2'ye ekler (build_t1_dataset ile ayni desen). Hava verisinin
    T2 icin TAVANINI olcer; gercek forecast belirsizligi yok. Varsayilan False
    (deploy'da gercek forecast Faz 2.5b'de baglanacak)."""
    out = df.copy()

    # Holiday lag substitution (Faz 4.2): Lag168h/336h/504h referansi bir
    # dini bayrama denk geliyorsa temiz (bayram olmayan, ayni hafta tipinde)
    # en yakin haftalik lag ile degistirilir - asagidaki turetilmis feature'lar
    # (Mean_3_Weeks_Same_Hour vb.) bu TEMIZ kolonlardan hesaplanir.
    if clean_holiday_lags:
        for k in (168, 336, 504):
            col = f"{TARGET_COL}_Lag{k}h"
            if col in out.columns:
                out[col] = _clean_weekly_reference(df, df.index, k, candidates=(168, 336, 504))

    out["Mean_3_Weeks_Same_Hour"] = _mean_3_weeks_same_hour(out)
    out["Last_Workday_Lag_T2"] = _last_workday_lag_t2(out)
    # Chronos'un uzun context'ten bedava aldigi "yakin donem seviye/trend"
    # bilgisini GBDT-T2'ye de vermek icin (min lag=48, T2-guvenli):
    out["Mean_Last_3_Days_Lag48h"] = (
        (out[TARGET_COL].shift(48) + out[TARGET_COL].shift(72) + out[TARGET_COL].shift(96)) / 3.0
    )
    out["Trend_48_vs_168"] = out["Mean_Last_3_Days_Lag48h"] - out[f"{TARGET_COL}_Lag168h"]

    cols = (
        list(T2_SAFE_LOAD_COLS) + list(T2_RECURSIVE_LOAD_COLS) + list(CALENDAR_COLS)
        + ["Mean_3_Weeks_Same_Hour", "Last_Workday_Lag_T2"]
    )
    if include_weather:
        cols += _weather_cols(out)
    cols = [c for c in dict.fromkeys(cols) if c in out.columns]
    X = out[cols].copy()
    y = out[TARGET_COL].copy()
    return X, y


def apply_recursive_substitution(X2: pd.DataFrame, full_df: pd.DataFrame, t1_pred: pd.Series) -> pd.DataFrame:
    """T2_RECURSIVE_LOAD_COLS'daki feature'lari, gercek (bilinmeyen) gelecek
    deger yerine T1 modelinin TAHMINIYLE yeniden hesaplar (recursive/plug-in
    forecasting - ADM referans projesindeki recursive_evaluator.py'den
    uyarlandi). X2'nin index'i (timestamp t) icin gereken referanslar:
      Lag24h/25h/26h/27h(t) = t - k saatindeki deger. k<48 oldugundan bu deger
      origin'e gore GELECEKTE ama t-k, origin'in KENDI T1 penceresine denk
      dusuyor (origin_A = origin_B+1gun) - yani t1_pred serisinde mevcut olmali.
    t1_pred: mutlak timestamp'e gore hizalanmis, T1 modelinin ureettigi tahmin
    serisi (herhangi bir T1 modelinden - GBDT-T1, Chronos-T1 vb. olabilir).
    """
    out = X2.copy()
    idx = out.index
    target = full_df[TARGET_COL]
    eps = 1.0

    def _lag_or_pred(k: int) -> np.ndarray:
        ref_ts = idx - pd.Timedelta(hours=k)
        pred_vals = t1_pred.reindex(ref_ts).to_numpy()
        actual_vals = target.reindex(ref_ts).to_numpy()
        return np.where(~np.isnan(pred_vals), pred_vals, actual_vals)

    lag24 = _lag_or_pred(24)
    lag25 = _lag_or_pred(25)
    lag26 = _lag_or_pred(26)
    lag27 = _lag_or_pred(27)
    # >=48h referanslar zaten guvenli - gercek tarihsel deger kullanilir.
    # (Holiday lag substitution burada da denendi, A/B'de kotu ciktigi icin
    # kaldirildi - bkz. build_t2_dataset'in clean_holiday_lags notu.)
    lag48 = target.reindex(idx - pd.Timedelta(hours=48)).to_numpy()
    lag72 = target.reindex(idx - pd.Timedelta(hours=72)).to_numpy()
    lag168 = target.reindex(idx - pd.Timedelta(hours=168)).to_numpy()

    if f"{TARGET_COL}_Lag24h" in out.columns:
        out[f"{TARGET_COL}_Lag24h"] = lag24
    if f"{TARGET_COL}_Lag25h" in out.columns:
        out[f"{TARGET_COL}_Lag25h"] = lag25
    if f"{TARGET_COL}_Lag26h" in out.columns:
        out[f"{TARGET_COL}_Lag26h"] = lag26
    if f"{TARGET_COL}_Lag27h" in out.columns:
        out[f"{TARGET_COL}_Lag27h"] = lag27

    mean_3d = (lag24 + lag48 + lag72) / 3.0
    if "Mean_Last_3_Days_Same_Hour" in out.columns:
        out["Mean_Last_3_Days_Same_Hour"] = mean_3d

    if "Last_Workday_Lag" in out.columns:
        dow = idx.dayofweek.to_numpy()
        lwd = lag24.copy()
        lwd = np.where(dow == 0, lag72, lwd)   # Pazartesi -> Cuma (shift72, guvenli)
        lwd = np.where(dow == 6, lag48, lwd)   # Pazar -> Cuma (shift48, guvenli)
        out["Last_Workday_Lag"] = lwd

    if "Load_Chg_24h" in out.columns:
        out["Load_Chg_24h"] = lag24 - lag48
    if "Load_Chg_168h" in out.columns:
        out["Load_Chg_168h"] = lag24 - lag168
    if "Load_Dev_3d" in out.columns:
        out["Load_Dev_3d"] = lag24 - mean_3d
    if "Load_Ratio_3d" in out.columns:
        out["Load_Ratio_3d"] = lag24 / (mean_3d + eps)
    if "Load_Ratio_168h" in out.columns:
        out["Load_Ratio_168h"] = lag24 / (lag168 + eps)
    if "Load_Ratio_Workday" in out.columns and "Last_Workday_Lag" in out.columns:
        out["Load_Ratio_Workday"] = lag24 / (out["Last_Workday_Lag"].to_numpy() + eps)

    return out


def assert_leakage_free(feature_cols: list, min_safe_lag: int, allow_recursive: bool = False) -> None:
    """Faz 2 DoD: feature setinde origin'den sonraki hicbir timestamp'e
    referans olmadigini dogrular (min referans lag >= min_safe_lag).

    allow_recursive=True: T2_RECURSIVE_LOAD_COLS kolonlarina izin verir -
    bunlar SADECE egitimde (gercek tarihsel deger) guvenlidir; TAHMIN zamaninda
    apply_recursive_substitution() ile degistirilmis olmalari sarttir (bkz.
    assert_recursive_substitution_applied)."""
    for c in feature_cols:
        if c in CALENDAR_COLS:
            continue
        if allow_recursive and c in T2_RECURSIVE_LOAD_COLS:
            continue
        if any(c.startswith(p) or p in c for p in WEATHER_COLS_PATTERNS):
            # T1 icin actual hava = next-day forecast proxy (PLAN.md 5.1 onayli
            # basitlestirme). T2'de hava kolonu hic eklenmiyor (build_t2_dataset).
            continue
        m = re.search(r"Lag(\d+)h", c)
        if m:
            lag = int(m.group(1))
            assert lag >= min_safe_lag, f"{c}: lag={lag} < min_safe_lag={min_safe_lag} (LEAKAGE)"
        elif c in _DERIVED_MIN_LAG:
            assert _DERIVED_MIN_LAG[c] >= min_safe_lag, (
                f"{c}: derived min lag={_DERIVED_MIN_LAG[c]} < {min_safe_lag} (LEAKAGE)"
            )
        else:
            raise AssertionError(f"{c}: bilinmeyen kolon, guvenlik siniflandirmasi yok")


def assert_recursive_substitution_applied(X2_before: pd.DataFrame, X2_after: pd.DataFrame) -> None:
    """T2 DoD: apply_recursive_substitution() cagrildiktan sonra
    T2_RECURSIVE_LOAD_COLS'daki HER kolonun gercekten degistigini (yani gercek
    tarihsel deger yerine T1 tahmininin kullanildigini) dogrular - aksi halde
    substitution sessizce atlanmis ve leakage geri gelmis olur."""
    for c in T2_RECURSIVE_LOAD_COLS:
        if c not in X2_before.columns:
            continue
        unchanged = np.isclose(
            X2_before[c].to_numpy(dtype=float), X2_after[c].to_numpy(dtype=float),
            equal_nan=True,
        )
        assert not unchanged.all(), f"{c}: apply_recursive_substitution sonrasi degismedi (leakage riski)"

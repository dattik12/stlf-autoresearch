# -*- coding: utf-8 -*-
"""
GDZ Elektrik - Detaylı Veri Seti Analizi (EDA)
================================================
GDZ: İzmir ili elektrik dağıtım bölgesi
Veri: 2018-01-01 / 2026-06-28 saatlik dağıtılan enerji (MWh)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")

# ============================================================================
# 1. VERİ YÜKLEME
# ============================================================================
RAW_PATH = r'raw input\Gdz 2018-2026 Mayıs Saatlik Dağıtılan Enerji.xlsx'
print("=" * 80)
print("GDZ ELEKTRİK - DAĞITILAN ENERJİ VERİ SETİ ANALİZİ")
print("=" * 80)

df = pd.read_excel(RAW_PATH, engine='openpyxl')
df.drop(columns=['Unnamed: 0'], inplace=True, errors='ignore')

df.rename(columns={
    'Tarih': 'Datetime',
    'GDZ- Dağıtılan Enerji (MWh)': 'GDZ_Load_MWh'
}, inplace=True)

df['Datetime'] = pd.to_datetime(df['Datetime'])
df.set_index('Datetime', inplace=True)
df.sort_index(inplace=True)

print(f"\nToplam satır: {len(df)}")
print(f"Tarih aralığı: {df.index.min()} -> {df.index.max()}")
print(f"Süre: {(df.index.max() - df.index.min()).days} gün")

# ============================================================================
# 2. ZAMANSAL ÖZELLİKLERİ ÇIKAR
# ============================================================================
df['Year']   = df.index.year
df['Month']  = df.index.month
df['Day']    = df.index.day
df['Hour']   = df.index.hour
df['Weekday'] = df.index.dayofweek  # 0=Pazartesi, 6=Pazar
df['Week']   = df.index.isocalendar().week.astype(int)
df['Is_Weekend'] = (df['Weekday'] >= 5).astype(int)

# Mevsim
season_map = {12: 'Kış', 1: 'Kış', 2: 'Kış',
               3: 'İlkbahar', 4: 'İlkbahar', 5: 'İlkbahar',
               6: 'Yaz', 7: 'Yaz', 8: 'Yaz',
               9: 'Sonbahar', 10: 'Sonbahar', 11: 'Sonbahar'}
df['Season'] = df['Month'].map(season_map)

target = 'GDZ_Load_MWh'

# ============================================================================
# 3. TEMEL İSTATİSTİKLER
# ============================================================================
print("\n" + "=" * 80)
print("TEMEL İSTATİSTİKLER")
print("=" * 80)
stats = df[target].describe()
for k in ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']:
    print(f"  {k:>8s}: {stats[k]:,.2f} MWh")

print(f"\n  Basıklık (Kurtosis): {df[target].kurtosis():.2f}")
print(f"  Çarpıklık (Skewness): {df[target].skew():.2f}")

# ============================================================================
# 4. EKSİK VERİ ANALİZİ
# ============================================================================
print("\n" + "=" * 80)
print("EKSİK VERİ ANALİZİ")
print("=" * 80)
missing = df[target].isnull().sum()
print(f"  Eksik saat: {missing} / {len(df)} (%{100*missing/len(df):.2f})")

# Saatlik tamlık kontrolü
full_hours = pd.date_range(start=df.index.min(), end=df.index.max(), freq='h')
missing_hours = full_hours.difference(df.index)
print(f"  Atlanmış saat (tam eksik timestamp): {len(missing_hours)}")
if len(missing_hours) > 0:
    print(f"  İlk 10 eksik timestamp: {list(missing_hours[:10])}")

# ============================================================================
# 5. OUTLIER ANALİZİ (IQR ve Z-Score)
# ============================================================================
print("\n" + "=" * 80)
print("OUTLIER ANALİZİ")
print("=" * 80)

Q1 = df[target].quantile(0.25)
Q3 = df[target].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
iqr_outliers = (df[target] < lower_bound) | (df[target] > upper_bound)
print(f"  IQR yöntemi outlier: {iqr_outliers.sum()} saat (%{100*iqr_outliers.sum()/len(df):.2f})")
print(f"    Alt sınır: {lower_bound:,.2f} MWh")
print(f"    Üst sınır: {upper_bound:,.2f} MWh")

z_scores = np.abs((df[target] - df[target].mean()) / df[target].std())
z_outliers = z_scores > 3
print(f"  Z-Score (>3 sigma) outlier: {z_outliers.sum()} saat (%{100*z_outliers.sum()/len(df):.2f})")

# ============================================================================
# 6. YILLIK ANALİZ
# ============================================================================
print("\n" + "=" * 80)
print("YILLIK ANALİZ")
print("=" * 80)
yearly = df.groupby('Year')[target].agg(['mean', 'std', 'min', 'max', 'sum']).round(2)
yearly['Yıllık_TWh'] = yearly['sum'] / 1_000_000
print(yearly.to_string())

# Yıllık büyüme
yearly['YoY_Growth'] = yearly['mean'].pct_change() * 100
print(f"\n  Yıllık ortalama büyüme (YoY): %{yearly['YoY_Growth'].mean():.2f}")

# ============================================================================
# 7. AYLIK ANALİZ
# ============================================================================
print("\n" + "=" * 80)
print("AYLIK ANALİZ")
print("=" * 80)
monthly = df.groupby(['Year', 'Month'])[target].agg(['mean', 'sum']).round(2)
monthly['GWh'] = monthly['sum'] / 1_000
print(monthly.to_string())

# Aylık profil (tüm yıllar)
monthly_profile = df.groupby('Month')[target].agg(['mean', 'std', 'min', 'max']).round(2)
print("\n  Aylık ortalama profil:")
print(monthly_profile.to_string())

# ============================================================================
# 8. MEVSİMSEL ANALİZ
# ============================================================================
print("\n" + "=" * 80)
print("MEVSİMSEL ANALİZ")
print("=" * 80)
seasonal = df.groupby('Season')[target].agg(['mean', 'std', 'sum']).round(2)
seasonal['TWh'] = seasonal['sum'] / 1_000_000
seasonal = seasonal.reindex(['İlkbahar', 'Yaz', 'Sonbahar', 'Kış'])
print(seasonal.to_string())

# ============================================================================
# 9. SAATLİK PROFİL ANALİZİ
# ============================================================================
print("\n" + "=" * 80)
print("SAATLİK PROFİL ANALİZİ")
print("=" * 80)
hourly_profile = df.groupby('Hour')[target].agg(['mean', 'std']).round(2)
print(hourly_profile.to_string())

# Pik / dip saatler
peak_hour = hourly_profile['mean'].idxmax()
dip_hour = hourly_profile['mean'].idxmin()
print(f"\n  Pik saat (max tüketim): {peak_hour}:00 ({hourly_profile.loc[peak_hour, 'mean']:,.2f} MWh)")
print(f"  Dip saat (min tüketim): {dip_hour}:00 ({hourly_profile.loc[dip_hour, 'mean']:,.2f} MWh)")

# Haftaiçi vs Haftasonu saatlik profil
weekday_hourly = df[df['Is_Weekend'] == 0].groupby('Hour')[target].mean()
weekend_hourly = df[df['Is_Weekend'] == 1].groupby('Hour')[target].mean()
print("\n  Haftaiçi pik saat:", weekday_hourly.idxmax())
print("  Haftasonu pik saat:", weekend_hourly.idxmax())

# Haftaiçi/Haftasonu oranı (genel)
wd_mean = df[df['Is_Weekend'] == 0][target].mean()
we_mean = df[df['Is_Weekend'] == 1][target].mean()
print(f"\n  Haftaiçi ortalama: {wd_mean:,.2f} MWh")
print(f"  Haftasonu ortalama: {we_mean:,.2f} MWh")
print(f"  Haftasonu/Haftaiçi oranı: %{100*we_mean/wd_mean:.1f}")

# ============================================================================
# 10. HAFTANIN GÜNÜ ANALİZİ
# ============================================================================
print("\n" + "=" * 80)
print("HAFTANIN GÜNÜ ANALİZİ")
print("=" * 80)
day_names = ['Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma', 'Cumartesi', 'Pazar']
dow_profile = df.groupby('Weekday')[target].agg(['mean', 'std']).round(2)
dow_profile.index = day_names
print(dow_profile.to_string())

# ============================================================================
# 11. MEVSİM X SAAT ISI HARİTASI
# ============================================================================
print("\n" + "=" * 80)
print("MEVSİM x SAAT PROFİLİ")
print("=" * 80)
season_hour = df.pivot_table(values=target, index='Hour', columns='Season', aggfunc='mean').round(1)
print(season_hour.to_string())

# ============================================================================
# 12. KORELASYON ANALİZİ (Zamansal özelliklerle)
# ============================================================================
print("\n" + "=" * 80)
print("ZAMANSAL ÖZELLİK KORELASYONLARI")
print("=" * 80)
time_features = df[['Year', 'Month', 'Hour', 'Weekday', 'Is_Weekend', target]]
corr = time_features.corr()[target].drop(target).sort_values(key=abs, ascending=False)
print(corr.to_string())

# ============================================================================
# 13. ÖZEL DÖNEM ETKİ ANALİZİ (Bayramlar - basit yaklaşım)
# ============================================================================
print("\n" + "=" * 80)
print("ÖZEL DÖNEM ANALİZİ (Tatil Takvimi İpuçları)")
print("=" * 80)

# Yılbaşı günlerinde ortalama tüketim
yilbasi_dates = [
    '2018-01-01', '2019-01-01', '2020-01-01', '2021-01-01',
    '2022-01-01', '2023-01-01', '2024-01-01', '2025-01-01', '2026-01-01'
]
yilbasi_mask = df.index.normalize().isin(pd.to_datetime(yilbasi_dates))
print(f"  Yılbaşı günü ortalama tüketim: {df.loc[yilbasi_mask, target].mean():,.2f} MWh")

# 23 Nisan
nisan23 = df[df.index.normalize().isin(pd.to_datetime([f'{y}-04-23' for y in range(2018, 2027)]))]
print(f"  23 Nisan ortalama tüketim: {nisan23[target].mean():,.2f} MWh")

# 19 Mayıs
mayis19 = df[df.index.normalize().isin(pd.to_datetime([f'{y}-05-19' for y in range(2018, 2027)]))]
print(f"  19 Mayıs ortalama tüketim: {mayis19[target].mean():,.2f} MWh")

# ============================================================================
# 14. COVID ETKİSİ
# ============================================================================
print("\n" + "=" * 80)
print("COVID ETKİ ANALİZİ")
print("=" * 80)

pre_covid = df[df.index < '2020-03-16']
covid_2020 = df[(df.index >= '2020-03-16') & (df.index < '2020-06-01')]
post_covid = df[(df.index >= '2020-06-01') & (df.index < '2021-06-01')]
post_vaccine = df[df.index >= '2021-06-01']

print(f"  Pre-COVID ort: {pre_covid[target].mean():,.2f} MWh")
print(f"  COVID ilk dalga (Mar-May 2020): {covid_2020[target].mean():,.2f} MWh")
print(f"  COVID sonrası (Haz20-Haz21): {post_covid[target].mean():,.2f} MWh")
print(f"  Aşı sonrası (Haz21+): {post_vaccine[target].mean():,.2f} MWh")

if len(covid_2020) > 0:
    pct_change_covid = (covid_2020[target].mean() / pre_covid[target].mean() - 1) * 100
    print(f"  COVID ilk dalga değişim: %{pct_change_covid:+.1f}")

# ============================================================================
# 15. DEPREM ETKİSİ (6 Şubat 2023)
# ============================================================================
print("\n" + "=" * 80)
print("DEPREM ETKİ ANALİZİ (6 Şubat 2023)")
print("=" * 80)

pre_earthquake = df[(df.index >= '2023-01-01') & (df.index < '2023-02-06')]
post_earthquake_1w = df[(df.index >= '2023-02-06') & (df.index < '2023-02-13')]
post_earthquake_1m = df[(df.index >= '2023-02-13') & (df.index < '2023-03-06')]

print(f"  Deprem öncesi ort: {pre_earthquake[target].mean():,.2f} MWh")
print(f"  Deprem sonrası 1.hafta: {post_earthquake_1w[target].mean():,.2f} MWh")
print(f"  Deprem sonrası 1.ay: {post_earthquake_1m[target].mean():,.2f} MWh")

# ============================================================================
# ============================================================================
# GÖRSELLEŞTİRMELER
# ============================================================================
# ============================================================================

fig_dir = 'analysis/figures/'
import os
os.makedirs(fig_dir, exist_ok=True)

# --- Şekil 1: Tüm veri seti ---
fig, ax = plt.subplots(figsize=(20, 6))
ax.plot(df.index, df[target], alpha=0.3, linewidth=0.3, color='navy')
ax.set_title('GDZ - Saatlik Dağıtılan Enerji (2018-2026)', fontsize=14)
ax.set_ylabel('MWh')
ax.set_xlabel('Tarih')
plt.tight_layout()
plt.savefig(fig_dir + '01_full_series.png', dpi=150)
plt.close()

# --- Şekil 2: Aylık toplam ---
fig, ax = plt.subplots(figsize=(20, 6))
monthly_sum = df.resample('ME')[target].sum() / 1_000  # GWh
ax.bar(monthly_sum.index, monthly_sum.values, width=25, color='steelblue', alpha=0.8)
ax.set_title('GDZ - Aylık Toplam Tüketim (GWh)', fontsize=14)
ax.set_ylabel('GWh')
ax.set_xlabel('Tarih')
plt.tight_layout()
plt.savefig(fig_dir + '02_monthly_total.png', dpi=150)
plt.close()

# --- Şekil 3: Saatlik profil (haftaiçi vs haftasonu vs mevsim) ---
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Sol: Haftaiçi/Haftasonu
ax = axes[0]
for label, mask, color, ls in [
    ('Haftaiçi', df['Is_Weekend'] == 0, '#2196F3', '-'),
    ('Haftasonu', df['Is_Weekend'] == 1, '#F44336', '--')
]:
    profile = df[mask].groupby('Hour')[target].mean()
    ax.plot(profile.index, profile.values, color=color, linewidth=2.5, linestyle=ls, label=label)
ax.set_title('Saatlik Profil: Haftaiçi vs Haftasonu', fontsize=12)
ax.set_xlabel('Saat')
ax.set_ylabel('MWh')
ax.legend()
ax.set_xticks(range(0, 24, 3))
ax.grid(True, alpha=0.3)

# Sağ: Mevsimsel
ax = axes[1]
season_colors = {'Kış': '#1565C0', 'İlkbahar': '#4CAF50', 'Yaz': '#FF6F00', 'Sonbahar': '#8D6E63'}
for season, color in season_colors.items():
    profile = df[df['Season'] == season].groupby('Hour')[target].mean()
    ax.plot(profile.index, profile.values, color=color, linewidth=2, label=season)
ax.set_title('Saatlik Profil: Mevsimsel', fontsize=12)
ax.set_xlabel('Saat')
ax.set_ylabel('MWh')
ax.legend()
ax.set_xticks(range(0, 24, 3))
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(fig_dir + '03_hourly_profiles.png', dpi=150)
plt.close()

# --- Şekil 4: Aylık boxplot ---
fig, ax = plt.subplots(figsize=(16, 6))
monthly_data = [df[df['Month'] == m][target].values for m in range(1, 13)]
bp = ax.boxplot(monthly_data, patch_artist=True, showfliers=False)
for patch, color in zip(bp['boxes'], plt.cm.RdYlGn(np.linspace(0.2, 0.8, 12))):
    patch.set_facecolor(color)
ax.set_title('Aylık Tüketim Dağılımı (tüm yıllar)', fontsize=14)
ax.set_xlabel('Ay')
ax.set_ylabel('MWh')
ax.set_xticklabels(['Oca', 'Şub', 'Mar', 'Nis', 'May', 'Haz', 'Tem', 'Ağu', 'Eyl', 'Eki', 'Kas', 'Ara'])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(fig_dir + '04_monthly_boxplot.png', dpi=150)
plt.close()

# --- Şekil 5: Haftanın günü boxplot ---
fig, ax = plt.subplots(figsize=(14, 6))
dow_data = [df[df['Weekday'] == d][target].values for d in range(7)]
bp = ax.boxplot(dow_data, patch_artist=True, showfliers=False)
for patch in bp['boxes']:
    patch.set_facecolor('#64B5F6')
ax.set_title('Günlük Tüketim Dağılımı (Haftanın Günü)', fontsize=14)
ax.set_xlabel('Gün')
ax.set_ylabel('MWh')
ax.set_xticklabels(day_names)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(fig_dir + '05_weekday_boxplot.png', dpi=150)
plt.close()

# --- Şekil 6: Mevsim x Saat heatmap ---
fig, ax = plt.subplots(figsize=(16, 6))
season_hour_pivot = df.pivot_table(values=target, index='Hour', columns='Season', aggfunc='mean')
season_order = ['İlkbahar', 'Yaz', 'Sonbahar', 'Kış']
season_hour_pivot = season_hour_pivot[season_order]
sns.heatmap(season_hour_pivot.T, annot=False, fmt='.0f', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'MWh'})
ax.set_title('Ortalama Tüketim Isı Haritası: Mevsim x Saat', fontsize=14)
ax.set_xlabel('Saat')
ax.set_ylabel('Mevsim')
plt.tight_layout()
plt.savefig(fig_dir + '06_season_hour_heatmap.png', dpi=150)
plt.close()

# --- Şekil 7: Yıllık trend (aylık ortalama) ---
fig, ax = plt.subplots(figsize=(18, 6))
yearly_monthly = df.groupby(['Year', 'Month'])[target].mean().unstack(level=0)
for year in sorted(yearly_monthly.columns):
    color = plt.cm.viridis((year - 2018) / 10)
    ax.plot(yearly_monthly.index, yearly_monthly[year], 'o-', color=color,
            linewidth=2, markersize=6, label=str(year), alpha=0.8)
ax.set_title('Yıllık Aylık Ortalama Tüketim Profilleri', fontsize=14)
ax.set_xlabel('Ay')
ax.set_ylabel('MWh')
ax.set_xticks(range(1, 13))
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(fig_dir + '07_yearly_monthly_profiles.png', dpi=150)
plt.close()

# --- Şekil 8: Dağılım (Histogram + KDE) ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
ax.hist(df[target], bins=80, density=True, alpha=0.7, color='steelblue', edgecolor='white')
ax.set_title('Tüketim Dağılımı', fontsize=12)
ax.set_xlabel('MWh')
ax.set_ylabel('Yoğunluk')
ax.axvline(df[target].mean(), color='red', linestyle='--', linewidth=2, label=f'Ort: {df[target].mean():.0f}')
ax.axvline(df[target].median(), color='orange', linestyle='--', linewidth=2, label=f'Med: {df[target].median():.0f}')
ax.legend()

ax = axes[1]
for season, color in season_colors.items():
    subset = df[df['Season'] == season][target]
    ax.hist(subset, bins=60, density=True, alpha=0.4, color=color, label=season)
ax.set_title('Tüketim Dağılımı (Mevsimsel)', fontsize=12)
ax.set_xlabel('MWh')
ax.set_ylabel('Yoğunluk')
ax.legend()
plt.tight_layout()
plt.savefig(fig_dir + '08_distribution.png', dpi=150)
plt.close()

# --- Şekil 9: Yıllık ortalama değişim ---
fig, ax = plt.subplots(figsize=(14, 6))
years_sorted = sorted(yearly.index.dropna())
means = yearly.loc[years_sorted, 'mean']
ax.bar(years_sorted, means, color='#1565C0', alpha=0.8)
ax.plot(years_sorted, means, 'o-', color='#FF6F00', linewidth=3, markersize=10)
ax.set_title('Yıllık Ortalama Saatlik Tüketim', fontsize=14)
ax.set_xlabel('Yıl')
ax.set_ylabel('MWh')
ax.grid(True, alpha=0.3, axis='y')
# Yıllık değişim yüzdelerini ekle
for i in range(1, len(years_sorted)):
    yoy = (means.iloc[i] / means.iloc[i-1] - 1) * 100
    ax.annotate(f'%{yoy:+.1f}', (years_sorted[i], means.iloc[i]),
                textcoords="offset points", xytext=(0, 15), ha='center', fontsize=9,
                color='red' if yoy < 0 else 'green')
plt.tight_layout()
plt.savefig(fig_dir + '09_yearly_growth.png', dpi=150)
plt.close()

# --- Şekil 10: ACF (Otokorelasyon) ---
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
fig, axes = plt.subplots(1, 2, figsize=(18, 5))

# Son 1 yıllık veri ile (performans için)
sample = df[target].iloc[-8760:]  # son 1 yıl
plot_acf(sample.dropna(), lags=168, ax=axes[0], title='Otokorelasyon (ACF) - Son 1 yıl, 168 lag (1 hafta)')
plot_pacf(sample.dropna(), lags=48, ax=axes[1], title='Kısmi Otokorelasyon (PACF) - 48 lag (2 gün)')
plt.tight_layout()
plt.savefig(fig_dir + '10_autocorrelation.png', dpi=150)
plt.close()

# --- Şekil 11: COVID karşılaştırması ---
fig, axes = plt.subplots(2, 1, figsize=(18, 10))

ax = axes[0]
for year in [2018, 2019, 2020, 2021]:
    ydata = df[df['Year'] == year]
    daily = ydata.resample('D')[target].mean()
    doy = daily.index.dayofyear
    label = str(year) + (' (COVID)' if year == 2020 else '')
    ax.plot(doy, daily.values, alpha=0.7, linewidth=1, label=label)
ax.set_title('Günlük Ortalama Tüketim: COVID Karşılaştırması', fontsize=12)
ax.set_xlabel('Yılın Günü')
ax.set_ylabel('MWh')
ax.legend()
ax.grid(True, alpha=0.3)

# Alt: Mart-Mayıs 2020 vs 2019 farkı
ax = axes[1]
for label, year in [('2019 (Referans)', 2019), ('2020 (COVID)', 2020)]:
    ydata = df[(df['Year'] == year) & (df.index.month.isin([3, 4, 5]))]
    daily = ydata.resample('D')[target].mean()
    ax.plot(daily.index, daily.values, alpha=0.8, linewidth=2, label=label)
ax.set_title('Mart-Mayıs Günlük Tüketim: COVID Etkisi', fontsize=12)
ax.set_xlabel('Tarih')
ax.set_ylabel('MWh')
ax.legend()
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.tight_layout()
plt.savefig(fig_dir + '11_covid_effect.png', dpi=150)
plt.close()

# --- Şekil 12: En düşük ve en yüksek tüketim günleri ---
fig, axes = plt.subplots(2, 1, figsize=(16, 8))

# En yüksek günler
daily_sum = df.resample('D')[target].sum().sort_values(ascending=False)
top10_days = daily_sum.head(10)
ax = axes[0]
colors = plt.cm.Reds(np.linspace(0.6, 1.0, 10))
ax.barh(range(10), top10_days.values, color=colors, edgecolor='darkred')
ax.set_yticks(range(10))
ax.set_yticklabels([d.strftime('%d %b %Y') for d in top10_days.index])
ax.set_title('En Yüksek Tüketimli 10 Gün (Günlük Toplam)', fontsize=12)
ax.set_xlabel('MWh (günlük toplam)')
ax.invert_yaxis()

# En düşük günler
bottom10_days = daily_sum.tail(10).sort_values()
ax = axes[1]
colors = plt.cm.Blues(np.linspace(0.6, 1.0, 10))
ax.barh(range(10), bottom10_days.values, color=colors, edgecolor='darkblue')
ax.set_yticks(range(10))
ax.set_yticklabels([d.strftime('%d %b %Y') for d in bottom10_days.index])
ax.set_title('En Düşük Tüketimli 10 Gün (Günlük Toplam)', fontsize=12)
ax.set_xlabel('MWh (günlük toplam)')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(fig_dir + '12_extreme_days.png', dpi=150)
plt.close()

print("\n" + "=" * 80)
print(f"GÖRSELLEŞTİRMELER KAYDEDİLDİ: {fig_dir}")
print(f"Toplam 12 grafik oluşturuldu.")
print("=" * 80)

# ============================================================================
# ÖZET RAPOR
# ============================================================================
print("\n" + "=" * 80)
print("ÖZET BULGULAR")
print("=" * 80)
print(f"""
1. VERİ KAPSAMI
   - {len(df):,} saatlik veri
   - {df.index.min().strftime('%d.%m.%Y')} - {df.index.max().strftime('%d.%m.%Y')} ({8.5} yıl)
   - Eksik veri: {missing} saat

2. TÜKETİM PROFİLİ
   - Ortalama saatlik: {df[target].mean():,.0f} MWh
   - Yıllık toplam ~: {yearly['sum'].mean()/1_000_000:,.2f} TWh
   - Pik saat: {peak_hour}:00 ({hourly_profile.loc[peak_hour, 'mean']:,.0f} MWh)
   - Dip saat: {dip_hour}:00 ({hourly_profile.loc[dip_hour, 'mean']:,.0f} MWh)
   - Haftasonu/Haftaiçi: %{100*we_mean/wd_mean:.1f}

3. MEVSİMSELLİK
   - En yüksek sezon: {seasonal['mean'].idxmax()} ({seasonal['mean'].max():,.0f} MWh)
   - En düşük sezon: {seasonal['mean'].idxmin()} ({seasonal['mean'].min():,.0f} MWh)
   - Yaz/Kış oranı: %{100*seasonal.loc['Yaz','mean']/seasonal.loc['Kış','mean']:.1f}

4. BÜYÜME
   - Yıllık ortalama büyüme: %{yearly['YoY_Growth'].mean():.1f}
   
5. ÖZEL ETKİLER
   - COVID 2020: %{pct_change_covid:+.1f} değişim
   - En yüksek gün: {top10_days.index[0].strftime('%d.%m.%Y')} ({top10_days.iloc[0]/1000:,.1f} GWh)
   - En düşük gün: {bottom10_days.index[0].strftime('%d.%m.%Y')} ({bottom10_days.iloc[0]/1000:,.1f} GWh)
""")


# GDZ STLF — Uygulama Planı (Execution Plan)
Hedef: **T+25:T+48 (day-after-tomorrow) MAPE ≈ %2**, 365 günlük rolling backtest üzerinden doğrulanmış.
Bu doküman [METHODOLOGY_PLAN.md](METHODOLOGY_PLAN.md)'nin "ne yapılacağını", kod taramasında bulunan somut bug/gap'lere göre "hangi sırayla ve nasıl" yapılacağına çeviriyor. Bir AI agent'a (Claude Code, Cursor vb.) doğrudan verilebilecek şekilde yazıldı — her faz bağımsız çalıştırılabilir, DoD (Definition of Done) ile bitiyor.

**Kritik kural**: Hiçbir faz, bir önceki fazın DoD'si geçmeden başlamamalı. Faz 0 (bug fix) atlanırsa sonraki hiçbir sonuç güvenilir değildir.

---

## FAZ 0 — Kritik Bug Fix'ler (yarım gün, HER ŞEYDEN ÖNCE)

### 0.1 Calendar date/Timestamp mismatch bug (EN KRİTİK)
**Dosya**: [src/calendar_features.py](src/calendar_features.py) — `add_calendar_features()` fonksiyonu, ~satır 200.

**Sorun**: `dates = df.index.normalize()` → `pandas.Timestamp` listesi üretiyor. `build_holiday_calendar()` ise dict key'lerini `datetime.date` olarak üretiyor. `cal.get(pd_timestamp)` bir `datetime.date` sözlüğünde **asla eşleşmiyor** (Python'da `date == datetime` her zaman `False`). Sonuç: `Ramazan_Bayram`, `Kurban_Bayram`, `Is_Ramadan`, `Is_Sahur`, `Milli_Bayram`, `Yilbasi`, `Secim_Gunu`, `weekday_after_bayram`, `is_religional_holiday`, `OzelGun_Adi` — **8 yıllık veride tamamen 0 / 'Normal'**. Bu kolonlar aynı zamanda [src/chronos_bridge.py](src/chronos_bridge.py) FUTURE_KNOWN listesine ham haliyle kopyalanıyor, yani Chronos da bu bilgilerden mahrum.

**Fix**:
```python
dates = df.index.map(lambda ts: ts.date())   # Timestamp -> datetime.date
```
`cal_series = pd.Series([cal.get(d) for d in dates], index=df.index)` satırındaki `dates` kullanımını bu şekilde değiştir. Aynı dosyada `weekday_after_bayram`, `before_yilbasi`, `weekday_after_yilbasi`, seçim günleri bloklarında da `d = ts.normalize()` / `dates == ed` gibi Timestamp-vs-date karşılaştırmaları var — hepsini tarayıp tutarlı hale getir (`.date()` kullan).

**DoD**:
- `python build_dataset.py --weather --save` yeniden çalıştırıldığında `df['Ramazan_Bayram'].sum() > 0`, `df['Milli_Bayram'].sum() > 0`, `df['Is_Ramadan'].sum() > 0` olmalı.
- 2023-04-21/22 (Ramazan Bayramı arifesi/1. gün) gibi bilinen bir tarihte `OzelGun_Adi` "Normal" değil, doğru bayram adını göstermeli.
- Aşağıdaki hızlı doğrulama scriptini çalıştır ve sonucu kaydet:
```python
import pandas as pd
df = pd.read_parquet('Output/GDZ_PREPARED.parquet')
assert df['Ramazan_Bayram'].sum() > 0, "Bug hala var!"
print("Holiday flags OK:", df[['Ramazan_Bayram','Kurban_Bayram','Milli_Bayram','Is_Ramadan']].sum())
```

### 0.2 `get_median` yanlış quantile dönüyor
**Dosya**: [src/chronos_manager.py:186-193](src/chronos_manager.py:186)

**Sorun**: `q_idx = 4` hardcoded, 9-quantile ([0.1..0.9] step 0.1) varsayıyor. Test scriptleri (`test_backtest.py`, `test_chronos.py`, `test_cov_comparison.py`) `quantile_levels=[0.1, 0.5, 0.9]` (3 eleman) ile çağırıyor → `shape[1]=3 > 4` False → fallback `pred[:, 0]` = **q0.1 döndürülüyor, medyan değil**. Bugüne kadar bu üç scriptten çıkan her MAE/MAPE sayısı sistematik olarak düşük tahmine dayalı ve güvenilmez.

**Fix**: Quantile index'i sabit sayı yerine `quantile_levels` listesinden dinamik bul:
```python
def get_median(self, pred: np.ndarray, quantile_levels: list = None) -> np.ndarray:
    if pred.ndim == 1:
        return pred
    if quantile_levels is not None and 0.5 in quantile_levels:
        q_idx = quantile_levels.index(0.5)
        return pred[:, q_idx]
    # fallback: orta kolon
    return pred[:, pred.shape[1] // 2]
```
`evaluate_horizon` ve `backtest` içindeki tüm `get_median(...)` çağrılarını `quantile_levels` parametresini geçirecek şekilde güncelle.

**DoD**: `quantile_levels=[0.1,0.5,0.9]` ile çağrıldığında `get_median` ikinci kolonu (index 1) döndürmeli. Birim test ekle: 3 farklı quantile_levels konfigürasyonuyla (`[0.5]`, `[0.1,0.5,0.9]`, `[0.1..0.9] step 0.1`) doğru index seçildiğini assert et.

### 0.3 Dead config temizliği / netleştirme
`ENABLE_HOLIDAY_LAG_CLEAN`, `ENABLE_HOLIDAY_SUBSTITUTION` config'de `True` ama hiçbir yerde kullanılmıyor. `MAX_TRAIN_SIZE`, `NUM_OF_SPLITS`, `TEST_SIZE` de tanımlı ama tüketilmiyor. Bu fazda sadece **not düş** — Faz 1 ve Faz 3'te gerçek implementasyona bağlanacaklar, o zaman "dead" olmaktan çıkacaklar.

**DoD**: Faz 0 bitince `git diff`/değişiklik özeti çıkar, 0.1 ve 0.2'nin gerçekten etkili olduğunu yukarıdaki assert'lerle kanıtla.

---

## FAZ 1 — 365-Fold Rolling Backtest Çerçevesi (1 gün)

Şu an `GDZChronosPipeline.backtest()` sadece serinin **son ~10-20 gününden** geriye doğru fold alıyor. Config'de tanımlı `NUM_OF_SPLITS=365`, `TEST_SIZE=48`, `MAX_TRAIN_SIZE=22000` hiç kullanılmıyor. Kullanıcının "365 gün %2 MAPE" hedefini doğrulamak için **gerçek** bir walk-forward çerçeve şart.

**Yapılacak**: `src/backtest_framework.py` (yeni dosya) — origin listesi üret:
```python
# Test dönemi: config'den DATA_END_DATE'e göre son NUM_OF_SPLITS gün
# Her origin: bir önceki günün son saati (T=0), tahmin T+1:T+48
origins = pd.date_range(end=panel.index[-1] - pd.Timedelta(hours=48),
                         periods=NUM_OF_SPLITS, freq='D')
```
Her origin için:
1. `context = panel.loc[:origin]`, `MAX_TRAIN_SIZE` ile sınırla (concept drift için eski veriyi at).
2. `WARMUP_PERIOD` kontrolü (lag'lerin dolu olduğu ilk noktadan sonra başla).
3. Tahmin üret (bu fazda sadece Chronos, Faz 2'den sonra GBDT+ensemble de eklenecek).
4. Actual ile karşılaştır, fold sonucunu (T1_MAE, T2_MAE, T1_MAPE, T2_MAPE, wQL, CRPS) kaydet.
5. Tüm foldları tek bir DataFrame'de topla, `Output/BACKTEST_RESULTS.parquet` olarak kaydet.

**Segment kırılımı** (planın 8.3'ü): saatlik MAE profili, mevsim, haftaiçi/haftasonu, tatil vs normal, sıcaklık segmenti, T+1 vs T+2 improvement ratio — hepsi bu fold tablosundan groupby ile üretilebilir olmalı.

**Performans notu**: 365 fold × Chronos-2 forward pass (~3-5 sn/fold rapor edilmiş) ≈ 20-30 dakika, GPU varsa. CPU'da çok daha uzun sürebilir — GPU kullanılabilirliğini kontrol et, yoksa fold sayısını düşürüp (örn. 90 gün) kademeli genişlet.

**DoD**:
- `Output/BACKTEST_RESULTS.parquet` en az 300+ fold içeriyor.
- Konsola/rapora şu üçü basılıyor: genel T2 MAE, T2 MAPE, T2 wQL.
- Segment kırılımı (saat/mevsim/tatil) tablo olarak üretiliyor.
- Bu fazın çıktısı, sonraki tüm fazların "önce/sonra" kıyaslama referansı (baseline) olacak — mutlaka saklanmalı.

---

## FAZ 2 — GBDT T1/T2 Modelleri (Horizon-Farkında Feature Engineering) (2-3 gün)

### 2.1 Neden mevcut 115 kolon doğrudan kullanılamaz
[build_dataset.py](build_dataset.py)'deki tüm lag/rolling/A-family feature'ları **satırın kendi zaman damgasına göre** `shift(k)` ile hesaplanıyor, bir forecast origin'e göre değil. T+1 satırları için sorun yok. Ama T+25:T+48 satırlarında `Lag24h`, `Load_Chg_24h` (shift 24/48), `Mean_Last_3_Days_Same_Hour` (shift 24/48/72) gibi pek çok feature **forecast anında henüz gerçekleşmemiş** veriye dayanıyor (leakage). Doğrulama: `GDZ_Dagitilan_Enerji_MWh_Lag24h` ile `Lag25h` arası korelasyon 0.97, `Lag26h` 0.90, `Lag27h` 0.80 — bunlar T+2 bağlamında farklı bir anlam taşımıyor, sadece gürültü/collinearity ekliyor.

### 2.2 GBDT-T1 (Saatler 1-24)
Feature set: `Lag1h/2h/3h/6h/12h/24h`, `Rolling_*_3h/24h`, actual weather (`IZMIR/MANISA/GDZ_Mean_*`), calendar (Faz 0 sonrası doğru), Chronos T1 median/q10/q90 (Faz 2.4'te eklenecek).

Bu horizon zaten en kolay parça — asıl efor T2'ye gitmeli.

### 2.3 GBDT-T2 (Saatler 25-48) ★ ANA ODAK
**Yeni feature'lar** (planın 5.2'sinde tarif edilmiş ama kodda yok — şimdi yaz):

```python
# src/build_dataset.py'ye eklenecek yeni metod: add_t2_features()
Lag168h, Lag336h, Lag504h                    # zaten var, T2-güvenli
Mean_3_Weeks_Same_Hour = (Lag168h+Lag336h+Lag504h)/3   # YOK, ekle
Last_Workday_Lag_T2                           # T+2 için iş günü lag'ı, YOK, ekle
```

**Kritik**: Bu feature'lar mevcut satır-bazlı `build_dataset.py` pipeline'ına DEĞİL, origin-bazlı bir slicing katmanına ihtiyaç duyuyor. Önerilen yaklaşım: [src/chronos_bridge.py](src/chronos_bridge.py)'deki `slice_for_prediction`/`panel_slice_to_predict_frames` mantığını GBDT tarafına da taşı — her origin için "bu origin'den T+25:T+48'e bakıldığında hangi lag'ler gerçekten biliniyor" sorusunu garanti altına alan bir feature-builder yaz (`src/gbdt_features.py`, yeni dosya).

**Chronos → GBDT köprüsü** (şu an hiç yok, en yüksek ROI eklenti):
```python
Chronos_T2_median, Chronos_T2_q10, Chronos_T2_q90   # Faz 1 backtest çıktısından
Chronos_T2_q50_minus_Lag168h                          # Chronos vs seasonal-naive farkı
```
Bunun için Faz 1'in backtest loop'u her origin'de Chronos tahminini de saklamalı ki GBDT eğitiminde feature olarak kullanılabilsin (walk-forward tutarlılığı: GBDT eğitim setindeki her satır için kullanılan Chronos tahmini, o satırın kendi origin'inden üretilmiş olmalı, gelecekten sızma olmamalı).

**Weather_FC_T2**: Faz 2.5'e bağlı (aşağıda) — forecast weather olmadan bu feature "actual" ile doldurulacak ve optimist kalacak, ama iskeleti şimdiden kur.

### 2.4 Model konfigürasyonu
METHODOLOGY_PLAN.md 5.3'teki XGBoost/LightGBM/CatBoost hiperparametrelerini başlangıç noktası olarak kullan. Weekend split (`ENABLE_WEEKEND_SPLIT_LGBM/XGB` — bu config anahtarları da yok, ekle) — haftaiçi/haftasonu için ayrı model, EDA'da haftasonu/haftaiçi oranı zaten ölçülmüştü (eda_gdz.py çıktısına bak).

### 2.5 Weather Forecast API entegrasyonu (paralel yapılabilir)
**Yeni dosya**: `src/weather_fc_fetch.py` — Open-Meteo Forecast API (`https://api.open-meteo.com/v1/forecast`, `forecast_days=3`). `src/weather_fetch.py`'deki `fetch_single_point`/aggregation mantığını kopyala, archive yerine forecast endpoint'e bağla. Çıktı: `Output/GDZ_WEATHER_FC.parquet`.

**Neden şart**: Forecast weather olmadan backtest sonuçları "actual" hava ile optimist kalır (look-ahead bias — METHODOLOGY_PLAN.md 11.3.1). Production'da gerçek 2-günlük hava tahmini kullanılacağı için, backtest'in de bunu simüle etmesi lazım — yoksa %2 hedefi kağıt üzerinde tutar, production'da tutmaz.

**DoD (Faz 2)**:
- `src/gbdt_features.py` origin-bazlı, horizon-farkında feature builder — T1 ve T2 için ayrı çıktı.
- GBDT-T1 ve GBDT-T2 modelleri Faz 1'in backtest çerçevesinde eğitilip test ediliyor (walk-forward, data leakage yok — bunu bir "leakage testi" ile kanıtla: T2 feature setinde origin'den sonraki hiçbir timestamp'e referans olmadığını assert et).
- A/B: GBDT-only vs Chronos-only vs (henüz naive) toplam — T2 MAE karşılaştırması tablo halinde.
- `Output/GDZ_WEATHER_FC.parquet` üretiliyor, GBDT-T2 ve Chronos future_df'i gerçek forecast ile besleniyor (opsiyonel: forecast yoksa actual ile fallback, ama loglanmış "optimistic mode" uyarısıyla).

---

## FAZ 3 — Adaptive Stacking (1-2 gün)

Rolling ridge stacking (planın 6. bölümü): her forecast origin için `y_final[h] = w_chronos[h]*chronos_pred[h] + w_gbdt[h]*gbdt_pred[h]`. Ağırlıklar son N fold'daki performansa göre güncellenir.

**Yapılacak**: `src/stacking.py` (yeni) — Faz 1'in backtest DataFrame'i üzerinde, her saat (0-47) için ayrı ridge regression; horizon-spesifik ağırlık profili (T+1:T+6 → Chronos ağırlıklı, T+25:T+48 → GBDT ağırlıklı, planın 6.2 tablosu).

**DoD**: Ensemble T2 MAE, hem Chronos-only hem GBDT-only'den daha iyi olmalı (planın 12. bölümündeki beklenti: ~%15-25 iyileşme). Değilse — stacking ağırlıklarını sabit/manuel tabloyla (ridge yerine) tekrar dene, sorun ridge'in overfit etmesi olabilir (365 fold küçük bir N, ridge'e regularization şart).

---

## FAZ 4 — Bias Correction (1-2 gün)

1. **Solar/PV bias**: `Solar_Shaving_Proxy = GHI × (1-cloud/100)` zaten var ([build_dataset.py](build_dataset.py) `add_solar_features`), ama (month, hour) lookup tablosu ve T+2 forecast GHI ile bias-correction katmanı yok — ekle.
2. **Holiday lag substitution**: Faz 0.1 düzeltildikten sonra artık mümkün — bayram günlerinde Lag24h/Lag168h'i en yakın normal iş gününün değeriyle değiştir (`ENABLE_HOLIDAY_LAG_CLEAN` config'i artık gerçek bir implementasyona bağlanacak).
3. **Post-holiday recovery multiplier**: `POST_HOLIDAY_MULTIPLIERS_T2` planın 7.3'ünde var, veriden (bayram sonrası 1-3 gün ortalama sapma) türet, sabit sayı olarak yazma — GDZ'nin kendi verisinden hesapla.

**DoD**: Her bias katmanını aç/kapat A/B testi, T2 MAE'ye etkisi tablo halinde raporlanmalı. Faydasız/zararlı katman varsa (örn. solar shaving GDZ'de İzmir güneş kapasitesi düşükse etkisiz kalabilir) kapalı bırakılabilir — kanıt şart, körlemesine tüm katmanları açma.

---

## FAZ 5 — Final Değerlendirme + Chronos İyileştirmeleri (2-3 gün)

### 5.1 Chronos kovaryat panelini genişlet
[src/chronos_bridge.py:17-33](src/chronos_bridge.py:17) FUTURE_KNOWN listesine ekle:
```python
"month", "day_of_year", "yil_sin", "yil_cos"   # şu an YOK — yıllık mevsimsellik sinyali eksik
```
**Neden**: 2048 saatlik (~85 gün) context bir önceki yılın aynı mevsimini kapsamıyor; Chronos yıl-içi konumunu şu an sadece sıcaklık üzerinden dolaylı tahmin ediyor. Doğrudan takvimsel sinyal ekleneli.

### 5.2 Context length deneyi
`CHRONOS_CONTEXT_LENGTH=2048` sabit — 4380 (6 ay) ve 8760 (1 yıl, model destekliyorsa) ile A/B yap. Trade-off: uzun context yıllık mevsimsellik + geçen yılın Ramazan'ını görür ama hız düşer.

### 5.3 Detrend/deseasonalize deneyi (opsiyonel, yüksek efor/yüksek potansiyel)
Ham seri yerine yıllık harmonik + trend çıkarılmış residual'ı Chronos'a verip tahmin sonrası geri ekleme — güçlü trend+mevsimsellik olan serilerde foundation modellerde bilinen bir teknik. Zaman kısıtlıysa Faz 6'ya ertelenebilir.

### 5.4 Tam sistem backtest + rapor
Faz 1'in 365-fold çerçevesinde artık **tam ensemble** (Chronos + GBDT-T1/T2 + stacking + bias correction) çalıştırılıyor. Rapor:
- T+1:T+24 MAE/MAPE, T+25:T+48 MAE/MAPE/wQL/CRPS (ana KPI)
- Segment kırılımı (saat, mevsim, tatil/normal, sıcaklık aralığı)
- Baseline karşılaştırması (Persistence, Seasonal Naive, Chronos-only, GBDT-only, Full Ensemble) — planın 8.4 tablosu
- Hedefe karşı: **T+25:T+48 MAPE < %2** — geçti/geçmedi net söylenmeli, geçmediyse hangi segment/dönemde (örn. bayram, kış pikleri) sapma büyük, oradan devam kararı.

**DoD**: `Output/GDZ_FINAL_ENSEMBLE.xlsx` raporu (config'de zaten `REPORT_FILENAME` tanımlı) üretiliyor, yukarıdaki tüm kırılımları içeriyor.

---

## Öncelik Sırası — Özet Checklist

- [ ] **0.1** Calendar date/Timestamp bug fix — kanıtla (Ramazan/Bayram flag'leri artık 0 değil)
- [ ] **0.2** `get_median` bug fix — kanıtla (birim test)
- [ ] **1** 365-fold rolling backtest çerçevesi + baseline sonuç kaydı
- [ ] **2.1-2.3** GBDT-T1/T2 origin-bazlı, leakage-free feature engineering
- [ ] **2.5** Weather forecast API entegrasyonu
- [ ] **2.4** GBDT-T1/T2 model eğitimi + A/B (Chronos vs GBDT vs mevcut baseline)
- [ ] **3** Adaptive stacking (rolling ridge, horizon-spesifik ağırlık)
- [ ] **4** Bias correction katmanları (solar, holiday, post-holiday) — her biri kanıtlı A/B ile
- [ ] **5.1-5.3** Chronos iyileştirmeleri (kovaryat genişletme, context deneyi, opsiyonel detrend)
- [ ] **5.4** Tam sistem 365-fold final backtest + rapor + hedef karşı değerlendirme

**Not**: Faz 2 ve Faz 2.5 (weather forecast) paralel yürütülebilir. Faz 3-4-5.1 kısmen paralel yürütülebilir ama hepsi Faz 1'in backtest çerçevesine bağımlı — o yüzden Faz 1 gerçek bir "hard blocker".

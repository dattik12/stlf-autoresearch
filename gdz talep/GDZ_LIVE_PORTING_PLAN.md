# GDZ Canlı Pipeline — Port Planı (ADM live → GDZ)

> Hazırlanma: 2026-07-07. Amaç: `adm live`'daki çalışan günlük teslim pipeline'ının
> **orkestrasyon + prod-sağlamlaştırma kabuğunu** GDZ'ye taşımak; GDZ'nin kendi
> (çoğu yerde daha ileri) motorunu korumak.
>
> Referanslar: `adm live/run_daily.py`, `adm live/config_live.py`, `adm live/pipeline/01..06`,
> `adm live/src/*`; `gdz talep/build_dataset.py`, `gdz talep/config.py`, `gdz talep/src/*`,
> `gdz talep/analysis/ADM_vs_GDZ_karsilastirma.md`.

## Alınan kararlar (2026-07-07)

1. **Mimari = B**: ADM'nin `run_daily` + 6-adım iskeleti + prod-infra'sı port edilir;
   GDZ'nin hava-forecast'ı (`fetch_all_gdz_forecast`), leakage-free `gbdt_features`'ı,
   `chronos_bridge`'i ve modelleri korunur. ADM'nin `DataManager` motoru **port edilmez**.
2. **Model seti = 3'lü GBDT + Chronos**: LGBM + CatBoost + XGB + Chronos + Ridge stacker.
   (Karşılaştırma dokümanı #1 önerisi: base-model çeşitliliği. CatBoost/XGB backtest
   kodu GDZ'de zaten var, canlıya taşınacak.)
3. **Kapsam = önce minimal**: Faz 0-5 uçtan uca çalışan günlük teslim. forecast_logger /
   scorecard / alert / OOF / model-archive Faz 6'da kademeli eklenir.

## Kritik keşifler (plan bunlara dayanıyor)

- **Günlük veri akışı zaten paylaşımlı**: `.../02_Alınan Veriler/gdz-adm live/talep/DD.MM/`
  içinde `DemandaBereket_Gediz_Daily.csv` var. ADM `src/data_scanner.py`'de
  `"gediz": "DemandaBereket_Gediz_Daily.csv"` mapping'i **zaten tanımlı** →
  GDZ ingest'i hardcoded `C:\Users\datti\talep` yerine `region="gediz"` ile bu tarayıcıya bağlanmalı.
- Aynı klasörde `gesgeneration_Gediz_Daily.csv` (GES = güneş üretimi) var → GDZ için
  gerçek PV sinyali kaynağı (ileride, Faz 6+).
- `Input/GDZ_MASTER.parquet` güncel: 2018-01-01 → 2026-07-06, 74.616 satır. Canlı büyüyen
  master (`Input/GDZ_MASTER.parquet`) ile backtest cache'i (`Output/GDZ_PREPARED.parquet`)
  ayrı — korunmalı (ADM master-korupsiyon olayının GDZ'de tekrarını önler).
- GDZ hedef/şema farkları: hedef `GDZ_Dagitilan_Enerji_MWh` (ham xlsx'te
  `GDZ- Dağıtılan Enerji (MWh)`), tekil `Tarih` datetime (Saat ayrı DEĞİL), takvim
  kolonları `Hour/Weekday/Month`, istasyonlar İZMİR(12)+MANİSA(7)=19 nokta.

## Dizin kararı

Yeni `gdz talep/live/` alt-klasörü: `config_live_gdz.py`, `run_daily.py`, `pipeline/01..06`.
Mevcut `gdz talep/src/` ve `gdz talep/Input/GDZ_MASTER.parquet` **yeniden kullanılır**
(ikinci repo/kopya yok). Alternatif: `adm live` ile tam simetri için sibling `gdz live/`
klasörü — ama master/modeller `gdz talep`'te olduğundan `gdz talep/live/` tercih edildi.

---

## Faz 0 — İskelet + config  (yarım gün)

- `live/config_live_gdz.py`: `adm live/config_live.py`'den türet, GDZ'ye çevir:
  - Yollar: `LIVE_DIR = gdz talep/live`, master = `../Input/GDZ_MASTER.parquet`,
    models = `../Output/Model`, weather cache = `../Output`, output = `live/output`.
  - `EDAS_ID="GDZ"`, `RAW_TARGET_COL="GDZ_Dagitilan_Enerji_MWh"`, `RAW_DATE_COL="Tarih"`
    (Saat kolonu yok — GDZ tekil datetime; adım kodları buna göre).
  - İstasyon listesi = `config.GDZ_WEATHER_POINTS` (19 nokta), GHI ağırlıkları GDZ (İZMİR/MANİSA).
  - Model params: GDZ mevcut LGB_PARAMS + CatBoost/XGB backtest paramları.
  - `LOG_ROOT = %LOCALAPPDATA%/gdz_live_logs` (OneDrive dışı, ADM ile aynı gerekçe).
- `live/run_daily.py`: `adm live/run_daily.py` kopyası; import yolları GDZ'ye.
- **DoD**: `python live/run_daily.py --dry-run` config'i yükleyip 01-03'e kadar hatasız gelir
  (adımlar henüz stub olabilir).

## Faz 1 — Ingest (01)  (yarım gün)

- `live/pipeline/01_ingest_actual.py`: mevcut `ingest_daily.py`'nin doğrulama/upsert
  mantığını ADM `01`'in kontratına sar.
  - Hardcoded `C:\Users\datti\talep` **kaldır** → `data_scanner.find_latest_csv/find_csv_for_date`
    + `region="gediz"` + paylaşımlı DD.MM klasörü. (`data_scanner.py`'yi GDZ src'e kopyala,
    zaten `gediz` mapping'i var.)
  - GDZ tekil-`Tarih` şemasını koru (ADM'nin Tarih+Saat ayrımını taşıma).
  - master upsert `Tarih` anahtarıyla (mevcut `append_to_master` mantığı).
- **DoD**: paylaşımlı klasördeki en güncel Gediz CSV `GDZ_MASTER.parquet`'e idempotent
  upsert; gap uyarısı çalışıyor; yanlış-yol durumunda net hata.

## Faz 2 — Hava tahmini (02)  (yarım gün)

- `live/pipeline/02_fetch_weather.py`: GDZ `weather_fetch.fetch_all_gdz_forecast`'ı sar.
  - Çıktı `Output/GDZ_WEATHER_FC.parquet` (mevcut) — 3 gün (T+0 lag kaynağı + T+1 + T+2).
  - `weather_history` upsert + günlük **archive overlay/backfill** guard'ı ekle (ADM 07-06
    olayı: bir istasyon boş dönünce NaN kalıcılaşıp pipeline durmuştu; 19 nokta = daha kırılgan).
  - GDZ'nin `historical-forecast-api` + `archive-api` ikilisi zaten var; asıl iş sarma + dayanıklılık.
- **DoD**: 19 nokta çekilir, il-ortalama + ağırlıklı GHI türetilir, forecast parquet yazılır;
  bir istasyon fail olsa da pipeline düşmez, eksik saat archive'dan tamamlanır.

## Faz 3 — Feature matrisi (03)  (1 gün)

- `live/pipeline/03_build_features.py`: büyüyen master + forecast hava'yı birleştir,
  GDZ `GDZDataPreparator`/`gbdt_features` ile canlı feature matrisi kur.
  - ADM'nin DataManager'a özgü `Saat 0→24` kayması + `dropna suppress` hack'i **taşınmaz**
    (GDZ tekil datetime index, o soruna sahip değil).
  - Tahmin penceresi (hedef=NaN, gelecek 48h) satırları hayatta kalmalı (final_cleanup'ın
    dropna'sı yalnız eğitim tarafına).
  - NaN guard: eğitim satırlarında NaN feature → pipeline dur (ADM 03 ile aynı).
- **DoD**: `feature_matrix.parquet` = geçmiş actual + 48h forecast satırı; eğitim NaN'i 0;
  Faz 0.1 takvim bug'ı (date/Timestamp mismatch) düzeltilmiş halde geliyor (bayram flag'leri > 0).

## Faz 4 — Tahmin (04) ★ en yoğun  (2 gün)

- `live/pipeline/04_predict_48h.py`: GDZ modellerini canlı "tüm-geçmişte-eğit → 48h tahmin"
  desenine bağla.
  - **3'lü GBDT**: LGBM + CatBoost + XGB — `gbdt_backtest.py`/`catboost_backtest.py`
    içindeki eğitim yollarını "tek origin, son güne kadar eğit, 48h predict" olacak şekilde ayıkla.
  - **Chronos**: `chronos_bridge` + `chronos_manager`; zero-shot ya da eğitilmiş
    `Output/Model/gdz_chronos_lora` (varsa adapter path'i config'e).
  - **T+2 recursive**: ADM'nin kolon-hardcoded `_recompute_lags_for_t2`'sini **KOPYALAMA**;
    GDZ `gbdt_features`'ın origin-bazlı `min_lag ≥ h_max` kuralını canlıya uyarla (daha temiz).
  - **Ridge stacker**: GDZ `stacking.py` (T1/T2 ayrı). Rolling ridge yeterli temiz OOF
    birikene kadar kalibre statik ağırlık köprüsü (ADM deseni).
  - **Chronos-çöktü fallback'i GÜRÜLTÜLÜ işaretle** (ADM'deki sessiz XGB-kopyası bug'ının
    GDZ'de tekrarını önle: `chronos_ok=False` + log.warning).
  - Model persist: her run `Output/Model/`'e kaydet (Faz 6'da archive/<run_id>).
- **DoD**: `raw_predictions.parquet` = 48h, 3 GBDT + Chronos + Ensemble kolonları; leakage
  testi (T2 feature setinde origin-sonrası timestamp referansı yok) geçer; Chronos fail
  senaryosu düzgün işaretlenir.

## Faz 5 — Post-process (05) + Teslim (06)  (1 gün)

- `live/pipeline/05_postprocess.py`: GDZ `bias_correction.py` + (varsa) holiday substitution.
  Katmanlar aç/kapat + delta loglama (ADM 05 iskeleti, GDZ kolon adları).
- `live/pipeline/06_deliver.py`: ADM `06` kopyası; T+2 gününü müşteri formatında yaz;
  kolon adlarını GDZ'ye çevir; sanity guard (7-gün band + düzlük + negatif/NaN — engellemez, flag).
- **DoD**: `output/<tarih>_forecast.xlsx` (T+2, 24 saat) + 48h arşiv parquet; sanity flag'leri çalışıyor.
  `python live/run_daily.py` uçtan uca hatasız, teslim dosyası üretiyor.

## Faz 6 — Prod-sağlamlaştırma (kademeli, 1-2 gün)

- [x] Faz 6.1 `run_context` (model archive/prune, run_id, manifest hash) — `live/src/run_context.py`
  (adm live/src/run_context.py'den port, config_live_gdz'ye bağlı), doğrulandı: uçtan uca
  `python run_daily.py` status="ok", `models/archive/<run_id>/` altında 3 GBDT modeli
  (LGBM/CAT/XGB, T2/yarın fit'i) + config_live_gdz.py snapshot + feature_matrix.parquet
  + manifest.json (model_versions hash'leri, chronos_adapter fingerprint) yazıldı.
- [x] Faz 6.2 `forecast_logger` (LOCALAPPDATA parquet append + DuckDB view + günlük zip yedek) —
  `live/src/forecast_logger.py` (adm live/src/forecast_logger.py'den port), doğrulandı: uçtan uca
  `python run_daily.py` status="ok", `forecast_log_v` (48 satır, T1/T2, tüm model tahminleri +
  day_type/flag_holiday doğru), `actuals_log_v` (720 satır, y_actual D+1 + wx_temp/ghi_actual D+6
  dalgası), DuckDB view'lar ve günlük zip yedeği (`gdz_logs_<tarih>.zip`) doğru oluştu.
- [ ] Faz 6.3 `oof_feedback` (dün tahmini vs bugün actual → rolling ridge beslemesi).
- [ ] Faz 6.4 `scorecard` + `check_alerts` (robust-z, kapsam eksikliği).
- [ ] Faz 6.5 Gerçek backtest ile ensemble ağırlık kalibrasyonu.
- [ ] Faz 6.6 GDZ Chronos LoRA adaptörünün izole pilotla doğrulanması.
- [ ] UI (`ui/` — tab'lar) en son, opsiyonel.
- (Araştırma) GES `gesgeneration_Gediz_Daily.csv` → PV bias sinyali.

### Faz 6.2 uygulama notu — "src." paket adı çakışması (bulundu, düzeltildi)

Faz 6.1'de `live/src/` klasörü oluşturulunca (run_context.py için), `live/` dizininin
KENDİSİ artık "src" adında bir alt-klasöre sahip oldu. `pipeline/01_ingest_actual.py`
ROOT=`live/` iken kendi `sys.path.insert(0, str(ROOT))` çağrısını (config_live_gdz için
gerekli) run_daily.py'nin daha önce eklediği `gdz talep/` yolunun ÖNÜNE geçirdiği için,
`from src.data_scanner import ...` artık YANLIŞLIKLA `live/src`'i "src" paketi sanıp
oraya bakıyordu (data_scanner.py orada yok → ImportError). Diğer pipeline script'leri
(02/03/04) kendi `sys.path.insert` sıralarında `ROOT.parent` (gdz talep/) çağrısını
`ROOT`'tan (live/) SONRA yaptığı için bu sorunu yaşamıyordu — sadece 01 farklı sırayla
yazılmıştı. Düzeltme: 01'de `from src.data_scanner import ...` yerine `from data_scanner
import ...` (bare) + `gdz talep/src/`'i doğrudan RAW path olarak ekleyen bir
`sys.path.insert` — ADM'nin run_context/forecast_logger için zaten kullandığı "bare
import" deseniyle aynı, "src." paket ismine hiç bağımlı olmadığı için kalıcı olarak
çakışmaya kapalı. **Ders**: gdz talep/live altında yeni bir `src/` alt-klasörü
oluşturulduğunda, "from src.X import" kullanan HER pipeline script'inin sys.path
sırası tekrar kontrol edilmeli.

### Faz 6.1 uygulama notu — LightGBM Unicode yol bug'ı (bulundu, düzeltildi)

`04_predict_48h.py`'de T2 (yarın, müşteri-teslim) fit'lerini `run_context.archive_models`'ın
kopyalayabilmesi için diske yazarken, `LGBMRegressor.booster_.save_model(path)` OneDrive'ın
Unicode/boşluklu yol adında ("İletişim sitesi", "çağatay" vb.) **"Model file ... is not
available for writes"** hatasıyla patlıyor (LightGBM'in C-seviyesi fopen'ı). ADM'nin
`src/lightgbm_manager.py`'si bu sorunu zaten `model_to_string()` + Python'ın kendi
`open(..., encoding='utf-8')`'ı ile çözmüştü — aynı çözüm GDZ'nin `_save_gbdt_model()`'ına
uygulandı. CatBoost/XGBoost'un Python-seviyesi `.save_model()`'i bu sorunu yaşamıyor
(doğrudan `.save_model(path)` çalıştı).

---

## İnce ayar / riskler (her fazda dikkat)

- **Kolon-ismi çevirisi**: `Saat`↔`Hour`, hedef kolon, weather `_actual`/`_fc` sonekleri,
  `GHI_ADM_Weighted`↔`GHI_GDZ_Weighted`. ADM 04/05'teki hardcoded kolon adları GDZ'ye birebir
  taşınırsa **sessizce çalışır, yanlış sonuç verir** — her adımda kontrol.
- **Recursive lag**: ADM'nin elle-yazılmış recompute'u yerine GDZ origin-bazlı kural (daha az hata).
- **weather_history dayanıklılığı**: 19 nokta, archive-backfill guard'ı baştan koy.
- **Model persist**: GDZ modelleri backtest loop içinde eğitiliyor; canlıda eğit-kaydet-arşivle deseni gerek.
- **master ayrımı**: canlı `Input/GDZ_MASTER.parquet` backtest script'lerince ASLA üzerine yazılmamalı.
- **Chronos sessiz-fallback**: ADM'de üretimi kirleten bug — GDZ'de baştan gürültülü işaretle.

## Faz sıralama özeti

- [x] Faz 0  config_live_gdz + run_daily iskelet — `live/config_live_gdz.py`, `live/run_daily.py`, stub 01-06
- [x] Faz 1  01 ingest → paylaşımlı DD.MM + region="gediz" — `live/pipeline/01_ingest_actual.py`, doğrulandı (idempotent upsert, master 74616 satır)
- [x] Faz 2  02 hava forecast sarma + backfill guard — `live/pipeline/02_fetch_weather.py`, GERÇEK /v1/forecast (Historical-Forecast-API DEĞİL) + GDZ_WEATHER.parquet backfill; doğrulandı (72h forecast + 10 gün backfill)
- [x] Faz 3  03 canlı feature matrisi (GDZ motoru) — `live/pipeline/03_build_features.py`, doğrulandı (74184 satır, 72 tahmin penceresi, 115 feature, NaN guard OK)
- [x] Faz 4  04 3-GBDT + Chronos + stacker + leakage-free T2  ★ — `live/pipeline/04_predict_48h.py`, doğrulandı (LGBM+CatBoost+XGB+Chronos zero-shot, T2 ensemble ortalama 2555 MWh, günlük profil makul)
- [x] Faz 5  05 bias + 06 teslim + sanity — `live/pipeline/05_postprocess.py` (pass-through, bkz. not), `live/pipeline/06_deliver.py`, doğrulandı (sanity OK, xlsx üretildi)
- [ ] Faz 6  prod-infra (logger/scorecard/OOF/archive/UI) kademeli (sırada)

**`python live/run_daily.py` UÇTAN UCA ÇALIŞIYOR (status: "ok")** — 2026-07-07'de tam
canlı koşu doğrulandı: 01(ingest)→02(hava)→03(feature)→04(3GBDT+Chronos)→05(postprocess)→06(teslim xlsx).

### Faz 4-5 uygulama notları

- **GDZ T1/T2 terminolojisi ADM'nin T+1/T+2'siyle KARIŞTIRILMAMALI**: origin=son
  actual saat (dün 23:00). GDZ'nin "T1" (h=1-24) = BUGÜN (recursive ara adım,
  müşteriye teslim edilmez). GDZ'nin "T2" (h=25-48) = YARIN = ADM'nin "T+2"
  müşteri-teslim kavramının karşılığı. `backtest_framework.py`'nin "origin=bir
  önceki günün son saati" tasarımı canlı origin (dün 23:00) ile birebir örtüşüyor
  — GDZ'nin araştırma T1/T2 ikili tasarımı (sadece 48h ufuk) ADM'nin 3-kademeli
  (bugün/yarın/öbürgün) recursive'inden FARKLI ama canlı teslim ihtiyacıyla
  (tek gün: yarın) tam uyumlu, üçüncü bir "öbürgün" bloğuna gerek yok.
- **GDZ'nin backtest script'leri (`gbdt_backtest.py`, `catboost_backtest.py`)
  zaten "test penceresinden ÖNCE bir kez eğit, tüm origin'i batch tahmin et"
  deseni kullanıyor** — canlıda TEK origin için ekstra uyarlama gerekmedi,
  doğrudan aynı `build_t1_dataset`/`build_t2_dataset`/`apply_recursive_substitution`
  (`src/gbdt_features.py`) reuse edildi.
- **XGB için GDZ'de araştırma kodu YOKTU** (sadece LGBM+CatBoost backtest vardı) —
  `XGB_PARAMS` `04_predict_48h.py` içinde YENİ tanımlandı (LGB_PARAMS/CAT_PARAMS ile
  benzer karmaşıklıkta, n_estimators~1000/lr=0.03/depth~6). Research tarafında
  hiç backtest edilmedi — Faz 6/ayrı bir turda GDZ'nin 365-fold çerçevesinde
  doğrulanmalı.
  - **Kalibrasyon/gerçek backtest henüz YOK.** T1 proxy = 4 modelin eşit
  ortalaması; T2 ensemble = GDZ `stacking.py`'nin validated `fallback_mode="avg"`
  felsefesiyle basit ortalama + bayram-routing (sadece-GBDT, validated bulgu:
  T2 MAPE 2.477→2.409). Rolling Ridge (OOF tabanlı) Faz 6'da, yeterli temiz
  OOF geçmişi birikince eklenecek.
- **Chronos zero-shot kullanıldı, GDZ'nin kendi `gdz_chronos_lora` adaptörü
  KULLANILMADI** — `chronos_manager.py`'nin kendi notu: "GDZ tamamen farklı
  şirket/bölge/kovaryat şeması kullandığı için doğrudan aktarım GARANTİ DEĞİL,
  izole pilot ile doğrulanmadan production'a alınmamalı." Adaptör dosyaları
  (`Output/Model/gdz_chronos_lora/`, gerçek 19MB safetensors) mevcut ama
  Faz 6+'da ayrı bir izole pilotla doğrulanana kadar `CHRONOS_ADAPTER_PATH=None`.
- **Bias correction (holiday multiplier) KAPALI** — `python src/bias_correction.py`
  çalıştırılıp gerçek A/B sonucu görüldü: hem post-holiday recovery hem
  during-holiday correction GDZ'nin 8 yıllık geçmişinde **KÖTÜLEŞTİRİYOR**
  (MAPE 2.41%→2.45% / 2.41%→2.61%, VERDICT: KOTULESTIRDI). PLAN.md'nin kendi
  kuralı ("kanıt şart, körlemesine açma") gereği `05_postprocess.py` şu an
  pass-through.

### Faz 0-3 uygulama notları (kod yazılırken çıkan gerçek sorunlar)

- **LIVE_DATA_DIR yol hatası**: `GDZ_ROOT.parent.parent` yeterli değil — GDZ_ROOT
  (`gdz talep/`) ADM'nin `adm live/`sine göre bir dizin daha derin (`live/` alt
  klasörü var). Doğrusu `GDZ_ROOT.parent.parent.parent / "02_Alınan Veriler" / ...`.
- **Gerçek forecast vs Historical-Forecast-API**: GDZ'nin mevcut `weather_fetch.fetch_forecast_point`
  (Historical-Forecast-API) canlı T+1/T+2 için KULLANILAMAZ — geçmiş tarihler için
  arşivlenmiş forecast döner. `02_fetch_weather.py` kendi `_fetch_point` fonksiyonunu
  gerçek `https://api.open-meteo.com/v1/forecast` ile tanımladı (ADM 02 deseniyle aynı).
  `_aggregate_weather_by_province` (src/weather_fetch.py) generic olduğu için reuse edildi.
- **GDZ_MASTER.parquet'te 28285 satır Excel floating-point hatası** (`10:59:59.999`
  yerine `11:00:00` olması gereken timestamp'ler) — `build_dataset.GDZDataPreparator.load_raw()`
  bunu `.round('h')` ile düzeltiyordu ama GDZ_MASTER bu düzeltme OLMADAN seed edilmiş.
  `03_build_features.py` bunu OKUMA ANINDA (`master.index.round("h")` + `groupby(level=0).mean()`,
  dosya değiştirilmeden) düzeltiyor — düzeltmeden NaN guard 2134 hücre NaN ile patlıyordu.
- **GDZDataPreparator.final_cleanup()'ın dropna()'sı KULLANILMADI** — tahmin penceresi
  (hedef=NaN) satırları silerdi. Yerine `_final_cleanup_no_dropna()` (COLS_TO_DROP +
  WARMUP_PERIOD kırpma, dropna yok, NaN guard sadece train_mask'te) yazıldı.
- Test komutları: `python live/pipeline/01_ingest_actual.py`, `02_fetch_weather.py`,
  `03_build_features.py` tek tek; `python live/run_daily.py --dry-run` uçtan uca (01-03 gerçek).

# STLF-LAB — Model Geliştirme Kampanya Sistemi (yaşayan plan, v1)

> **Bu doküman bir AI agent'ın sıfır bağlamla devralıp işletebileceği şekilde yazılmıştır.**
> Tek doğruluk kaynağı budur (lab için). Onay: 2026-07-15 (kullanıcı, laptop 1 oturumu).
> Köken: MODEL_AUDIT_VE_OPTIMIZASYON_PLANI_2026-07-13.md'nin F1.B/F2 hattı bu sisteme
> devredildi — o doküman CANLI taraf için geçerliliğini korur (K0/K1 governance).

---

## §A — AGENT PROTOKOLÜ

1. §C Durum Panosu'ndan durumu `HAZIR` olan en öncelikli fazı seç, §P spesifikasyonunu uygula.
2. Her faz bitişinde §C'yi güncelle + §H'ye tarihli satır ekle (append-only).
3. **Kampanya round'ları başladığında** (P6 sonrası) agent'ın uyacağı anayasa
   `campaign/program.md`'dir — o dosya bu planın P5 fazında doğar.
4. Laptop 2'de konsol kodlaması cp1254 — her Python koşusunda `PYTHONUTF8=1` şart
   (setx ile kalıcılaştır). Uzun koşularda çıktı DOSYAYA yönlendirilir.
5. Canlı OneDrive repolarına ve `%LOCALAPPDATA%\{adm,gdz}_live_logs`'a ASLA yazma —
   lab tamamen izole (`C:\dev\stlf-lab`). Terfi yolu §P7'dir, kestirme yok.

## §B — DEĞİŞMEZ KURALLAR

- **L0 — Eval kilidi**: `campaign/eval_protocol.py`, split JSON'ları ve veri pipeline
  dosyaları kampanya agent'ının YAZMA-YASAKLI listesindedir. Her round başında hash
  kontrolü; hash değiştiyse round GEÇERSİZ.
- **L1 — Locked holdout izolasyonu (Hakem deseni)**: locked fold verisi/skorları
  kampanya agent'ına HİÇBİR biçimde gösterilmez. Değerlendirme ayrı "Hakem script"
  (`campaign/judge.py`) tarafından yapılır; agent'a yalnızca `GEÇTİ/KALDI` döner —
  kesin MAPE bile verilmez. Kampanya başına maks 5 hakem bakışı (sayaç ledger'da).
- **L2 — Atomiklik**: 1 hipotez = 1 değişiklik. Çoklu değişiklik içeren diff reddedilir.
- **L3 — Fast-fail**: diff sandbox'a uygulandıktan sonra, fold koşusundan ÖNCE
  `python -m py_compile <değişen dosyalar>` + hedef modülün import smoke'u. Hata →
  compute harcamadan agent'a "SyntaxError/ImportError" geri bildirimi.
- **L4 — Senkron koşucu**: kampanya motoru v1'de TEK-THREAD (DuckDB tek-yazıcı).
  Paralellik ancak ledger yazımı kuyruklandıktan sonra düşünülür.
- **L5 — Chronos compute politikası**: Chronos retrain/inference AĞIR (CUDA'da bile).
  GBDT tek-model kampanyalarında Chronos HİÇ KOŞULMAZ (fold koşusu yalnızca hedef
  modeli eğitir). Chronos'un kendi kampanyası: düşürülmüş rung bütçeleri
  (rung0 ~8-10 fold, rung1 ~40) + öncelik replay-ucuz deneylere (covariate seti,
  context length, quantile seçimi loglanmış çıktılar üzerinden).
- **L6 — SHAP bütçesi**: TreeSHAP interventional modda background = K-Means/rastgele
  100-200 satırlık temsilci örneklem; asla tam eğitim seti değil.
- **L7 — Basitlik kriteri**: kabul = ΔMAPE > τ **VE** karmaşıklık bütçesi içinde
  (diff ≤ ~50 satır, feature sayısı net artışı ≤ +3; sınırlar program.md'de).
- **L8 — Canlıya sızıntı yok**: lab'daki hiçbir değişiklik OneDrive/canlı repoya
  otomatik akmaz. Terfi = insan onayı + manuel port + 14g shadow (§P7).
- **L9 — LLM API çağrısı YOK; kampanyanın beyni Claude Code oturumudur** (Karpathy
  autoresearch deseni: agent repo'ya işaret edilir, program.md anayasadır, agent
  döngüyü kendisi işletir). Python script'leri DETERMİNİSTİK araçlar ve HAKEMLERDİR:
  agent hipotez önerir/yorumlar ama iyileşme kararını KENDİSİ VEREMEZ —
  `promote.py` DM+BH-FDR+gate koşullarını içeride kontrol eder, geçmeyeni REDDEDER
  (agent'ın "bence iyileşti" demesi geçersizdir). Metrik hesabı asla agent'ın kafasından
  çıkmaz, her zaman script çıktısından okunur.
- **L10 — Durum diskte yaşar, her round taze oturumla devralınabilir**: ledger +
  DIAGNOSIS.md + registry + git geçmişi tam durumdur. Kampanya `/loop` (veya elle
  tekrarlanan oturumlar) ile sürülür; oturum kopması veri kaybetmez. Her hipotez
  denemesi ayrı git commit'idir — kabul edilmeyen `git reset` ile geri alınır
  (autoresearch'ün keep/discard deseni).
- **L11 — Kampanyalar arası SIRALI, asla paralel LLM-agent değil**: 8 kombinasyon
  (ADM/GDZ × XGB/LGBM/CAT/Chronos) bir öncelik kuyruğunda TEK TEK işlenir (bkz. §P6.0).
  Gerekçe: DuckDB tek-yazıcı (L4) 8 eşzamanlı yazıcıda kilitlenir; GBDT (CPU) + Chronos
  (GPU) aynı anda 8 kombinasyon koşarsa laptop kilitlenir; ayrı subagent'lar her biri
  MODEL_CARD+DIAGNOSIS+ledger digest'i sıfırdan okur (gereksiz context tekrarı) ve
  oturum/rate limitini hızlı tüketir (2026-07-15'te 2 paralel Explore subagent'ı bile
  session-limit'e takıldı — somut kanıt).
- **L12 — Round-içi fold-evaluation'lar sınırlı OS-process paralelliği kullanabilir**:
  bu LLM turu DEĞİL, saf compute — `evaluate.py --workers N`. GBDT kampanyası N≈3-4,
  Chronos kampanyası N=1 (VRAM paylaşmaya değmez). Ledger yazımı yine tek-seferde,
  round sonunda toplu işlenir (L4 korunur).
- **L13 — Kampanya protokolü ARAÇ-BAĞIMSIZ yazılır**: `program.md` ve round akışı
  (§P6) Claude-özel bir mekanizmaya (Task/Agent tool, `/loop` skill) MANTIKSAL olarak
  bağımlı olamaz — bunlar sadece opsiyonel sürücülerdir. Protokol düz shell/script
  çağrısı + dosya okuma-yazma dizilimidir; herhangi bir coding agent (Claude Code,
  OpenCode, Cursor, elle) aynı adımları izleyebilmeli (Karpathy'nin kendi çerçevesi de
  "Claude Code, Codex, or any equivalent" der). Model/agent seçimi de genel kural
  olarak yazılır: rutin round'lar için elde olan ucuz/hızlı modeli, periyodik
  kampanya-retrospektifi için (her ~20-30 round'da bir / kampanya biterken — ledger'ın
  tamamına bakıp "gerçekten sinyal mi gürültü mü" değerlendirmesi) elde olan EN GÜÇLÜ
  modeli kullan; marka program.md'de sabitlenmez.
- **L14 — Yeni paket kurulumu YASAK** (Karpathy autoresearch'ün "no new package installs"
  kısıtı, aynen alındı). Ortam zaten 500+ paketle ağır (requirements.txt); kampanya
  ortasında yeni bağımlılık eklemek reprodüksiyonu bozar ve L3 fast-fail'i anlamsız kılar.
  Zaten kurulu paketlerin (scipy/statsmodels/sklearn vb.) kullanılmamış fonksiyonlarını
  keşfetmek serbest — kısıt yalnızca YENİ paket kurulumunadır.
- **L15 — Model ailesi kampanya boyunca SABİT**: bir kampanya (ör. "GDZ-XGB") sadece
  o model ailesini optimize eder — ortasında "bunun yerine LSTM/Prophet deneyelim"
  önerilemez. Yeni bir model adayı (5. model) ayrı, açıkça onaylanmış bir kampanya
  türüdür ve MODEL_AUDIT_VE_OPTIMIZASYON_PLANI'nın kendi kuralına tabidir (F2+F3
  bitmeden açılmaz, mevcut 4'lünün OOF'una marjinal katkı kanıtlamadan devreye girmez).
- **L16 — Teşhis mekanik segment-taramasıyla SINIRLI KALMAZ; domain-akıl yürütme
  zorunludur**: `diagnose.py`'nin ürettiği sayısal segment tablosu BAŞLANGIÇ noktasıdır,
  son durak değil. `program.md`, agent'a her round'da şu tarz soruları SORMASINI emreder
  (DIAGNOSIS.md'nin "araştırma-gerekir" bölümüyle birlikte): "model pik-sıcaklık
  saatlerini mi kaçırıyor (yük-sıcaklık ilişkisi feature'da doğru temsil ediliyor mu)?",
  "bu segmentte sistematik mi (bias) yoksa rastgele mi (varyans) sapıyor?", "4 modelin
  hepsi aynı yöne mi sapıyor (ortak eksik sinyal) yoksa dağılıyor mu (ensemble sorunu)?",
  "bu örüntüyü modelin GÖREBİLECEĞİ bir feature var mı, yoksa bilgi eksik mi?". Amaç:
  agent'ı "segment kötü → rastgele feature ekle" mekanikliğinden çıkarıp gerçek kök-neden
  hipotezine yönlendirmek — F0.2 encoding audit'inin (bu projede bugün yapılan, gerçek
  buglar bulan) manuel teşhis tarzının kampanyaya gömülü, tekrarlanan versiyonu.

## §C — DURUM PANOSU

| Faz | İçerik | Durum | Not |
|---|---|---|---|
| P0 | Lab kurulumu (bootstrap_lab.py) | TAMAM | laptop 2, 2026-07-16 — bkz. §H |
| P0.smoke | 2 tenant × 1 gün walkforward smoke | TAMAM | ADM+GDZ ikisi de Basarili:1\|Hata:0, 2026-07-16 — bkz. §H |
| P1 | v0.1 model registry (8 × MODEL_CARD) | TAMAM | 8/8 üretildi, 2026-07-16 — bkz. §H |
| P2 | Loglama yükseltmesi + eksik-log audit | TAMAM | training_meta.json + Chronos quantiles, 2026-07-16 — bkz. §H |
| P3 | Eval protokolü (split/DM/Ladder/Judge) | TAMAM | kod+smoke-test 2026-07-16 — bkz. §H; split PRELIMINARY (küçük N), P3.folds sonrası yeniden üretilecek |
| P3.folds | Fold envanteri üretimi (gece koşuları) | BEKLİYOR | ~365/tenant hedef; şu an ADM 37, GDZ 90 REGEN cache'te |
| P4 | Diagnostic motoru → DIAGNOSIS.md | TAMAM | 2026-07-16 — bkz. §H; kalibrasyon testi GEÇTİ (B10 ADM+GDZ); GDZ SHAP eksik (P4.1 adayı) |
| P5 | Ledger + program.md | TAMAM | 2026-07-16 — bkz. §H; dedup selftest GEÇTİ (6/6); rapidfuzz YOK → stdlib token-örtüşmesi |
| P6.0 | Sıralama/eşzamanlılık politikası + `preflight.py` lock | TAMAM | `campaign/.active_campaign` kilidi — bkz. §H 2026-07-16 |
| P6.0.1 | L0 hash kapsamı düzeltmesi | TAMAM | 2026-07-16 — split/tau/program.md fiilen korumasızdı; 9 dosya korunuyor, bkz. §H |
| P6 | Kampanya koşucusu + kuru-koşu | TAMAM | 2026-07-16 — bkz. §H; gerçek regen_one() testi + dummy kuru-koşu ikisi de GEÇTİ; `--replay`/`--workers` (L12) P6.1'e ertelendi |
| P6.c1 | İlk gerçek kampanya: GDZ-XGB veya GDZ-LGBM | BEKLİYOR | hiç HPO görmedi — en yüksek kazanç; GATE maliyeti GDZ'de ~205dk/promote çağrısı, plana göre |
| P7 | Terfi yolu + rolling holdout düzeni | BEKLİYOR | K0 canlı governance'a bağlanır |
| P8 | Dışarıdan izleme/tracking (kampanya gözlemlenebilirliği) | KISMİ | 2026-07-16 — `campaign/dashboard.py` TAMAM (fold ilerlemesi + 8 model MAPE trendi + kampanya döngüsü), bkz. §H; kalan: canlı/otomatik yenileme, judge bakış sayacı görünümü |

## §P — FAZ SPESİFİKASYONLARI (özet — ayrıntı gerektiren fazlar kendi md'sini doğurur)

### P0 — Lab kurulumu
`stlf-lab-bootstrap/bootstrap_lab.py` (OneDrive'da hazır) laptop 2'de çalıştırılır.
Yaptıkları: kod+veri kopyası (orijinal klasör adları korunur — GDZ, `../adm live/src`'ye
göreli erişir), REGEN fold-cache kopyası, 3 yama (DELIVERY_ROOT→lab/delivery,
iki LOG_ROOT→lab/_logs), git init, iskelet. Sonra: `setx PYTHONUTF8 1`, iki tenant'ta
1'er günlük smoke (`backtest_walkforward*.py --start <dün-3> --end <dün-3> --force`),
"Basarili: 1 | Hata: 0" görülmeden P1'e geçilmez.

### P1 — v0.1 registry
`campaign/build_registry.py` → `models_registry/{adm,gdz}/{xgboost,lgbm,cat,chronos}/v0.1/`
- `params.json`: ETKİN hiperparametreler. ADM: 6 sagemaker JSON + manager fallback
  merge'ü (`src/model_manager.py:67` deseni); GDZ: `live/pipeline/04_predict_48h.py:62`
  (XGB), `src/gbdt_backtest.py:58` (LGB), `src/catboost_backtest.py:34` (CAT).
- `training_regime.json`: MAX_TRAIN_SIZE, recency halflife, early-stopping, weekend-split,
  refit, objective — config sabitlerinden otomatik.
- `feature_list.txt`: tenant feature matrisinden kolon+dtype dump; Chronos covariate'leri ayrı.
- `MODEL_CARD.md`: kimlik + eğitim düzeni + BİLİNEN ZAYIFLIKLAR (audit §G'den o modele
  düşenler: B5 GDZ HPO'suz, B6 loss/metrik uyumsuzluğu, B8 feature asimetrisi...) +
  açık sorular. Kampanya prompt'unun statik bağlamı.
- Registry script üretir, elle yazılmaz; v0.2+ kampanya kazanımlarıyla doğar.

### P2 — Loglama yükseltmesi
Fold koşusu başına model başına `training_meta.json`: best_iteration, train window,
n_samples, sample-weight özeti, feature list hash, fit süresi, kütüphane sürümleri.
Chronos: TÜM quantile çıktıları parquet'e + fallback bayrağı. Uygulama lab kopyasında
`_predict_recursive`/`train_and_predict_gbdt` seviyesinde SARMALAYICI ile (canlı diff'i
minimum). İlk adım: forecast_log/REGEN şemalarının "kampanya analiz ihtiyaçları"na karşı
eksik-log audit'i (tablo: ihtiyaç → mevcut mu → hangi dosya).

### P3 — Eval protokolü
`campaign/eval_protocol.py` + `campaign/judge.py`:
- Fold envanteri: hedef ~365 origin/tenant; üretim gece koşularıyla (P3.folds, kampanyadan
  bağımsız ilerler). GDZ 88 REGEN hazır; kalan pencere + ADM sıfırdan.
- Split (kronolojik): dev ~%60 / gate ~%25 / locked ~%15; tanım tek JSON, üretim sonrası
  READ-ONLY (L0). Locked fold LİSTESİ bile agent prompt'una girmez (L1).
- DM testi: paired Diebold-Mariano, HAC (Newey-West) varyans. Naif t-test yasak.
- Ladder gate: gate sonucu yalnız önceki en-iyiyi τ'dan fazla geçince açıklanır;
  τ = blok-bootstrap SE (komşu-gün korelasyonlu) — kampanya başında hesaplanır, donar.
- Judge (L1): locked değerlendirme ayrı süreç; çıktı sadece GEÇTİ/KALDI; bakış sayacı.

### P4 — Diagnostic motoru
`campaign/diagnose.py` iki modda çalışır — SABİT pil (her round otomatik) + AÇIK UÇLU
sorgu (agent istediğinde, istediği kolonla):

**A) Sabit pil (`diagnose.py --target <t> <m>`, ucuz, her round otomatik) →
model başına `DIAGNOSIS.md`:**
- Priority = segment_hacmi × (segment_MAPE − global_MAPE); segmentler scorecard
  HOUR_BLOCKS (night 0-6/morning 6-10/pv 10-17/evening 17-22) × DAY_TYPE_GROUPS
  (mevcut gruplama reuse) × **day_of_week (0-6)** × **is_day_after_holiday/weekend**
  (B10'un "12 Temmuz" geçiş-günü bulgusunun genelleştirilmiş hali — `DAY_TYPE_GROUPS`
  tüm hafta içini TEK grupta topladığı için Pazartesi-özel sorunlar bu ek eksen
  OLMADAN görünmez kalırdı, 2026-07-16'da tespit edildi).
- **Sürekli-değişken kontrolü** (sadece kategorik kesitlerle sınırlı kalmamak için):
  residual'ın SICAKLIK (ve varsa GHI/nem/rüzgar — tenant'ta mevcut hangi hava
  değişkeni varsa) ile ilişkisi bucket'lanmış MAPE + korelasyon olarak HER round
  otomatik hesaplanır (ör. sıcaklık 5'li bucket'larda MAPE eğrisi — "pik-sıcaklık
  saatlerini kaçırmış mı" sorusunun genel/parametrik hali, tek bir sabit "peak-hour"
  tanımına bağlı değil). Bu, F0.2 audit'indeki saat-konvansiyonu kontrolüyle aynı aile.
- Hücre başına: bias yön/büyüklük (sistematik-vs-varyans), 4-model disagreement,
  residual ACF, segment-conditional SHAP (`experiments/cv365_shap.py`'nin düzeltilmiş
  `_shap_for_hybrid`'i taşınır; L6 background örneklemesi).

**B) Açık uçlu sorgu (`diagnose.py --target <t> <m> --groupby <kolon1,kolon2,...>` /
`--correlate <kolon>`) — agent'ın KENDİSİ çağırır:**
Sabit pil bir BAŞLANGIÇ noktasıdır, TAVAN değildir. Feature matrisindeki HERHANGİ bir
kolona (istasyon-bazlı sıcaklık, GHI, rüzgar, lag'ler, takvim bayrakları, ANY numeric/
categorical column) göre kesit alma veya residual-korelasyon hesaplama aracı agent'a
her zaman açıktır — "bu segment kötü, acaba X kolonuyla mı ilişkili" hipotezini agent
kurup DOĞRUDAN sorgulayabilir, önceden tanımlanmış bir liste ile SINIRLI değildir.
Sonuç yine deterministik script çıktısıdır (L9 — agent kendi kafasından sayı üretmez),
sadece HANGİ kesitin alınacağını agent seçer. `program.md` bunu L16'nın somut aracı
olarak tanımlar: "elindeki sabit pil yetmiyorsa, `--groupby`/`--correlate` ile kendi
hipotezini doğrudan test et, DIAGNOSIS.md'nin dışına çıkmaktan çekinme."
- Her bulgu (A veya B'den): gözlem + kök-neden adayları + işaret ettiği hipotez
  kategorisi. Sayısal kanıtsız cümle YASAK; "araştırma gerekir" ayrı bölüm
  (web-araştırma tetikleyicisi, L16 ile birlikte okunur).
- **Kalibrasyon testi (motorun kendi doğrulaması)**: bilinen kusurlar DIAGNOSIS'te
  görünmüyorsa motor eksiktir. Test seti = audit §G bulguları: B10 (ADM öğlen/PV bloğu
  over-forecast, GDZ gece/akşam under-forecast — HOUR_BLOCK ekseni bunu yakalamalı),
  B12 (lag168-blend/sabit-saatlik-bias walkforward'da KAYBETTİ — ledger-dedup'ın da
  kalibrasyon örneği: aynı fikir 3. kez önerilmemeli), B6 (loss/metrik uyumsuzluğu),
  B8 (feature asimetrisi).

### P5 — Ledger + program.md (prompt mimarisi)
**Yürütme modeli (L9/L10): kampanyayı Claude Code oturumu işletir.** Prompt mimarisi
üç katman + bir bellek:
1. `campaign/program.md` — ANAYASA (statik, insan yazar/günceller; Karpathy program.md
   deseninin STLF uyarlaması). İçerir: hedef metrik tanımı; dokunulabilir/dokunulamaz
   dosya listeleri (L0 read-only seti açıkça); 7 hipotez kategorisi (feature ±,
   meta-model, loss/objective, target transform, sample weighting, data quality,
   REMOVAL — her round ≥1 removal zorunlu); round protokolünün adım adım tarifi
   (aşağıda); atomiklik (L2) + basitlik (L7) kuralları; search policy (%70 exploit /
   %20 explore / %10 re-draft); durdurma sinyalleri; "metrikleri asla kendin hesaplama,
   script çıktısından oku" ve "web-araştırma tetikleyicileri" (DIAGNOSIS'te
   'araştırma-gerekir' etiketi görürsen önce WebSearch ile literatür kontrolü) kuralları;
   L14 (yeni paket yok), L15 (model ailesi sabit), L16 (domain-akıl yürütme zorunlu) —
   "her yol mübah değil" sınırları AÇIKÇA yazılır.

   **Kategori örnekleri** (agent'a somut referans için program.md'ye gömülür — bunlar
   gerçek, bu projeden, audit'te zaten bulunmuş örnekler):

   | Kategori | Bu projeden somut örnek |
   |---|---|
   | Feature ± | ADM'ye nem/dew-point eklemek (GDZ'de var, B8) |
   | Meta-model | Segment-bazlı ensemble ağırlığı (`get_segment_weights` scaffolding, hiç bağlanmadı) |
   | Loss/objective | XGB/LGBM L2 ile eğitilip MAPE ile ölçülüyor (B6) — asimetrik/quantile loss denemesi |
   | Target transform | Segment-özel (ör. PV bloğu) normalizasyon |
   | Sample weighting | Zayıf gün-sırası segmentini (Pazartesi sabahı) upweight |
   | Data quality | Milli_Bayram/Secim_Gunu alias'ı tipi encoding bugları (B13/B14, 2026-07-14 audit'te bulundu) |
   | Removal (zorunlu) | Katkısı düşük bir feature'ı (F1.B SHAP'ında |SHAP|≈0 çıkan) silmek |

   Bu tablo, "sistem sadece HPO mu deniyor" sorusunun cevabıdır — HPO ayrı bir round
   tipi (retrain-pahalı, rung'lu) değil, yukarıdaki 7 kategorinin İÇİNDE parametre
   arama biçiminde yer alır; kategori tekeli değildir.
2. `models_registry/<tenant>/<model>/vX/MODEL_CARD.md` — STATİK bağlam (o modelin kimliği,
   bilinen zayıflıkları).
3. `campaign/state/DIAGNOSIS_<tenant>_<model>.md` — DİNAMİK bağlam (`diagnose.py` üretir;
   İKİ bölümlü: (a) makine-üretimi sayısal bulgular — agent değiştiremez,
   (b) agent'ın yorum katmanı — açıkça "YORUM" etiketli, sayısal iddia içeremez).
4. Bellek: `python campaign/ledger.py digest --target <t> <m>` → son N deneyin
   kabul/red özetleri + failed-branch listesi + tekrar-öneri engelleme listesi.
   Her round prompt'una otomatik girer.
- `campaign/ledger.duckdb`: hypothesis_text, category, canonical_signature
  (kategori+hedef+dokunulan dosya/param imzası), parent_node_id, target, diff_ref,
  rung_results[], dm_p, bh_verdict, decision, agent_reasoning, ts.
  **Semantic dedup embedding'siz** (L9 — API yok): canonical_signature eşleşmesi +
  metinsel benzerlik skoru + digest'teki geçmişi agent'ın kendisinin kontrol etme
  yükümlülüğü.
  **DÜZELTME (2026-07-16, uygulama sırasında):** bu satır `rapidfuzz` diyor ve
  "(kurulu)" notu düşüyordu — rapidfuzz ortamda KURULU DEĞİL (thefuzz/fuzzywuzzy/
  Levenshtein/jellyfish de yok; duckdb 1.5.0 var). L14 yeni kurulumu yasakladığı
  için kullanıcı onayıyla stdlib'e geçildi: içerik-kelimeleri üzerinden ÖRTÜŞME
  KATSAYISI (`ledger.py::text_similarity`), eşik `ledger.py selftest` ile ampirik
  sabitlendi. Ledger git'in DIŞINDADIR (.gitignore) — §P6 adım 7'deki `git reset`
  red kaydını silmesin diye (bkz. §H).

### P6.0 — Kampanya sıralaması, eşzamanlılık ve araç-bağımsızlık — TAMAM (2026-07-16)
8 kombinasyon HİÇBİR ZAMAN paralel LLM-agent olarak koşmaz (L11). Öncelik kuyruğu:
1. GDZ-XGB, GDZ-LGBM (hiç HPO görmedi — en yüksek beklenen kazanç)
2. GDZ-CAT
3. ADM-CAT (yarı-çözülmüş, ağırlık .05 — B5/F5.3 şüphesi)
4. ADM-XGB, ADM-LGBM (HPO'lu ama izlenemez SageMaker kalıntısı, B5)
5. GDZ-Chronos, ADM-Chronos (LoRA vs zero-shot — en pahalı, en sona)

Bir kampanya "aktif" iken sıradaki başlatılamaz — bunu POLİTİKA değil KOD garanti eder:
`campaign/preflight.py` her round'un 0. adımında `campaign/.active_campaign` kilit
dosyasını kontrol eder (içinde: aktif kampanya adı, PID, başlama zamanı). Kilit
varsa ve sahibi hâlâ çalışıyorsa preflight REDDEDER (round başlamaz); kampanya
promote/terminasyon ile bitince kilit script tarafından silinir. İçgörü köprüsü:
bir kampanya kabul (promote) ürettiğinde `campaign/cross_tenant_notes.md`'ye 1 satır
düşer — sıradaki aynı-model-farklı-tenant kampanyası bunu ledger-digest'iyle okur.

### P6 — Round protokolü + araç seti (kampanya koşucusu)
Koşucu bir "orkestratör process" DEĞİL — protokolü hangi coding agent açıksa o izler
(L13 — Claude Code, OpenCode, Cursor, elle; hepsi aynı adımları, aynı script'leri
çağırır), araçları sırayla çağırır (hepsi senkron, L4):
```
ROUND AKIŞI (program.md'de birebir yazılı):
 0. python campaign/preflight.py            # L0 hash kontrolü + .active_campaign kilidi (L11) + env + git temiz mi
 1. python campaign/diagnose.py --target …  # DIAGNOSIS.md tazele
 2. python campaign/ledger.py digest …      # bellek özeti
 3. AGENT: 9 atomik hipotez yaz →
      campaign/hypotheses/<round>/<id>/hypothesis.md (+ kategori, beklenen etki,
      hangi DIAGNOSIS bulgusuna dayandığı) + patch.diff
 4. Her aday için sırayla:
      python campaign/apply_and_check.py <id>   # sandbox'a uygula + py_compile (L3)
      python campaign/evaluate.py <id> --rung 0 # (retrain-pahalıysa; replay-ucuzsa
                                                #  --replay: rung'suz full-dev)
 5. python campaign/evaluate.py --rung 1|2 …    # hayatta kalanlar (η=3: 9→3→1)
 6. python campaign/promote.py <id>             # HAKEM: DM+BH-FDR+Ladder-gate+L7
                                                # içeride kontrol; geçmezse REDDEDER.
                                                # Geçerse: merge + registry vX+1 +
                                                # ledger kaydı + git commit
 7. Kabul edilmeyenler: git reset (L10) + ledger'a red kaydı (gerekçeli)
 8. Round özeti → LAB_PLAN.md §H'ye 1 satır
```
- evaluate.py çıktı disiplini: dev sonuçları TAM açık; gate sonuçları SADECE
  Ladder-filtreli ("önceki en-iyiyi τ'dan fazla geçti/geçmedi"); locked'a evaluate.py
  HİÇ DOKUNMAZ — `judge.py` ayrı süreçtir ve yalnızca GEÇTİ/KALDI basar (L1).
- Retrain-pahalı fold koşusu YALNIZCA hedef modeli eğitir (L5; Chronos+diğerleri koşmaz).
- **Döngü sürücüsü — opsiyonel, ZORUNLU değil (L13)**: `/loop` (self-paced) bir seçenektir,
  ama kullanıcı istediği araçla, istediği zaman "1 round koş" diyerek de ilerleyebilir —
  hatta farklı round'lar farklı agent/araçlarla işlenebilir (durum diskte, L10). İlk iş
  kuru-koşu: dummy hipotezlerle uçtan uca iz doğrulama (ledger'da 9 kayıt + rung
  geçişleri + 1 karar izi) + preflight.py'nin kilit mekanizmasının çalıştığının kanıtı
  (bkz. §H 2026-07-16 — bu son kısım P6 gövdesinden BAĞIMSIZ olarak zaten doğrulandı).

### P8 — Dışarıdan izleme / tracking (HENÜZ TASARLANMADI, iskelet not)
Kullanıcı talebi (2026-07-16): "sonra dışardan da izlememiz, track etmemiz,
düzenlememiz gerekecek". Kampanya kendi kendine koşan bir agentic loop olduğu için
insanın döngüye girmeden durumu görebilmesi gerekir. Ham ihtiyaç listesi (spesifikasyon
P8 açıldığında yazılacak — şimdi SADECE not):
- **Kampanya panosu**: aktif kampanya, round no, kabul zinciri, kategori dağılımı,
  red türü dağılımı (özellikle `implementation_issue` oranı — sistematik uygulama
  sorununun erken sinyali), hakem bakış sayacı (5 bütçesinden kaç kullanıldı).
- **Sağlık sinyalleri**: ardışık promote'suz round sayısı, kilit yaşı/heartbeat,
  L0 manifest durumu, doygunluk göstergesi.
- **Kaynak**: ledger.duckdb + judge_ledger.json + git log — hepsi READ-ONLY okunur;
  izleme katmanı kampanyaya ASLA yazmaz (L0/L1 sınırları izleme için de geçerli;
  pano locked skorlarını GÖSTEREMEZ — L1 insan için de bağlayıcıdır ki nihai
  rapor anlamını korusun).
- Biçim açık: CLI raporu (`ledger.py report`) ve/veya statik HTML. Yeni paket
  gerektirmemeli (L14).

### P7 — Terfi + rolling holdout
Kazanan set → insan onayı → canlı repoya manuel port → 14g shadow → canlı (K0 aynen).
Her ay: yeni canlı verisi yeni locked holdout olur, eski locked dev'e terfi eder,
yeni kampanya turu açılır. Campaign-arası drift raporu ledger'dan.

## §H — KARAR GÜNLÜĞÜ (append-only; en yeni üstte)

- **2026-07-16 (SPLIT STRATEJİSİ DEĞİŞTİ — kronolojik-tek-blok → ay-stratifiye;
  BİLİNÇLİ SÜRÜM ATLAMASI, split JSON hash'i değişti)** · Kullanıcı talebi:
  mevcut `make_split()` TÜM origin havuzunu TEK bir kronolojik noktada
  kesiyordu (dev=ilk %60, gate=orta %25, locked=son %15) — bu, locked
  diliminin yılın yalnızca son ~2 ayını kapsaması ve bayram/mevsim
  segmentlerinin dev/gate/locked arasında dengesiz dağılması riski taşıyordu.
  **Değişiklik**: origin'ler önce AYA göre gruplanır (YYYY-MM), HER AY kendi
  içinde kronolojik sırayı koruyarak AYRI AYRI dev/gate/locked'a bölünür
  (60/25/15, ay-içi), sonra birleştirilir. Walk-forward'ın NEDENSELLİK
  garantisi BOZULMADI — her origin'in kendi tahmini zaten kendi as-of
  tarihine göre üretilirken sabitlenmiş (asof_regen.py); bu split yalnızca
  origin'in ANALİZ ROLÜNÜ (dev/gate/locked) belirliyor, üretim biçimini değil
  (kullanıcının kendi gerekçesi, doğrulandı). Çok küçük ay-strata (n<3):
  tamamı dev'e düşer, `small_strata` alanında raporlanır (şu an ADM/GDZ'de
  0 — hiçbir ay bu kadar küçük değil).
  **BİLİNÇLİ SÜRÜM ATLAMASI (L0)**: `eval_protocol.py` + iki split JSON +
  iki tau JSON + `eval_lock.json` bu round'da DEĞİŞTİ — split JSON'ların
  zaten üzerinde duran `"preliminary": true` notu tam da bunun için var (P3
  §H'de yazıldığı gibi: "P3.folds bitince BİLİNÇLİ olarak yeniden üretilmeli").
  Split GERÇEKTEN yeniden üretildi (`make_split()` her iki tenant için
  çalıştırıldı): ADM dev=48/gate=21/locked=12 (81 toplam, P3.folds hâlâ
  dolduruyor), GDZ dev=63/gate=26/locked=16 (105 toplam). τ (compute_tau)
  ZORUNLU olarak yeniden hesaplandı (gate'in origin kümesi değişti):
  ADM τ=0.7270 (n_gate=21→10 kullanılabilir — bazı gate origin'lerinde
  actuals henüz gerçekleşmemiş, join'de düşüyor), GDZ τ=0.6111 (n_gate=10).
  **Tatil-kapsama doğrulaması** (`validate_holiday_coverage()`, yeni
  fonksiyon, min_n=5 — DM testinin kendi minimumu): religious_pre_1/
  religious_post_1/religious_day_2/religious_day_3 için dev/gate/locked'ın
  HİÇBİRİNDE (12/12 kombinasyon, hem ADM hem GDZ) n>=5 şartı KARŞILANMIYOR.
  Bu BEKLENEN bir sonuç, hata değil — bu etiketler yılda 1-2 kez oluşan
  gerçek takvim olayları (ör. Ramazan/Kurban arefesi); mevcut ~81-105
  origin'lik havuzda (365 hedefinin altında) herhangi bir dilimde 5'e
  ulaşmaları istatistiksel olarak imkânsıza yakın, P3.folds TAMAMLANSA bile
  (~365 origin/1 yıl) bu en nadir etiketler için YİNE yetersiz kalabilir
  (yılda 1-2 olay × %15 locked payı ≈ <1 beklenen origin) — çoklu yıl
  verisi olmadan çözülemez, bir sonraki insan kararı gerektirir (ör. bu
  segmentler için DM testi yerine yalnızca yön/işaret kontrolü kabul
  edilsin mi).
  **Kalibrasyon testinde GERÇEK regresyon bulundu ve araştırıldı (uydurma/
  gizleme değil)**: yeni split ile B10-ADM (PV bloğu over-forecast) FAIL
  verdi. Aylık kırılım incelendi: 2025-07/08 (P3.folds'un yeni doldurduğu
  geçen yılın ayları) bias_mean=-45/-63 (UNDER-forecast), 2026-06/07 (B10'un
  ORİJİNAL teşhis penceresi) bias_mean=+14/+24 (OVER-forecast) — **YÖN
  DEĞİŞİYOR, B10 EVRENSEL DEĞİL, MEVSİM/YIL-BAĞIMLI**. Muhtemel kök neden:
  B2'nin donmuş PVBias postprocess düzeltmesi (+10/+15 MWh sabit) belirli
  bir döneme kalibre edilmiş, 2025 yazına genellenmiyor — AYRI bir
  araştırma konusu olarak not edildi (MODEL_AUDIT dokümanına taşınabilir).
  Kalibrasyon testi B10-ADM'yi ORİJİNAL teşhis penceresine (>=2026-06-01)
  daraltacak şekilde düzeltildi (motorun "bilinen bulguyu o pencerede doğru
  tespit ediyor mu" sorusu hâlâ test ediliyor) + TÜM dev'deki yön değişimini
  AYRI bir satırda açıkça raporlayan (FAIL saymayan, N/A) bir kontrol
  eklendi — sessizce gizlenmedi. B10-GDZ etkilenmedi (hâlâ OK).
  **Bu tüm bulgu, ay-stratifiye split'in TAM DA ortaya çıkarmak için
  tasarlandığı türden bir şey** — kullanıcının orijinal endişesi
  ("mevsimsel/bayram segmentleri dengesiz dağılabilir") somut olarak
  doğrulandı: eski dar split B10'u "evrensel" gibi gösteriyordu, yeni geniş
  split bunun aslında mevsime bağlı olduğunu ortaya çıkardı.

- **2026-07-16 (KRİTİK L1 İHLALİ BULUNDU VE DÜZELTİLDİ — diagnose.py locked/gate
  sızdırıyordu)** · Kullanıcı denetim talebi: "diagnose.py hangi split'i okuyor,
  locked'ı dışlıyor mu?" Doğrulandı: **HAYIR, dışlamıyordu.**
  `load_hourly_dataset()` — hem sabit pil (mod A, `run_fixed_battery` →
  `DIAGNOSIS.md`) hem açık uçlu sorgu (mod B, `--groupby`/`--correlate`) bu TEK
  fonksiyondan geçiyor — doğrudan `ep.discover_origins(tenant)` çağırıyordu:
  split'e HİÇ bakmadan TÜM origin'leri (dev+gate+locked karışık) okuyup
  segment/bias/korelasyon hesaplıyordu. Bu, §B-L1'in "locked fold verisi/
  skorları kampanya agent'ına HİÇBİR biçimde gösterilmez" kuralının DOĞRUDAN
  ihlaliydi — P4'ten (bu oturumun erken saatlerinde) beri, ve P3.folds'un
  fold sayısını büyütmesiyle etki alanı da büyüyordu.
  **SHAP ayrı incelendi, İHLAL DEĞİL**: `compute_segment_shap` REGEN cache'e
  hiç dokunmuyor — `split_train_predict()`'in döndürdüğü `train_idx` (hedef
  değeri BİLİNEN tüm satırlar, split kavramından bağımsız) üzerinde taze bir
  model fit'i yapıp feature-importance üretiyor; hiçbir origin'in MAPE/
  residual'ını açığa çıkarmıyor, dolayısıyla dev/gate/locked ayrımı ona
  UYGULANMIYOR (doğru davranış, değiştirilmedi).
  **Düzeltme — iki katmanlı, kod-seviyesi (dokümantasyon/konvansiyon DEĞİL)**:
  (1) `_dev_only_origins(tenant)` — `load_hourly_dataset()`'in TEK giriş noktası,
  split JSON'un `dev` listesiyle REGEN dosya adlarını kesiştirir, `--scope`
  gibi override edilebilir bir parametre YOK. (2) Satır-bazlı ikinci katman
  (defense-in-depth): bir origin'in 48h teslim penceresi doğası gereği takvim
  gününe taşıyor (T+2 origin'i ertesi günün 00:00'ına kadar sürüyor) — test
  bunu YAKALADI: GDZ'de dev'in son origin'i gate'in ilk gününe 1 SAAT
  "sızıyordu" (farklı bir origin'in kendi tahmini DEĞİL, dev origin'inin kendi
  penceresinin doğal ucu — **LOCKED'a sızma SIFIRDI**, sadece GATE'e ve tek
  saat). Yine de şüphede daha sıkı koruma ilkesiyle satır bazında da takvim-
  tarihi filtresi eklendi — artık hiçbir satırın tarihi gate/locked'ta olamaz.
  **Test (kullanıcının istediği "gerçekten filtrelendi mi yoksa hesaba mı
  karışıyor" ayrımı)**: `_selftest_l1_scope()` yazılıp `--calibration-test`'e
  bağlandı, iki ayrı iddia kanıtlanıyor — (a) varlık testi: locked+gate
  tarihlerinden 0/15 (ADM) ve 0/36 (GDZ) sızdı; (b) etki testi: tüm-origin
  global_MAPE (ADM 5.09, GDZ 3.41) dev-only'den (ADM 5.66, GDZ 5.85) GERÇEKTEN
  farklı çıktı — yani dışlama sonucu ÖLÇÜLEBİLİR şekilde değiştiriyor, kozmetik
  bir etiket gizleme değil. B10 kalibrasyon testi (ADM+GDZ) dev-only kısıtla
  da GEÇTİ — regresyon yok. `DIAGNOSIS.md` şablonuna "KAPSAM (L1)" üst notu
  eklendi. `program.md`'ye netleştirme eklendi: round-içi otomatik teşhis
  (mod A+B ikisi de) dev-only, kampanya-dışı manuel audit (B10/B12/B13 tarzı)
  bu kısıttan ayrı ve serbest. `diagnose.py` artık `preflight.py`'nin L0
  listesinde (14. dosya) — kurcalanırsa round geçersiz sayılır.
  **Kendi hatam (şeffaf kayıt)**: düzeltmeleri ilk kez uygularken bir
  temizlik komutunda (`git checkout -- campaign/diagnose.py`, L0-testi için
  eklenmiş geçici bir "# test" satırını geri almak amacıyla) `git status`
  kontrol etmeden çalıştırdım — bu, henüz commit'lenmemiş TÜM L1
  düzeltmelerini sildi (kendi güvenlik protokolümün "checkout öncesi git
  status" kuralını ihlal ederek). Fark edilir edilmez tüm düzeltmeler
  (fonksiyon + satır filtresi + DIAGNOSIS notu + selftest) TAM OLARAK
  yeniden uygulandı ve testler tekrar GEÇTİ — kayıp veri/iş olmadı, sadece
  zaman kaybı. Ders: gitignore'lanmamış/commit'lenmemiş dosyalarda ASLA
  checkout/reset kullanma, `git status` her zaman önce.


- **2026-07-16 (P3.folds başlatıldı + P8 kısmi — dashboard.py)** · Kullanıcı
  "8 model için de MAPE skorunu takip etmek istiyorum, ilerledikçe grafikler...
  full gözlemlenebilir olsun" dedi. Önce **P3.folds** başlatıldı: ADM
  (`backtest_walkforward.py --start 2025-07-10 --end 2026-07-15`) ve GDZ
  (`backtest_walkforward_gdz.py`, aynı aralık) PowerShell `Start-Process` ile
  **chat oturumundan bağımsız, gerçek Windows süreçleri** olarak başlatıldı
  (ADM PID 11520, GDZ PID 8580) — laptop açık kaldığı sürece devam ederler.
  Tahmini süre ~26 saat (paralel; ADM ~334 eksik gün × ~280s, GDZ ~281 eksik
  gün × ~310s — ayrı sandbox'lar kullandıkları için çakışmıyorlar).
  **Yanlış alarm (ve düzeltmesi)**: ilk izleme denemesinde Git Bash'in `kill -0
  <PID>` kontrolü her iki süreci de "ölü" gösterdi — MSYS'in native Windows
  PID'lerini doğru tanımaması yüzünden YANLIŞ NEGATİF. PowerShell'in
  `Get-Process` ile çapraz kontrolü gerçek durumu gösterdi (CPU zamanı gerçek
  ve büyüyor, `Responding: True`) — süreçler hiç ölmemişti. Ayrıca stdout
  dosyaya yönlendirilince Python'ın blok-tamponlaması yüzünden log dosyası
  başta boş görünüyordu (stderr unbuffered olduğu için o hemen doluyordu) —
  gerçek ilerleme sinyali dosya-sistemi seviyesinde (REGEN dosya sayısı artışı)
  doğrulandı, `kill -0` DEĞİL. Ders: Windows'ta PowerShell-başlatılan
  süreçleri Git Bash'ten kontrol ederken `kill -0` güvenilmez, `Get-Process`
  kullan.
  **dashboard.py (P8'in ilk somut parçası)**: `campaign/dashboard.py` +
  `campaign/dashboard_template.html` yazıldı — `eval_protocol.
  build_fold_table()`'dan 4 temel modelin (XGB/LGBM/CAT/CHRONOS) origin-bazlı
  MAPE serisini + fold envanteri ilerlemesini (mevcut/365) + varsa aktif
  kampanyanın ledger özetini (round/kategori/karar) okuyup self-contained bir
  HTML'e gömer (LOCKED veriye dokunmaz, L1 izleme katmanı için de bağlayıcı;
  kampanya yoksa açıkça "idle" gösterir, uydurma veri yok). `dataviz` +
  `artifact-design` skill'leri kullanıldı — referans paletten (önceden
  doğrulanmış) 4 model için SABİT SIRALI kategorik renk + ayrı durum renkleri
  (kabul/red/bekliyor) + turuncu/bakır vurgu (elektrik dağıtım temasına bilinçli
  seçim) atandı. Hand-rolled SVG line chart (CDN yasak, artifact CSP'si),
  hover crosshair+tooltip. **Testte 2 gerçek hata bulundu**: (1) yazarken bir
  satıra geçersiz JS sözdizimi (`padR: undefined`) sızmış — `py_compile`
  bunu YAKALAYAMAZDI (JS, Python dosyasında gömülü), tarayıcıda DOM
  incelenerek bulundu; (2) `<meta charset="utf-8">` unutulmuştu, yerel
  önizlemede Türkçe karakterler bozuk çıkıyordu. İkisi de düzeltildi.
  Doğrulama: Browser pane'de gerçekten açılıp (screenshot aracı zaman aşımına
  uğradı, DOM/CSS/hover JS ile incelenerek doğrulandı) 2 grafikte 4'er path
  (gerçek koordinat verisi), renkler doğru çözülüyor, hover tooltip gerçek
  tarih+MAPE gösteriyor. Artifact olarak yayınlandı:
  https://claude.ai/code/artifact/9cc235ed-513c-4834-9332-53710c5229e3 — her
  güncellemede `python campaign/dashboard.py` + aynı dosya yoluyla yeniden
  publish gerekir (canlı/otomatik yenileme YOK, bilinçli sınır, P8 kalan işi).
  `campaign/dashboard.html` (üretilen çıktı) .gitignore'a eklendi — kaynak
  değil, dashboard.py + dashboard_template.html commit'li.

- **2026-07-16 (P6 tamamlandı — kampanya koşucusu: SKIP_CHRONOS + apply_and_check
  + evaluate + promote; gerçek regen testi + dummy kuru-koşu ikisi de GEÇTİ)** ·
  Kullanıcı "cross_model_notes fikrini bırak, gereksiz büyütme" dedi (P5.1
  sonrası bir sohbet turunda) — P6'ya o netlikle girildi.
  **SKIP_CHRONOS**: `regen_one()` gerçekten zamanlandı (ADM 282.4s, tüm 4 model
  dahil) — Chronos'u atlamanın (`config_live.SKIP_CHRONOS`, mevcut "Chronos
  çöktü" fallback yoluna kasıtlı düşüş) hızlanması yalnızca **1.07-1.15x**
  çıktı (GDZ 326.1s→305.2s, ADM 282.4s→245.8s) — beklenenin ÇOK altında;
  Chronos sanılan dominant maliyet DEĞİLMİŞ, asıl maliyet feature engineering
  (`03_build_features.py`'nin kendi uyardığı "highly fragmented DataFrame") +
  3 GBDT'nin eğitimi. Yine de SKIP_CHRONOS tutuldu (L5 açıkça şart koşuyor,
  bedava, doğru davranış) — ama rung bütçeleri bu GERÇEK ~250-300s/origin
  sayısıyla kuruldu, LAB_PLAN'ın aspirasyonel "9-10 fold" sayısıyla DEĞİL.
  **apply_and_check.py**: git-tabanlı sandbox (çalışma ağacının kendisi) +
  py_compile+import-smoke (L3). Testte 2 tasarım hatası bulundu: (1) ilk "temiz
  ağaç" kontrolü genel `git status` kullanıyordu — gerçek kullanımda HER ZAMAN
  kirli görünürdü (campaign/hypotheses/ her round yeni dosya biriktirir,
  campaign/state/DIAGNOSIS_*.md round adım 1'de yeniden yazılır) → kapsam
  tenant koduna (`adm live/`, `gdz talep/`) daraltıldı; (2) hipotez YALNIZCA
  bu iki dizine dokunabilir kuralı eklendi (L0-dışı campaign/ dosyaları — ör.
  ledger.py — da artık reddediliyor). 7 senaryo test edildi.
  **evaluate.py**: rung bazlı gerçek fold değerlendirmesi — adayı (uygulanmış
  haliyle) ve baseline'ı (patch GEÇİCİ geri alınıp) `asof_regen.regen_one()`
  ile GERÇEKTEN koşturur, `OUTPUT_DIR` adaya özel scratch'e yönlendirilir
  (baseline REGEN cache'ine DOKUNULMAZ), paired DM testi. Baseline HEAD-
  anahtarlı önbelleğe alınır (`_baseline_cache.json`, gitignored) — bir
  round'daki N aday baseline'ı N değil 1 kez koşturur. `RUNG_ORIGIN_COUNTS =
  {0:5, 1:15, 2:tüm dev}`. `--replay` (retrain gerektirmeyen ucuz yol, sadece
  meta_model/bazı target_transform kategorileri için teorik olarak mümkün) ve
  `--workers` (L12 paralellik) **UYGULANMADI** — açık kapsam kararı:
  `asof_regen.py`'nin sandbox'ı (`_asof_sandbox/`) SABİT bir yol, paralel
  `regen_one()` çağrıları birbirini kurcalar (per-process izolasyon
  gerektirir, P6.1 adayı). Kullanıcı bunu "acelemiz yok, bekleriz, yeter ki
  sistematik düzgün olsun" diyerek açıkça onayladı.
  **promote.py**: GATE dilimi üzerinde Ladder-gate → BH-FDR → L7 sırayla;
  hepsi geçerse merge+registry vX+1 (BASİTLEŞTİRİLMİŞ — mevcut sürüm
  kopyalanır+MODEL_CARD'a not düşülür, params.json/feature_list.txt OTOMATİK
  güncellenmez, P6.1 adayı)+ledger; biri düşerse REDDEDER. `benjamini_hochberg()`
  İLK KEZ yazıldı (LAB_PLAN "DM+BH-FDR" diyordu ama hiçbir yerde yoktu) —
  kapsamı Ladder-gate'i GEÇMİŞ adaylar (klasik "tüm m testin p'si" BH-FDR'si
  uygulanamaz, Ladder kaybedenlerin p'sini zaten açığa çıkarmıyor).
  **İncelemede (kod yazılıp TEST EDİLMEDEN önce, statik okumada) 4 gerçek hata
  bulundu**: (1) **L1 sızıntısı** — ilk taslak, Ladder-gate KAYBEDEN bir
  adayın "harmful mi below_threshold mi" ayrımını kendi ham `gate_result`
  verisine bakarak yapıyordu; bu `ladder_gate()`'in BİLEREK gizlediği
  (adaptive-analysis koruması) veriyi arka kapıdan kullanmaktı → düzeltme:
  Ladder kaybı HER ZAMAN jenerik/kanıtsız `below_threshold`; Ladder GEÇTİKTEN
  SONRA (BH-FDR/L7/kabul) dm_p'yi ledger'a yazmak İHLAL DEĞİL — `ladder_gate()`
  kendi tasarımı gereği o an zaten açıklama yapıyor ("geçtiyse... iyileşme
  miktarı da rapor edilir", eval_protocol.py docstring'i). (2) **kapsam dışı
  commit riski** — merge adımı `git add "adm live" "gdz talep"` ile TÜM
  dizinleri stage ediyordu, ilgisiz bir kalıntı sessizce candidate'ın
  commit'ine karışırdı → sadece patch'in dokunduğu dosyalar stage edilir.
  (3) **L0 eksik kapsam** — evaluate.py/apply_and_check.py/promote.py'nin
  KENDİLERİ L0-korumasında değildi (bir agent MAPE formülünü/kabul eşiğini
  değiştirip kendi lehine sonuç üretebilirdi) → preflight.py'nin L0_PROTECTED
  listesine eklendi (12 dosya oldu, test edildi: manifest oluşuyor,
  program.md/promote.py kurcalama exit 1 veriyor). (4) `ledger.decide()`'a
  geçen `bh_verdict` her zaman None geçiyordu → BH-FDR/L7 red noktalarında
  doğru değer (fail/pass) geçecek şekilde düzeltildi.
  **UÇTAN UCA GERÇEK TEST** (ADM/XGB, zararsız no-op marker hipotezi, 5 dev-
  origin, GERÇEK `regen_one()` çağrılarıyla, ~50dk sürdü): baseline MAPE =
  aday MAPE = **3.9429** (BİREBİR AYNI — beklenen, marker hiçbir yerde
  kullanılmıyor), DM p=1.0 (matematiksel olarak doğru: fark=0 → test
  dejenere). Bu, git revert/reapply sırasının, `OUTPUT_DIR` yönlendirmesinin,
  `SKIP_CHRONOS`'un ve MAPE çıkarımının uçtan uca DOĞRU çalıştığının somut
  kanıtı — baseline cache'teki 5 ayrı MAPE'nin ortalaması da raporlanan
  sayıyla birebir tutarlı çıktı. **DUMMY KURU-KOŞU** (§P6'nın ayrı kabul
  kriteri — ledger MEKANİĞİNİ, compute'u DEĞİL, doğrular): 9 hipotez
  kaydedildi (`ledger.py add`, 7 kategori), rung0 (9 kayıt) → rung1 (3 kayıt,
  η=3 successive halving simülasyonu) geçişleri + 1 karar izi (`h1` kabul,
  `h2` below_threshold red, `h3` inconclusive red) — ledger'da tam olarak
  9/12/3 kayıt doğrulandı, `digest` çıktısı Kabul/Ölü/Yeniden-Denenebilir/
  Bekleyen bölümlerini DOĞRU sınıflandırdı (P5.1 taksonomisiyle uyumlu — hiç
  "ÖLÜ" yok çünkü hiçbiri kanıtlı öldürme değildi, ikisi de doğru şekilde
  "YENİDEN DENENEBİLİR"e düştü). Tüm test artefaktları (ledger, kilit,
  önbellek, manifest) temizlendi. `program.md` gerçek CLI arayüzleri + ölçülmüş
  maliyetlerle güncellendi (rung0 ~25-30dk; promote.py'nin GATE değerlendirmesi
  ADM ~84dk / GDZ ~205dk — P3.folds sonrası bu sayılar büyüyecek, bilinçli not
  düşüldü). Sıradaki iş **P6.c1** (ilk gerçek kampanya, GDZ-XGB/LGBM) ya da
  **P3.folds** (fold envanterini büyütme) — kullanıcı onayı bekliyor.

- **2026-07-16 (P5.1 — red taksonomisi: "fikir öldü" ≠ "uygulama bozuktu")** ·
  **Kullanıcı tespiti** (P5 teslim edildikten sonra): "denedik olmadı kısmında LLM
  halüsinasyona düşüp 'bunu yapamadık, çözülemez' diye geçip onu öldürebilir; belki
  gözden kaçan bir şey vardır, yanlış bir bakış açısıdır — modeli kördüğüme
  sokmayalım". Analiz bunu DOĞRULADI: P5'in ilk hali red kaydını tek bir serbest-metin
  `reason` alanına indiriyordu, oysa red İKİ tamamen farklı durumu kapsıyor —
  (a) değişiklik modele ULAŞTI, katkı yok (fikir gerçekten öldü), (b) değişiklik
  modele HİÇ ULAŞMADI (NaN/yanlış kolon/sessiz hata → fikir HİÇ test edilmedi).
  İkisi de aynı "gate'i geçemedi" sonucunu üretiyor; ayırt edilmezse agent (b)'yi
  "sinyal yok" diye yorumlayıp ledger'a KALICI bir yanlış ölüm-ilanı yazıyor,
  sonraki oturum digest'te "TEKRAR ÖNERME" görüp iyi bir fikri bir daha hiç
  denemiyor — ledger'ın kendi amacına (tekrar israfını önlemek) ters düşen,
  görünmez bir körlük. `re-draft` kotası (%10) bunu KURTARMIYORDU: çalışması için
  agent'ın ilk seferde "yanlış uygulama" diye DOĞRU teşhis yazmış olması gerekiyor;
  yanlışlıkla "sinyal yok" yazarsa mekanizma hiç tetiklenmiyor.
  **Çözüm — ASİMETRİK taksonomi**: `decision='rejected'` artık ZORUNLU olarak bir
  `--rejection-type` taşır (5 tür): yeniden-denenebilir olanlar
  (`implementation_issue`, `inconclusive` = GÜVENLİ VARSAYILAN, `below_threshold`)
  ve ÖLDÜRENLER (`no_signal_verified`, `harmful`). Asimetri kasıtlı: **bir fikri
  ÖLDÜRMEK `--evidence` (script çıktısı) ZORUNLU kılar; YAŞATMAK bedavadır** —
  sistem şüphe halinde fikri yaşatma yönünde hata yapar, çünkü yanlışlıkla yaşatılan
  fikrin maliyeti bir round'luk compute, yanlışlıkla öldürülenin maliyeti kalıcı
  körlüktür. Kanıtsız ölüm-ilanı `ledger.py` tarafından REDDEDİLİR (exit 1) ve hata
  mesajı doğru türü ('inconclusive') önerir. `digest` tek bloklu "Reddedilen dallar —
  TEKRAR ÖNERME" listesi (körlüğün asıl kaynağı) İKİYE ayrıldı: "ÖLÜ dallar
  (kanıtla)" ve "YENİDEN DENENEBİLİR dallar — fikir ÖLMEDİ"; imza listesi de
  `ÖLÜ/<tür>` vs `denendi/<tür>` ayrımını basıyor (ham 'rejected' etiketi
  agent'ı körleştiriyordu). Tür taşımayan ESKİ kayıtlar YAŞIYOR sayılır (güvenli
  taraf). program.md: §4.1 taksonomi tablosu + "kanıtın yoksa doğru cevap
  inconclusive" + §5 re-draft artık "YENİDEN DENENEBİLİR dallar"a bakıyor +
  8. durdurma sinyali (bir round'da adayların yarısından fazlası
  `implementation_issue` ise → sorun hipotezlerde değil UYGULAMADA, dur ve insana
  bildir) + kapanış kontrol listesine "hiçbir fikri kanıtsız gömdüm mü?".
  Test: türsüz red → exit 1; kanıtsız `no_signal_verified` → exit 1; 4 tür de
  doğru sınıflanıp digest'te doğru bölüme düştü. **Migrasyonda gerçek bug bulundu**:
  `PRAGMA table_info` kolon ADINI index 1'de döndürüyor, index 0 (cid) okunduğu için
  `_migrate` "hiç kolon yok" sanıp taze DB'de `ALTER TABLE`'ı patlatıyordu — testte
  yakalandı, düzeltildi; eski-şemalı DB göçü ayrıca doğrulandı (eski kayıt korundu).
  Ayrıca §C'ye **P8 (dışarıdan izleme/tracking)** eklendi — kullanıcı talebi, henüz
  tasarlanmadı, §P8'de ham ihtiyaç listesi var (pano L1 gereği locked skor GÖSTEREMEZ).

- **2026-07-16 (P5 tamamlandı — ledger + program.md; P6.0.1 L0 düzeltmesi)** ·
  P5 öncesi iki BLOKER bulundu ve kullanıcıya sorulup karara bağlandı.
  **(1) rapidfuzz yok**: §P5 dedup'ı `rapidfuzz (kurulu)` diye tarif ediyordu ama
  ortamda YOK (thefuzz/fuzzywuzzy/Levenshtein/jellyfish de yok; duckdb 1.5.0 var),
  L14 kurulumu yasaklıyor → kullanıcı onayıyla stdlib'e geçildi. **İlk deneme
  `difflib.SequenceMatcher` KARAKTER benzerliğiydi ve ÖLÇÜMDE ÇÖKTÜ**: yeniden
  ifade edilmiş AYNI fikir 0.44, aynı kalıpla yazılmış FARKLI feature 0.65 —
  sıralama TERSTİ, yani hiçbir eşik bu ikisini ayıramazdı (dedup katmanı fiilen
  ölü olurdu; T4 smoke'unda yakalandı: tekrar yalnızca imza katmanıyla
  yakalanıyor, metin katmanı hiç ateşlemiyordu). Ayırt edici olanın cümle kalıbı
  değil DOMAIN TERİMİ olduğu görülüp içerik-kelimeleri (stopword'süz) üzerinden
  ÖRTÜŞME KATSAYISINA geçildi (Jaccard DEĞİL: kısa/özet ifade uzun halin alt
  kümesidir, Jaccard onu 0.25'e düşürüp kaçırıyordu; örtüşme 1.0 veriyor).
  `ledger.py selftest` kalıcı kalibrasyon testi olarak eklendi (P4'ün
  `--calibration-test`'iyle aynı felsefe): 6/6 GEÇTİ, ayrım net (YAKALA=1.00 vs
  AYIR≤0.667, eşik 0.80). Bilinen sınırlama dürüstçe not edildi: token ölçütü
  "dew-point" vs "dewpoint" yazım varyantını aynı saymaz — o kaçak imza katmanına
  ve agent'ın digest okuma yükümlülüğüne kalır.
  **(2) L0 hash koruması fiilen boştu (P6.0.1)**: `preflight.py`'nin
  `L0_PROTECTED` listesi `splits/split_manifest.json` yolunu arıyordu, ama P3
  dosyaları `state/split_{adm,gdz}.json` adıyla yazmıştı; `_build_manifest()`
  var-olmayan yolları SESSİZCE atladığı için manifest yalnızca 3 .py dosyasını
  koruyordu. Yani §B-L0'nun açıkça yazma-yasaklı ilan ettiği split dilimleri ve
  DONMUŞ τ eşikleri korumasızdı — bir agent `tau_gdz.json`'u düşürse preflight
  "L0 manifest OK" basardı. (P6.0 kilit testleri geçmişti çünkü kilit ayrı
  mekanizma; yol kayması kimsenin testine düşmemişti.) Yollar gerçek P3
  çıktılarıyla hizalandı, eksik yol artık UYARI basıyor. 6 senaryo test edildi
  (manifest 8 dosya; split_gdz kurcalama → exit 1; tau_gdz kurcalama → exit 1;
  temiz geçiş → exit 0; kayıp dosya → UYARI; py_compile). Ayrı commit (6b24523).
  **P5 gövdesi**: `campaign/ledger.py` (DuckDB; hypotheses/rung_results/decisions
  tabloları; add/rung/decide/digest/dedup-check/selftest; L4 gereği her çağrı
  bağlantıyı açıp KAPATIR). Digest smoke'unda GERÇEK bir kusur görüldü ve
  düzeltildi: imza engelleme listesi `setdefault` ile imza başına İLK kaydı
  gösteriyordu, round-DESC sıralamada daha yeni bir "pending" deneme aynı imzanın
  REDDEDİLMİŞ denemesini gizliyordu — yani agent'ın görmesi en kritik bilgi
  ("bu zaten denendi ve reddedildi") tam da kaybolan bilgiydi; artık imza başına
  TÜM denemeler + `<-- REDDEDİLMİŞ` bayrağı basılıyor. `campaign/program.md`
  yazıldı (anayasa, L13 araç-bağımsız): hedef metrik, L0/L1 dosya izinleri,
  7 kategori + gerçek proje örnekleri, "HPO kategori DEĞİL, kategori İÇİNDE arama
  biçimi", her round ≥1 removal, 8 adımlı round akışı (birebir komutlarla —
  mevcut script arayüzleriyle karşılaştırılıp doğrulandı; apply_and_check/
  evaluate/promote P6'da doğacak, program.md bunu açıkça işaretliyor), search
  policy %70/%20/%10 + parent_node_id ağaç disiplini, L16 domain-akıl yürütme
  (4 zorunlu soru + `--groupby`/`--correlate` "sabit pil TAVAN değil"),
  DIAGNOSIS iki-katman kuralı (YORUM sayısal iddia içeremez), web-araştırma
  tetikleyicisi, L14/L15/L11 sınırları, 6 durdurma sinyali. program.md kendini
  L0 ilan ettiği için `preflight.py`'nin L0 listesine EKLENDİ (aksi halde P6.0.1'de
  düzeltilen hatanın aynısı olurdu: kağıtta koruma, kodda yok) — kurcalama testi
  exit 1 verdi, korunan dosya 9'a çıktı. **Ledger .gitignore'a alındı, KASITLI**:
  §P6 adım 7 reddedilen hipotezi `git reset --hard` ile geri alıyor; ledger
  takip edilseydi reset red kaydını da silerdi — saklamak istediğimiz hafızanın
  ta kendisini. Sıradaki iş P6 (kampanya koşucusu + kuru-koşu) ya da P3.folds
  (kullanıcı onayı bekliyor).

- **2026-07-16 (P4 tamamlandı — diagnostic motoru, kalibrasyon testi GEÇTİ)** ·
  `campaign/diagnose.py` yazıldı: (A) sabit pil — `eval_protocol.py`'nin REGEN+
  actuals join altyapısını reuse edip TÜM origin'leri saatlik tek tabloya dökuyor
  (ADM 1776 saat, GDZ benzer), `HOUR_BLOCKS`/`DAY_TYPE_GROUPS`'u `monitoring/
  scorecard.py`'den (ADM+GDZ ortak) BİREBİR kopyalıyor (canlı koda bağımlı
  olmadan çalışabilsin diye elle senkron — kayma olursa kalibrasyon testi
  yakalar), + day_of_week + is_day_after_holiday (`holiday_calendar.
  build_event_window_map`'in "post_1" etiketleri — B10'un "12 Temmuz" geçiş-günü
  bulgusunun genellenmiş hali). Segment ekseni: hour_block, day_type_group,
  day_of_week, is_day_after_holiday, hour_block×day_type_group — her biri için
  priority=hacim×(segment_MAPE−global_MAPE), sistematik-mi (tek-örneklem
  t-testi), 4-model ortak-yön (L16 "hepsi aynı yöne mi sapıyor" sorusu doğrudan
  karşılanıyor). Sürekli-değişken kontrolü (residual×sıcaklık/GHI, bucket MAPE+
  Pearson) ADM'de çalışıyor; GDZ REGEN'de hava kolonu yok, açıkça "mevcut değil"
  raporlanıyor (uydurulmadı). Residual ACF (lag 1/24) eklendi. **Segment-
  conditional SHAP**: `cv365_shap.py`'nin düzeltilmiş `_shap_for_hybrid`'i
  (dow-mask bug fix, 2026-07-14) taşındı + L6 (interventional mod + 100-200
  satır background) EKLENDİ — `shap.kmeans()`'in döndürdüğü legacy `DenseData`
  masker'ı güncel `TreeExplainer` API'siyle uyumsuz çıktı (`InvalidMaskerError`,
  smoke testte bulundu) → düz rastgele DataFrame örneği kullanıldı (L6'nın
  "K-Means/RASTGELE" seçeneğiyle aynen uyumlu). ADM/XGB smoke-testinde SHAP
  uçtan uca çalıştı (n=400 örnek, en yüksek |SHAP|: Last_Workday_Lag,
  Mean_Last_3_Days_Same_Hour, lag_24_chain_clean — beklenen lag-ağırlıklı
  desen). GDZ SHAP bu sürümde YOK — `train_and_predict_gbdt` (GDZ) eğitilmiş
  model nesnelerini dışarı döndürmüyor, ayrı bir P4.1 adayı olarak not edildi
  (uydurma sonuç yerine açık "atlandı" mesajı). (B) Açık uçlu sorgu
  (`--groupby`/`--correlate`) smoke-testte doğrulandı — `--groupby
  day_of_week,hour_block` en yüksek priority'yi Pazartesi+PV bloğunda buldu
  (n=70, kullanıcının önceki oturumda vurguladığı "Pazartesi geçişi" bulgusuyla
  tutarlı). **Kalibrasyon testi** (`--calibration-test`): İLK ÇALIŞTIRMADA
  B10-ADM FAIL verdi — ham `ENSEMBLE_pred` (postprocess ÖNCESİ) kontrol
  ediliyordu, PV blogunda bias=-16.51 (ters yön) çıktı; kök neden: ADM'nin
  postprocess'i (B2 bulgusu, +10/+15 MWh donmuş PV-bias düzeltmesi) TAM DA bu
  sapmayı telafi etmek için var. `FINAL_pred`'e (gerçek teslim edilen değer,
  B10'un orijinal teşhisinin dayandığı temsil) geçilince PV bias=+6.86 (doğru
  yön) çıktı → **GEÇTİ**. GDZ-B10 (gece/akşam under-forecast) ilk denemede
  zaten GEÇTİ. Bu, motorun kendi doğrulamasının gerçek bir hata yakaladığı
  somut bir örnek (LAB_PLAN §P4-B'nin amacı). B6/B12/B8 motorun kapsamı dışı
  olarak N/A işaretlendi (gerekçe kalibrasyon çıktısında). `py_compile` fast-fail
  önceden yapıldı. DIAGNOSIS_{ADM,GDZ}_{FINAL,XGB}.md dosyaları smoke-test
  çıktısı olarak commit'e dahil edildi (gerçek P4 kanıtı, silinmedi).

- **2026-07-16 (P3 tamamlandı — eval protokolü, kod+smoke-test)** ·
  `campaign/eval_protocol.py` + `campaign/judge.py` yazıldı, uçtan uca smoke-test
  edildi. **Fold envanteri**: `build_fold_table()` mevcut REGEN cache'ini
  (ADM 37, GDZ 90 origin — P3.folds'un hedeflediği ~365'in altında, ayrı ayrı
  §C satırı olarak BEKLİYOR bırakıldı) master parquet actuals'ıyla join edip
  origin×model bazında MAPE üretiyor. **Split**: `make_split()` KRONOLOJIK
  (rastgele DEĞİL — sızıntıyı önlemek için locked her zaman en yeni dilim)
  dev/gate/locked ≈%60/25/15 böler; sonuç `campaign/state/split_{adm,gdz}.json`'a
  `"preliminary": true` etiketiyle yazıldı — P3.folds bitince BİLİNÇLİ olarak
  yeniden üretilmesi gerektiği split JSON'un kendi içinde not edildi (otomatik
  büyümüyor, L0 "üretim sonrası READ-ONLY" kuralı gereği). **L0 kilidi**:
  `_update_lock()`/`verify_lock()` eval_protocol.py + split JSON'un SHA256'sını
  `campaign/state/eval_lock.json`'a yazıp doğruluyor — smoke-testte `verify_lock()`
  her iki tenant için de `True` döndü. **DM testi**: paired, Newey-West HAC
  varyans (Bartlett çekirdeği) + Harvey-Leybourne-Newbold küçük-örneklem
  düzeltmesi (T küçük olduğu için — naif t-test L9 gereği YASAK, kullanılmadı).
  **Ladder gate**: τ = GATE dilimindeki baseline MAPE serisinin blok-bootstrap
  SE'si (`compute_tau()`, kampanya başında donuyor); smoke-testte ADM τ=0.48,
  GDZ τ=0.35. Doğrulama gözlemi (davranışı KANITLADI): GDZ'de ENSEMBLE vs XGB
  DM testi p=0.049 (klasik anlamda "anlamlı") ama delta=0.20 < τ=0.35 olduğu
  için `ladder_gate()` yine de `{"passed": False}` döndü — yani eşik KASITLI
  OLARAK düz anlamlılıktan daha katı (çoklu-karşılaştırma/adaptif-analiz
  koruması, audit'in pivot notundaki "adaptive-data-analysis korumaları" hedefi
  ile tutarlı). **Judge (L1)**: `judge.py` ayrı process olarak locked dilimi
  okuyor, stdout'a SADECE GEÇTİ/KALDI/BUDGET_ASILDI basıyor; denetim izi
  (`judge_ledger.json`) kasıtlı olarak sayısal skor İÇERMİYOR (sadece karar+
  zaman damgası+bakış no). Bakış-sayacı smoke-testte 6 kez çağrılarak doğrulandı:
  5/5 "GEÇTİ", 6. çağrı "BUDGET_ASILDI" ile reddedildi (LAB_PLAN §B-L1 "kampanya
  başına maks 5 bakış"). Smoke-test ledger'ları (`campaign_id=smoketest_r1`)
  gerçek kampanyalarla karışmasın diye temizlendi; split/tau/lock dosyaları
  KALICI (gerçek P3 çıktısı). `py_compile` fast-fail önceden yapıldı (L3
  deseni). **Açık not**: fold-level loss şu an origin başına TEK skaler MAPE
  (T+1+T+2 birleşik, 48h) — horizon-ayrık analiz `build_fold_table(horizon=...)`
  parametresiyle zaten destekleniyor ama split/tau varsayılanı birleşik.

- **2026-07-16 (P2 tamamlandı — loglama yükseltmesi)** · İlk adım (`campaign/
  P2_eksik_log_audit.md`): forecast_log şeması (`monitoring/schema.py`) tahmin
  sonucu + ensemble/postprocess zincirini iyi kapsıyor ama eğitim tarafını hiç
  kapsamıyor — `model_versions`/`feature_snapshot_ref` alanları şemada VAR ama
  pratikte hep boş (`"{}"`/`None`, gerçek forecast_log'dan doğrulandı); best_iteration/
  train-window/sample-weight/feature-hash/fit-süresi/kütüphane-sürümü hiçbir yerde
  yok; Chronos quantile'ları HESAPLANIP medyana indirgendikten sonra atılıyor (ADM:
  `chronos_manager.py::predict_horizon`; GDZ: `04_predict_48h.py::predict_chronos`).
  `campaign/training_meta.py` yazıldı (tenant'a dokunmayan paylaşılan modül) ve HER
  İKİ tenant'ın `pipeline/04_predict_48h.py`'sine SARMALAYICI olarak bağlandı:
  ADM `_predict_recursive` fonksiyon-adı-yeniden-bağlama (`_predict_recursive =
  wrap_predict_recursive_adm(...)`) ile, GDZ `train_and_predict_gbdt` aynı desenle —
  ikisinde de orijinal fonksiyon GÖVDESİ değişmedi, sadece egitim BİTTİKTEN SONRA
  `manager.model`'i (ADM) veya zaten-import-edilmiş pure fonksiyonları tekrar
  çağırarak (GDZ — train1/train2/sw1/sw2 fonksiyon-içi lokal olduğu için dışarıdan
  erişilemiyordu) training_meta.json üretiliyor. **best_iteration YAKLAŞIKLIĞI**:
  ENABLE_GBDT_REFIT açıkken manager'lar erken-durdurmayla bulunan best_iteration'ı
  n_estimators=best_iter ile TAM veride refit ediyor (early-stopping olmadan) — bu
  yüzden refit sonrası modelin kendi `.best_iteration` özniteliği boş dönüyor;
  `get_params()['n_estimators'/'iterations']` proxy'si kullanıldı. Doğrulama: ADM
  smoke testinde proxy değerleri (166/134) konsol logundaki "Erken durdurma ile en
  iyi iterasyon" mesajlarıyla BİREBİR eşleşti. Chronos quantile'ları için gerçek
  discard noktası fonksiyon GÖVDESİ İÇİNDE olduğu için (medyan indirgemesi oradan
  önce yapılamıyor) küçük, try/except korumalı bir ekleme gerekti: ADM
  `src/chronos_manager.py::predict_horizon` içine, GDZ `04_predict_48h.py::
  predict_chronos` içine — ikisi de `campaign.training_meta.log_chronos_quantiles`'ı
  çağırıp TÜM quantile matrisini (ADM: 24×3, GDZ: 48×9) parquet+fallback-flag JSON
  olarak `_logs/{adm,gdz}/chronos_quantiles/`'a yazıyor, hata durumunda tahmin
  akışını ASLA bozmuyor (try/except + uyarı print). **Regresyon doğrulaması**: her
  iki tenant'ta smoke testler AYNI girdiyle tekrar koşuldu — ADM ensemble ortalaması
  1641.1 MWh, GDZ T2 ensemble 2320.0 MWh, ikisi de değişikliklerden ÖNCEKİYLE
  BİREBİR AYNI (davranış değişmedi), `Basarili: 1 | Hata: 0` korundu, hiçbir
  `[TrainingMeta]` uyarısı basılmadı. `py_compile` ile fast-fail kontrolü de
  (L3 deseniyle aynı prensip) önceden yapıldı. Bilinen sınırlama: GDZ'de
  `fit_seconds` 3 model + T1/T2 için TEK toplam ölçüm (per-model ayrım için
  `train_and_predict_gbdt` gövdesine ek hook gerekir — P2.1 adayı, açık TODO
  olarak `training_meta.py`'de `_caveat` alanında not edildi).

- **2026-07-16 (P1 tamamlandı — v0.1 model registry)** · `campaign/build_registry.py`
  yazıldı ve çalıştırıldı: 8/8 kombinasyon (ADM/GDZ × xgboost/lgbm/cat/chronos) için
  `models_registry/<tenant>/<model>/v0.1/{params.json, training_regime.json,
  feature_list.txt, MODEL_CARD.md}` üretildi. ADM'de params.json base-fallback dict'i
  (`src/model_manager.py:67`, `lightgbm_manager.py:72`, `catboost_manager.py:88`'den
  aynen) + gerçek `best_params_*_sagemaker_hpo.json` dosyalarının `.update()` merge'ü
  ile hesaplandı (spot-check: XGB weekday n_estimators 1000→320, tree_method eklendi
  — JSON'un gerçekten üzerine yazdığı doğrulandı). GDZ'de HPO yok (B5) — params.json
  doğrudan `live/pipeline/04_predict_48h.py:62`/`src/gbdt_backtest.py:58`/
  `src/catboost_backtest.py:34`'teki sabit dict'leri taşıyor. `training_regime.json`
  ADM için `config_live.py`'yi, GDZ için `config.py`+`config_live_gdz.py`'yi DİNAMİK
  import ile okuyor (statik kopya değil — script her çalıştığında o anki config'i
  yansıtır). `feature_list.txt` gerçek feature matrix parquet'lerinden (ADM: 157 kolon/
  74.400 satır; GDZ: benzer) kolon+dtype dump'ı — P0.smoke'un ürettiği dosyalar
  kullanıldı. `MODEL_CARD.md` audit §G bulgularını (B1/B5/B6/B7/B8/B10/B12/B13/B14/B15)
  model bazında eşleyecek şekilde yazıldı. Registry, canlı OneDrive koduna hiç
  dokunmadan sadece `C:\dev\stlf-lab` içinde üretildi (L8).

- **2026-07-16 (P0 + P0.smoke tamamlandı — laptop 2 kurulumu)** · OneDrive senkron
  kontrolü: `adm live/data/master.parquet` (74.832 satır) ve `gdz talep/Input/GDZ_MASTER.parquet`
  (74.833 satır) ikisi de tam senkronize, placeholder değil — sorun yok. `bootstrap_lab.py`
  ilk çalıştırmada ÇÖKTÜ: `patch_file`'da `re.subn(pattern, replacement, ...)` çağrısında
  `replacement` düz string olarak verildiği için, hedef yol `C:\dev\stlf-lab\delivery`
  içindeki `\d` (`\dev`'den) Python re modülü tarafından geçersiz bir replacement-escape
  sanılıp `re.PatternError: bad escape \d` fırlattı — OneDrive'la ilgisiz, deterministik
  bir script bug'ı (hedef `C:\dev\...` olduğu sürece her makinede patlar). Düzeltme:
  `re.subn(pattern, lambda m: replacement, ...)` (backslash-escape yorumlamasını bypass
  eder). Düzeltme sonrası bootstrap TAMAM koştu, 8/8 DOGRULAMA [OK]. Yan not: `git commit`
  adımı bu makinede `user.name`/`user.email` tanımsız olduğu için başarısız oldu (git config
  global olarak değiştirilmedi — kullanıcıya bırakıldı); `C:\dev\stlf-lab` git-init edilmiş
  ama ilk commit yok, dosyalar stage'de bekliyor. Ortam kontrolü: Python 3.13.7,
  xgboost/lightgbm/catboost/shap/duckdb/torch/chronos hepsi kurulu — pip install
  gerekmedi (L14 ihlali yok). `setx PYTHONUTF8 1` çalıştırıldı (registry'ye yazıldı;
  bu oturumdaki alt-process'lerde henüz `$env:PYTHONUTF8` boş görünüyor — yeni bir
  interaktif terminalde etkinleşmesi bekleniyor, ADM/GDZ script'lerine inline
  `PYTHONUTF8=1` verilerek smoke testler zaten sorunsuz çalıştı). Smoke testler:
  her iki tenant'ta da son actual tarih 2026-07-15 (ADM ve GDZ master'da doğrulandı)
  → smoke günü 2026-07-12 (`son actual - 3 gün`) seçildi. ADM
  (`backtest_walkforward.py --start 2026-07-12 --end 2026-07-12 --force`):
  **Basarili: 1 | Hata: 0**, teslim `ADM_forecast_2026-07-12.xlsx`. GDZ
  (`backtest_walkforward_gdz.py --start 2026-07-12 --end 2026-07-12`):
  **Basarili: 1 | Hata: 0**, teslim `GDZ_forecast_2026-07-12.xlsx` (bir Sanity UYARI
  var — saat 7'de %25 out-of-band, bloklayıcı değil). Log izolasyonu doğrulandı:
  `C:\dev\stlf-lab\_logs\{adm,gdz}\forecast_log\...\target_date=2026-07-12` altında
  yazıldı; canlı OneDrive'daki `2026-07-12` adlı dosyaların değişiklik tarihleri
  2026-07-11/12 (bugünden, 2026-07-16'dan önce) — smoke test canlı dosyalara
  DOKUNMADI, mtime kontrolüyle doğrulandı. P0/P0.smoke §C'de TAMAM işaretlendi.
  P1 (build_registry.py) bu oturumda başlanmadı — kullanıcı onayı bekleniyor.

- **2026-07-16 (P4 açık-uçlu sorgu eklendi)** · Kullanıcı önceki düzeltmeyi ("day_of_week +
  is_day_after_weekend") YETERSİZ buldu — "bunun dışında da olabilecek TÜM kombinasyonlar,
  sıcaklığa göre nasıl değişmiş vs, kendisi bakabilsin" dedi. P4 ikiye ayrıldı: (A) SABİT
  pil artık day_of_week + geçiş-bayrakları YANINDA sürekli-değişken kontrolü de içeriyor
  (residual × sıcaklık/GHI/nem bucket'lanmış MAPE — "pik-sıcaklık kaçtı mı" sorusunun tek
  bir sabit tanıma bağlı olmayan genel hali); (B) YENİ: `--groupby`/`--correlate` ile AÇIK
  UÇLU sorgu modu — agent feature matrisindeki HERHANGİ bir kolonla kendi hipotezini
  doğrudan test edebilir, önceden tanımlı segment listesiyle sınırlı değil. Sabit pil
  başlangıç noktası, tavan değil. Bu, laptop 2'ye geçiş öncesi son netleştirme —
  LAB_PLAN.md artık P0 dışında tasarım olarak TAMAMLANMIŞ sayılıyor.
- **2026-07-16 (kapsam netleştirmesi — "her yol mübah mı", domain-akıl yürütme)** ·
  Kullanıcı iki soru sordu: (1) "sistem sadece HPO mu deniyor, yoksa Pazar/Pazartesi
  geçişi, pik kaçırma gibi feature'ları da mı bulacak?", (2) "capability nedir, her yol
  mübah mı?". Cevaben üç yeni kural eklendi: **L14** (yeni paket kurulumu yasak —
  Karpathy'nin kısıtı), **L15** (model ailesi kampanya boyunca sabit — 5. model adayı
  ayrı, önceden kilitli bir kapı), **L16** (teşhis mekanik segment-taramasıyla
  sınırlı kalamaz — agent'a "pik-sıcaklık kaçtı mı, sistematik mi rastgele mi, 4 model
  aynı yöne mi sapıyor, modelin göremediği bir şey mi var" tarzı domain-akıl yürütme
  ZORUNLU kılınır, program.md bunu açıkça sorar). P4'e somut bir BOŞLUK bulundu ve
  düzeltmesi yazıldı: mevcut `DAY_TYPE_GROUPS` (scorecard.py) tüm hafta içi günlerini
  TEK grupta topluyor — Pazartesi'ye özel bir sorun bu gruplamada görünmez olurdu;
  `diagnose.py` kendi ek ekseni olarak day_of_week + is_day_after_weekend/holiday
  bayraklarını ekleyecek (scorecard'ın gruplamasını doğrudan reuse ETMEYECEK). P5'e
  7 hipotez kategorisinin HER BİRİ için bu projeden somut, gerçek örnek tablosu eklendi
  (B6/B8/B13/B14 audit bulgularına bağlı) — "HPO sadece bir kategori içindeki arama
  biçimi, kategori tekeli değil" netleştirildi. Kullanıcı bu oturumu burada kapatıp
  yeni bir sohbette devam edecek — LAB_PLAN.md bu haliyle sıfır bağlamla devralınabilir
  durumda (P0 hâlâ laptop 2'de ÇALIŞTIRILMADI, sıradaki iş budur).
- **2026-07-16 (P6.0 tamamlandı — sıralama/eşzamanlılık + preflight.py)** · Kullanıcının
  "8 model için ayrı subagent mi hepsi beraber mi, cost-efficiency" sorusu ayrı bir plan
  turunda (AskUserQuestion) netleştirildi: **SIRALI kampanya** (L11) — 8 kombinasyon
  hiçbir zaman paralel LLM-agent olarak koşmaz (gerekçe: DuckDB tek-yazıcı + GBDT/Chronos
  compute çakışması + bugün 2 paralel Explore subagent'ının bile session-limit'e
  takılması); round-içi fold-evaluation'lar SINIRLI OS-process paralelliği kullanabilir
  (L12, LLM değil saf compute). Kullanıcı ayrıca kampanyanın Claude Code'a kilitlenmemesini
  istedi ("opencode üzerinden de yapabilirim, herhangi bir agent'tan devam ettirebileceğim
  şekilde olsun") → **L13**: program.md ve round protokolü araç-bağımsız yazılır, `/loop`
  sadece opsiyonel bir sürücüdür. Öncelik kuyruğu netleşti (GDZ-XGB/LGBM ilk).
  `campaign/preflight.py` yazıldı ve GERÇEKTEN test edildi (7 senaryo, hepsi geçti):
  ilk kilit alma, farklı-kampanya-red (heartbeat taze), aynı-kampanya-heartbeat-tazeleme,
  release, release-sonrası-yeniden-alma, 12 saat aşıldığında terk edilmiş kilidi devralma,
  L0-korumalı dosya (preflight.py'nin kendisi) değiştirilince round'un geçersiz sayılması.
  **ÖNEMLİ TASARIM DÜZELTMESİ testte bulundu**: ilk taslak kilidi PID-canlılığıyla
  koruyordu — ama preflight.py her çağrıda taze bir alt-process'te çalışıp hemen çıktığı
  için PID kontrolü HER ZAMAN "sahip artık çalışmıyor" diyordu (kilit fiilen işe
  yaramıyordu). Heartbeat/TTL'e (12 saat eşik) çevrildi — hem bu sorunu çözdü hem de
  L13 (araç-bağımsızlık) ile daha tutarlı (PID/process-ağacı davranışı araçtan araca
  değişebilir, zaman damgası değişmez). `bootstrap_lab.py` artık `campaign_templates/`
  altındaki şablonları (preflight.py) lab kurulumunda `campaign/`'e kopyalıyor.
- **2026-07-15 (v2 — yürütme modeli netleşti)** · Kullanıcı sorusu üzerine ("teşhisi kim
  koyacak, API call mi gidecek?") L9/L10 kuralları eklendi ve P5/P6 yeniden yazıldı:
  kampanyanın beyni Claude Code oturumudur (LLM API çağrısı YOK), Python script'leri
  deterministik araç+hakemdir (promote.py istatistiksel kapıları içeride kontrol eder,
  agent kendini "iyileşti" ilan edemez). Referans doğrulandı: Karpathy autoresearch
  (github.com/karpathy/autoresearch) aynen bu desen — agent + program.md + TSV ledger +
  git keep/discard; bizim eklerimiz istatistiksel kapılar (DM/BH/Ladder/Judge), rung
  bütçeleri, hipotez tipolojisi, iki-katmanlı DIAGNOSIS (makine-sayı / agent-yorum
  ayrımı). Embedding'li dedup L9 ile çelişiyordu → canonical_signature + rapidfuzz'a
  çevrildi. Döngü sürücüsü: /loop veya elle round oturumları; her round taze oturumla
  devralınabilir (durum diskte).
- **2026-07-15 (v1)** · Plan kullanıcı tarafından onaylandı (laptop 1 oturumu). Kullanıcının
  4 revizyonu kurallara işlendi: Chronos compute politikası (L5), SHAP background
  örneklemesi (L6), py_compile fast-fail (L3), Hakem/Judge izolasyonu (L1),
  DuckDB senkron koşucu (L4). Kararlar: lab OneDrive DIŞI (C:\dev\stlf-lab, laptop 2,
  32GB+CUDA); v0.1 snapshot = kod+config+params+MODEL_CARD (artefakt yok); ilk hedef
  tek-model kampanyaları; ilk kampanya adayı GDZ-XGB/LGBM (hiç HPO görmedi).
  bootstrap_lab.py yazıldı (OneDrive: çağatay/stlf-lab-bootstrap/). Eski plandan devir:
  F1.B/F2/F3/F4/F5 hattı bu sisteme katlandı; F7.x gözlemlenebilirlik düğümleri ve
  canlı governance (K0/K1) MODEL_AUDIT dokümanında yaşamaya devam ediyor.

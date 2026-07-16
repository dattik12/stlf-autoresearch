# DIAGNOSIS — GDZ / FINAL

> Otomatik üretildi: `campaign/diagnose.py --target GDZ FINAL` (2026-07-16T09:20:03.448288+00:00). LAB_PLAN.md §P4.

## A) MAKİNE-ÜRETİMİ SAYISAL BULGULAR (agent DEĞİŞTİRMEZ)

Toplam gözlem: 1946 saat (2026-06-01 00:00:00 → 2026-07-13 00:00:00)

### Segment öncelik tablosu (priority = hacim × (segment_MAPE − global_MAPE))

| eksen | en-öncelikli segment | n | segment_MAPE | global_MAPE | priority | bias | sistematik? | 4-model ortak-yön? |
|---|---|---|---|---|---|---|---|---|
| hour_block | hour_block=evening | 405 | 3.602 | 3.092 | 206.38 | -42.56 | True | True |
| day_type_group | day_type_group=pazar | 265 | 3.761 | 3.092 | 177.27 | -23.34 | True | True |
| day_of_week | day_of_week=0 | 266 | 4.354 | 3.092 | 335.53 | -68.65 | True | True |
| is_day_after_holiday | is_day_after_holiday=True | 48 | 10.462 | 3.092 | 353.76 | -198.58 | True | True |
| hour_block_x_day_type | hour_block=evening, day_type_group=cumartesi | 60 | 5.776 | 3.092 | 161.02 | -48.89 | True | False |

### Sürekli-değişken kontrolü (residual × hava)

- `wx_temp_fcst`: mevcut değil/yetersiz (kolon yok)
- `wx_ghi_fcst`: mevcut değil/yetersiz (kolon yok)

### Residual ACF (otokorelasyon — döngüsel/kararsız hata sinyali)

- lag_1: 0.754
- lag_24: 0.308

### Segment-conditional SHAP

ATLANDI: --no-shap

### Hipotez kategorisi eşleme notu (mekanik, agent'ın YORUM'unun yerini TUTMAZ)

priority yuksek + systematic_bias=True -> feature_pm/loss_objective adayi; common_bias_direction=True (4 model ayni yone sapiyor) -> ortak eksik sinyal, feature_pm adayi; common_bias_direction=False -> ensemble/meta_model adayi; residual ACF yuksek -> data_quality/target_transform adayi (donemsel/otokorele hata, tek-seferlik feature yetmez).

---

## B) AGENT YORUMU (elle doldurulur — SAYISAL İDDİA İÇEREMEZ)

> Buraya yazılan cümleler yukarıdaki (A) bölümündeki sayılara REFERANS verebilir ama YENİ bir sayı ÜRETEMEZ (L9). Domain-akıl-yürütme soruları (L16): model pik-sıcaklık saatlerini mi kaçırıyor? bu segment sistematik mi rastgele mi sapıyor? 4 model aynı yöne mi sapıyor (ortak eksik sinyal) yoksa dağılıyor mu (ensemble sorunu)? modelin GÖREBİLECEĞİ bir feature var mı, yoksa bilgi eksik mi?

_(doldurulmadı)_

## ARAŞTIRMA GEREKİR (sayısal kanıtsız açık sorular — ayrı bölüm, L16)

_(doldurulmadı)_


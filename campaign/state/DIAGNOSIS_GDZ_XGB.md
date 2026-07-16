# DIAGNOSIS — GDZ / XGB

> Otomatik üretildi: `campaign/diagnose.py --target GDZ XGB` (2026-07-16T09:22:05.929612+00:00). LAB_PLAN.md §P4.

## A) MAKİNE-ÜRETİMİ SAYISAL BULGULAR (agent DEĞİŞTİRMEZ)

Toplam gözlem: 1946 saat (2026-06-01 00:00:00 → 2026-07-13 00:00:00)

### Segment öncelik tablosu (priority = hacim × (segment_MAPE − global_MAPE))

| eksen | en-öncelikli segment | n | segment_MAPE | global_MAPE | priority | bias | sistematik? | 4-model ortak-yön? |
|---|---|---|---|---|---|---|---|---|
| hour_block | hour_block=pv | 567 | 3.862 | 3.412 | 255.04 | -34.46 | True | True |
| day_type_group | day_type_group=pazar | 265 | 3.96 | 3.412 | 145.15 | -8.32 | False | True |
| day_of_week | day_of_week=0 | 266 | 5.3 | 3.412 | 502.14 | -86.04 | True | True |
| is_day_after_holiday | is_day_after_holiday=True | 48 | 11.62 | 3.412 | 393.95 | -220.91 | True | True |
| hour_block_x_day_type | hour_block=pv, day_type_group=hafta_ici | 406 | 3.78 | 3.412 | 149.16 | -43.55 | True | True |

### Sürekli-değişken kontrolü (residual × hava)

- `wx_temp_fcst`: mevcut değil/yetersiz (kolon yok)
- `wx_ghi_fcst`: mevcut değil/yetersiz (kolon yok)

### Residual ACF (otokorelasyon — döngüsel/kararsız hata sinyali)

- lag_1: 0.719
- lag_24: 0.316

### Segment-conditional SHAP

ATLANDI: GDZ SHAP entegrasyonu bu surumde yok (train_and_predict_gbdt GDZ'de model nesnelerini disariya dondurmuyor, cv365_shap.py deseninin GDZ portu ayri bir P4.1 adayi)

### Hipotez kategorisi eşleme notu (mekanik, agent'ın YORUM'unun yerini TUTMAZ)

priority yuksek + systematic_bias=True -> feature_pm/loss_objective adayi; common_bias_direction=True (4 model ayni yone sapiyor) -> ortak eksik sinyal, feature_pm adayi; common_bias_direction=False -> ensemble/meta_model adayi; residual ACF yuksek -> data_quality/target_transform adayi (donemsel/otokorele hata, tek-seferlik feature yetmez).

---

## B) AGENT YORUMU (elle doldurulur — SAYISAL İDDİA İÇEREMEZ)

> Buraya yazılan cümleler yukarıdaki (A) bölümündeki sayılara REFERANS verebilir ama YENİ bir sayı ÜRETEMEZ (L9). Domain-akıl-yürütme soruları (L16): model pik-sıcaklık saatlerini mi kaçırıyor? bu segment sistematik mi rastgele mi sapıyor? 4 model aynı yöne mi sapıyor (ortak eksik sinyal) yoksa dağılıyor mu (ensemble sorunu)? modelin GÖREBİLECEĞİ bir feature var mı, yoksa bilgi eksik mi?

_(doldurulmadı)_

## ARAŞTIRMA GEREKİR (sayısal kanıtsız açık sorular — ayrı bölüm, L16)

_(doldurulmadı)_


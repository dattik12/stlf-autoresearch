# -*- coding: utf-8 -*-
"""
campaign/ledger.py — STLF-LAB P5: kampanya belleği (DuckDB).
=============================================================
Bu dosya, LAB_PLAN.md §P5'in "Bellek" katmanıdır: her hipotez denemesinin kalıcı
kaydı + her round prompt'una giren `digest` özeti. Kampanya durumu DİSKTE yaşar
(L10) — bu ledger + DIAGNOSIS.md + registry + git geçmişi TAM durumdur, dolayısıyla
her round taze bir oturumla (hangi araç olursa olsun, L13) devralınabilir.

Tasarım kararları
-----------------
* **L4 — tek yazıcı**: her CLI çağrısı bağlantıyı açar, işini yapar, KAPATIR.
  Uzun yaşayan bağlantı yok; round-içi paralellik (L12) saf compute'ta kalır,
  ledger yazımı round sonunda tek-seferde yapılır.
* **L9 — dedup embedding'siz, API çağrısı YOK**: benzerlik iki katmanlı:
  (a) `canonical_signature` TAM eşleşmesi — kategori+hedef+dokunulan dosya/param
      imzasının sha1'i; aynı imza = mekanik olarak aynı müdahale.
  (b) metinsel benzerlik — içerik-kelimeleri üzerinden ÖRTÜŞME KATSAYISI (stdlib,
      bkz. `text_similarity`). Eşik `selftest` senaryolarıyla ampirik sabitlendi.
  (c) Üçüncü katman İNSAN/AGENT yükümlülüğüdür: digest'i okuyup tekrar önermemek.
      Skor bir UYARI'dır, otomatik red DEĞİL — `promote.py` (P6) istatistiksel
      kapıların hakemidir, dedup ise agent'ın körlüğüne karşı bir hatırlatmadır.

  **NOT (2026-07-16, rapidfuzz):** LAB_PLAN §P5 dedup'ı `rapidfuzz` ile tarif
  ediyor ve "(kurulu)" notunu düşüyordu — ortamda rapidfuzz KURULU DEĞİL
  (thefuzz/fuzzywuzzy/Levenshtein/jellyfish de yok) ve L14 yeni paket kurulumunu
  yasaklıyor. Kullanıcı onayıyla stdlib'e geçildi; ruhen rapidfuzz'un
  `token_set_ratio`'suna denk bir token-kümesi ölçütü kullanılıyor.

  **Bilinen sınırlama (dürüst not):** token tabanlı ölçüt yazım varyantlarını
  ("dew-point" vs "dewpoint") AYNI token saymaz — normalizasyon noktalamayı
  boşluğa çevirdiği için ilki {dew, point}, ikincisi {dewpoint} üretir. Bu tür
  kaçaklar (a) katmanına (imza) ve (c) katmanına (agent'ın digest'i okuması)
  kalır. Karakter-düzeyi bir taban eklemek DENENDİ ve GERİ ALINDI: ölçümde
  aynı fikri farklı kelimelerle yazan cümleleri 0.44, farklı feature'ı aynı
  kalıpla yazanları 0.65 puanlayıp sıralamayı TERSİNE çeviriyordu.
* **Metrik hesabı burada YAPILMAZ** (L9): ledger yalnızca `evaluate.py`/`promote.py`
  çıktısını SAKLAR. `decide` komutu bir karar VERMEZ, verilmiş kararı yazar.

Kullanım
--------
    python campaign/ledger.py init
    python campaign/ledger.py add --campaign gdz_xgboost --round 1 --id h3 \\
        --target GDZ XGB --category feature_pm --text "..." \\
        --touches "src/features.py:add_dewpoint" [--parent h1] [--diff-ref path]
    python campaign/ledger.py rung --campaign gdz_xgboost --id h3 --rung 0 \\
        --n-folds 9 --mape 4.12 --delta -0.08 --survived
    python campaign/ledger.py decide --campaign gdz_xgboost --id h3 \\
        --decision rejected --dm-p 0.31 --bh-verdict fail --reason "..."
    python campaign/ledger.py digest --target GDZ XGB [--n 20]
    python campaign/ledger.py dedup-check --target GDZ XGB \\
        --category feature_pm --text "..." --touches "src/features.py:add_dewpoint"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb

CAMPAIGN_DIR = Path(__file__).resolve().parent
DB_PATH = CAMPAIGN_DIR / "ledger.duckdb"

CATEGORIES = [
    "feature_pm", "meta_model", "loss_objective", "target_transform",
    "sample_weighting", "data_quality", "removal",
]
DECISIONS = ["accepted", "rejected", "failed_fastfail", "aborted"]

# ---------------------------------------------------------------------------
# RED TAKSONOMİSİ — "fikir öldü" ile "uygulama bozuktu"yu AYIRIR.
# ---------------------------------------------------------------------------
# Sorun (2026-07-16, kullanıcı tespiti): tek bir serbest-metin `reason` alanı iki
# TAMAMEN farklı durumu aynı kayda indiriyordu:
#   (a) feature doğru bağlandı, model kullandı, kazanç yok  -> fikir gerçekten öldü
#   (b) feature yanlış bağlandı/NaN döndü, model hiç görmedi -> fikir HİÇ test edilmedi
# İkisi de "gate'i geçemedi" sonucunu üretir; ayırt edilmezse agent (b)'yi "sinyal
# yok" diye yorumlayıp ledger'a kalıcı bir YANLIŞ ölüm-ilanı yazar. 10 round sonraki
# oturum bunu okuyup "zaten denenmiş" der ve İYİ bir fikir bir daha asla denenmez.
# Bu, ledger'ın kendi amacına (tekrar israfını önlemek) ters düşen bir körlük üretir.
#
# Çözüm: red kaydı ZORUNLU olarak bir tür taşır. Tasarım asimetriktir —
#   * Bir fikri ÖLDÜRMEK (REDRAFTABLE olmayan tür) KANIT ister.
#   * Bir fikri YAŞATMAK (yeniden denenebilir işaretlemek) bedavadır.
# Yani sistem şüphe halinde fikri YAŞATMA yönünde hata yapar: yanlışlıkla yaşatılan
# fikrin maliyeti bir round'luk compute, yanlışlıkla öldürülen fikrin maliyeti ise
# kalıcı ve GÖRÜNMEZ bir kayıptır (bir daha hiç bakılmaz).
REJECTION_TYPES = {
    # tür: (yeniden_denenebilir_mi, kanit_zorunlu_mu, aciklama)
    "implementation_issue": (True, False,
        "Feature/değişiklik modele ULAŞMADI (NaN, yanlış kolon, sessiz hata, "
        "model hiç kullanmadı). Fikir TEST EDİLMEDİ — re-draft ZORUNLU adayı."),
    "inconclusive": (True, False,
        "Neden kaybettiği ANLAŞILAMADI. GÜVENLİ VARSAYILAN: emin değilsen bunu seç. "
        "Fikir ölmedi, sadece bu deneme bilgi vermedi."),
    "below_threshold": (True, False,
        "Kazanç vardı ama τ eşiğini geçmedi. Fikir ölmedi — başka bir feature'la "
        "birleştirilerek veya farklı segmentte yeniden denenebilir."),
    "no_signal_verified": (False, True,
        "Değişiklik modele ULAŞTIĞI DOĞRULANDI (SHAP/importance kanıtı var) ama "
        "kazanç yok. Fikir GERÇEKTEN öldü. KANIT ZORUNLU."),
    "harmful": (False, True,
        "Değişiklik istatistiksel olarak ANLAMLI DERECEDE KÖTÜLEŞTİRDİ (DM testi). "
        "Fikir öldü. KANIT ZORUNLU."),
}
# Bir fikri öldüren türler — bunlar `--evidence` olmadan kaydedilemez.
KILL_TYPES = [t for t, (redraft, _, _) in REJECTION_TYPES.items() if not redraft]

# Benzerlik eşiği: bunun ÜSTÜ "muhtemelen aynı fikir" uyarısı üretir.
# Değer, aşağıdaki `_selftest_similarity()` senaryolarıyla AMPİRİK olarak seçildi —
# tahminle değil (bkz. o fonksiyondaki tablo, `python campaign/ledger.py selftest`).
SIMILARITY_WARN = 0.80

# İçerik-dışı kelimeler: kampanya dilinde HER hipotezde geçen, ayırt ediciliği
# olmayan terimler. Bunlar atılmazsa "GDZ XGB'ye X ekle" kalıbının kendisi iki
# hipotezi benzer gösterir (ölçüldü: farklı feature'lı iki cümle 0.65 puanlıyordu,
# yeniden ifade edilmiş AYNI fikir ise 0.44 — sıralama TERSTİ, hiçbir eşik ayıramazdı).
# Tenant/model adları da atılır: sorgu zaten hedefe göre filtrelenmiş durumda.
_STOPWORDS = {
    "adm", "gdz", "xgb", "xgboost", "lgbm", "lightgbm", "cat", "catboost", "chronos",
    "model", "modeline", "modelin", "modele", "feature", "featureini", "featureu",
    "featurei", "features", "degisken", "degiskeni", "degiskenini", "kolon", "kolonu",
    "ekle", "ekleyelim", "ekleme", "eklenmesi", "sil", "silelim", "cikar", "kaldir",
    "dene", "deneyelim", "denenmesi", "test", "et", "edelim", "yap", "yapalim",
    "kullan", "kullanalim", "ol", "olan", "olarak", "icin", "ile", "ve", "veya",
    "bir", "bu", "su", "da", "de", "den", "dan", "ki", "mi", "var", "yok", "mevcut",
    "gibi", "daha", "cok", "az", "uzerinde", "uzerine", "gore", "kadar", "ise",
}


def _content_tokens(s: str) -> set[str]:
    """Ayırt edici (içerik) kelimeler: normalize et, stopword'leri ve 2 harften
    kısa parçaları at. Kalanlar hipotezin GERÇEK konusudur (nem, dew, point, ghi,
    pazartesi, upweight ...) — benzerlik bunlar üzerinden ölçülür."""
    return {t for t in _normalize_text(s).split()
            if t not in _STOPWORDS and len(t) > 2}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH), read_only=read_only)


# ---------------------------------------------------------------------------
# şema
# ---------------------------------------------------------------------------
def init_db() -> None:
    con = connect()
    try:
        con.execute("CREATE SEQUENCE IF NOT EXISTS hyp_pk_seq START 1")
        con.execute("""
            CREATE TABLE IF NOT EXISTS hypotheses (
                pk                 BIGINT PRIMARY KEY DEFAULT nextval('hyp_pk_seq'),
                campaign_id        VARCHAR NOT NULL,
                round              INTEGER NOT NULL,
                hypothesis_id      VARCHAR NOT NULL,
                tenant             VARCHAR NOT NULL,
                model              VARCHAR NOT NULL,
                category           VARCHAR NOT NULL,
                hypothesis_text    VARCHAR NOT NULL,
                touches            VARCHAR,
                canonical_signature VARCHAR NOT NULL,
                parent_node_id     VARCHAR,
                diff_ref           VARCHAR,
                agent_reasoning    VARCHAR,
                ts                 VARCHAR NOT NULL,
                UNIQUE (campaign_id, hypothesis_id)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS rung_results (
                hyp_pk    BIGINT NOT NULL,
                rung      INTEGER NOT NULL,
                n_folds   INTEGER,
                mape_mean DOUBLE,
                mape_delta DOUBLE,
                survived  BOOLEAN,
                ts        VARCHAR NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS decisions (
                hyp_pk         BIGINT NOT NULL,
                decision       VARCHAR NOT NULL,
                rejection_type VARCHAR,   -- REJECTION_TYPES'tan biri (decision='rejected' ise ZORUNLU)
                evidence       VARCHAR,   -- KILL_TYPES için ZORUNLU: kanıtın geldiği script çıktısı
                dm_p           DOUBLE,
                bh_verdict     VARCHAR,
                gate_passed    BOOLEAN,
                reason         VARCHAR,
                ts             VARCHAR NOT NULL
            )
        """)
        _migrate(con)
        print(f"[ledger] Şema hazır: {DB_PATH}")
    finally:
        con.close()


def _migrate(con) -> None:
    """Eski şemadan gelen ledger'lara yeni kolonları ekler (P5 sonrası taksonomi).
    Ledger git'te olmadığı için (bkz. .gitignore) makinede duran eski bir DB
    şemasız kalabilir — sessizce bozulmasın diye açıkça göç ettirilir."""
    # PRAGMA table_info sütunları: (cid, name, type, notnull, dflt_value, pk)
    # → kolon ADI index 1'dedir; index 0 (cid) okumak "hiçbir kolon yok" sanıp
    #   ALTER TABLE'ı patlatıyordu (taze DB'de yakalandı, 2026-07-16).
    existing = {r[1] for r in con.execute("PRAGMA table_info('decisions')").fetchall()}
    for col, typ in (("rejection_type", "VARCHAR"), ("evidence", "VARCHAR")):
        if col not in existing:
            con.execute(f"ALTER TABLE decisions ADD COLUMN {col} {typ}")
            print(f"[ledger] Migrasyon: decisions.{col} eklendi.")


# ---------------------------------------------------------------------------
# imza + benzerlik (L9 — embedding yok)
# ---------------------------------------------------------------------------
def canonical_signature(category: str, tenant: str, model: str, touches: str) -> str:
    """Kategori + hedef + dokunulan dosya/param imzası → sha1.

    `touches` serbest metin değil, NORMALİZE edilmiş bir liste olarak ele alınır:
    virgülle ayrılır, boşluklar kırpılır, küçük harfe indirilir, SIRALANIR — böylece
    "a.py,b.py" ile "b.py, a.py" aynı imzayı üretir (sıralama bir fark değildir).
    """
    items = sorted(t.strip().lower() for t in touches.split(",") if t.strip())
    payload = "|".join([category.strip().lower(), tenant.strip().upper(),
                        model.strip().upper(), *items])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _normalize_text(s: str) -> str:
    """Benzerlik karşılaştırması için gürültüyü at: küçük harf, noktalama→boşluk,
    çoklu boşluk tekle. Amaç, aynı fikrin farklı yazımını aynı yere getirmek."""
    s = s.lower()
    s = re.sub(r"[^\w\sçğıöşü]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def text_similarity(a: str, b: str) -> float:
    """İki hipotez metninin "aynı fikir mi" skoru — 0..1.

    İçerik kelimeleri (stopword'süz) üzerinden ölçülür; cümle KALIBI değil, KONU
    karşılaştırılır. Karakter-düzeyi benzerlik kasıtlı olarak KULLANILMAZ (bkz.
    modül docstring'indeki ölçüm notu — sıralamayı tersine çeviriyordu).
    """
    ta, tb = _content_tokens(a), _content_tokens(b)
    if not ta or not tb:
        return 0.0
    # Örtüşme katsayısı (Szymkiewicz-Simpson): |A∩B| / min(|A|,|B|).
    # Jaccard DEĞİL: kısa/özet bir ifade ("GDZ XGB'ye nem ekle") aynı fikrin uzun
    # halinin ALT KÜMESİDİR — Jaccard bunu birleşim büyüdüğü için düşük puanlar
    # (ölçüldü: 0.25, eşiğin altında kalıp kaçırıyordu), örtüşme katsayısı 1.0 verir.
    return len(ta & tb) / min(len(ta), len(tb))


def dedup_check(tenant: str, model: str, category: str, text: str,
                touches: str) -> dict:
    """Bu hipotez daha önce (bu hedefte) denendi mi? İki katman: imza TAM eşleşmesi
    ve metin benzerliği. Karar VERMEZ — kanıt döndürür (L9)."""
    sig = canonical_signature(category, tenant, model, touches)
    con = connect(read_only=DB_PATH.exists())
    try:
        rows = con.execute("""
            SELECT h.hypothesis_id, h.campaign_id, h.round, h.category,
                   h.hypothesis_text, h.canonical_signature,
                   d.decision, d.reason
            FROM hypotheses h
            LEFT JOIN decisions d ON d.hyp_pk = h.pk
            WHERE h.tenant = ? AND h.model = ?
        """, [tenant.upper(), model.upper()]).fetchall()
    finally:
        con.close()

    sig_hits, text_hits = [], []
    for hid, camp, rnd, cat, htext, hsig, decision, reason in rows:
        if hsig == sig:
            sig_hits.append({"hypothesis_id": hid, "campaign_id": camp, "round": rnd,
                             "decision": decision, "reason": reason, "text": htext})
        score = text_similarity(text, htext)
        if score >= SIMILARITY_WARN:
            text_hits.append({"hypothesis_id": hid, "campaign_id": camp, "round": rnd,
                              "similarity": round(score, 3), "decision": decision,
                              "reason": reason, "text": htext})
    text_hits.sort(key=lambda r: -r["similarity"])
    return {"signature": sig, "signature_matches": sig_hits,
            "similar_texts": text_hits[:5],
            "verdict": "TEKRAR_SUPHESI" if (sig_hits or text_hits) else "YENI"}


# ---------------------------------------------------------------------------
# yazma
# ---------------------------------------------------------------------------
def add(campaign_id: str, round_no: int, hypothesis_id: str, tenant: str, model: str,
        category: str, text: str, touches: str, parent: str | None = None,
        diff_ref: str | None = None, reasoning: str | None = None) -> dict:
    if category not in CATEGORIES:
        print(f"[ledger] HATA — bilinmeyen kategori '{category}'. Geçerli: {CATEGORIES}")
        sys.exit(1)
    dup = dedup_check(tenant, model, category, text, touches)
    sig = dup["signature"]
    con = connect()
    try:
        con.execute("""
            INSERT INTO hypotheses (campaign_id, round, hypothesis_id, tenant, model,
                                    category, hypothesis_text, touches,
                                    canonical_signature, parent_node_id, diff_ref,
                                    agent_reasoning, ts)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, [campaign_id, round_no, hypothesis_id, tenant.upper(), model.upper(),
              category, text, touches, sig, parent, diff_ref, reasoning, _now()])
    finally:
        con.close()
    if dup["verdict"] == "TEKRAR_SUPHESI":
        print(f"[ledger] UYARI — TEKRAR ŞÜPHESİ ({hypothesis_id}): bu hedefte benzer "
              f"bir deneme zaten var. Kayıt YİNE DE alındı (karar agent'ın), ama "
              f"gerekçeni digest'e karşı kontrol et:")
        print(json.dumps({k: dup[k] for k in ("signature_matches", "similar_texts")},
                         indent=2, ensure_ascii=False)[:1500])
    print(f"[ledger] Eklendi: {campaign_id}/{hypothesis_id} [{category}] sig={sig}")
    return dup


def record_rung(campaign_id: str, hypothesis_id: str, rung: int, n_folds: int | None,
                mape: float | None, delta: float | None, survived: bool) -> None:
    con = connect()
    try:
        pk = _lookup_pk(con, campaign_id, hypothesis_id)
        con.execute("""
            INSERT INTO rung_results (hyp_pk, rung, n_folds, mape_mean, mape_delta,
                                      survived, ts)
            VALUES (?,?,?,?,?,?,?)
        """, [pk, rung, n_folds, mape, delta, survived, _now()])
    finally:
        con.close()
    print(f"[ledger] Rung kaydı: {hypothesis_id} rung={rung} "
          f"mape={mape} delta={delta} survived={survived}")


def decide(campaign_id: str, hypothesis_id: str, decision: str, dm_p: float | None,
           bh_verdict: str | None, gate_passed: bool | None, reason: str,
           rejection_type: str | None = None, evidence: str | None = None) -> None:
    if decision not in DECISIONS:
        print(f"[ledger] HATA — bilinmeyen karar '{decision}'. Geçerli: {DECISIONS}")
        sys.exit(1)

    # --- red taksonomisi kapısı ------------------------------------------------
    if decision == "rejected":
        if rejection_type not in REJECTION_TYPES:
            print("[ledger] HATA — red kaydı için --rejection-type ZORUNLU.")
            print("         Bir fikri 'denendi, olmadı' diye gömmek, onu bir daha hiç")
            print("         denenmez yapar; hangi ANLAMDA olmadığını belirtmek şart.\n")
            for t, (redraft, ev, desc) in REJECTION_TYPES.items():
                tag = "yeniden denenebilir" if redraft else "ÖLDÜRÜR — kanıt zorunlu"
                print(f"  {t:22} [{tag}]\n      {desc}")
            print("\n         Emin değilsen: 'inconclusive' (güvenli varsayılan).")
            sys.exit(1)

        redraftable, needs_evidence, _ = REJECTION_TYPES[rejection_type]
        if needs_evidence and not (evidence and evidence.strip()):
            print(f"[ledger] HATA — '{rejection_type}' bu fikri ÖLDÜRÜR, bu yüzden "
                  f"--evidence ZORUNLU.")
            print("         Kanıt bir SCRIPT ÇIKTISINA dayanmalı (L9) — kendi kanaatin")
            print("         kanıt değildir. Örnekler:")
            print("           no_signal_verified -> SHAP/importance çıktısı: feature")
            print("             modele ULAŞTI ama katkısı ~0 (sayıyı çıktıdan yapıştır).")
            print("           harmful -> DM testi çıktısı: anlamlı kötüleşme (p, yön).")
            print("         Kanıtın yoksa DOĞRU tür 'inconclusive' ya da")
            print("         'implementation_issue'dır — fikri kanıtsız gömme.")
            sys.exit(1)

    con = connect()
    try:
        pk = _lookup_pk(con, campaign_id, hypothesis_id)
        con.execute("""
            INSERT INTO decisions (hyp_pk, decision, rejection_type, evidence, dm_p,
                                   bh_verdict, gate_passed, reason, ts)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, [pk, decision, rejection_type, evidence, dm_p, bh_verdict, gate_passed,
              reason, _now()])
    finally:
        con.close()

    suffix = ""
    if decision == "rejected":
        redraftable = REJECTION_TYPES[rejection_type][0]
        suffix = (f" [{rejection_type}] -> "
                  + ("YENİDEN DENENEBİLİR" if redraftable else "ÖLÜ (kanıtlı)"))
    print(f"[ledger] Karar: {hypothesis_id} -> {decision}{suffix} "
          f"(dm_p={dm_p}, bh={bh_verdict})")


def _lookup_pk(con, campaign_id: str, hypothesis_id: str) -> int:
    row = con.execute(
        "SELECT pk FROM hypotheses WHERE campaign_id = ? AND hypothesis_id = ?",
        [campaign_id, hypothesis_id]).fetchone()
    if row is None:
        print(f"[ledger] HATA — kayıt yok: {campaign_id}/{hypothesis_id}. Önce 'add'.")
        sys.exit(1)
    return row[0]


# ---------------------------------------------------------------------------
# digest — her round prompt'una giren bellek özeti (§P5)
# ---------------------------------------------------------------------------
def digest(tenant: str, model: str, n: int = 20) -> str:
    if not DB_PATH.exists():
        return (f"# LEDGER DIGEST — {tenant}/{model}\n\n"
                "Ledger henüz yok (ilk round). Geçmiş deneme kaydı bulunmuyor.\n")
    con = connect(read_only=True)
    try:
        rows = con.execute("""
            SELECT h.round, h.hypothesis_id, h.category, h.hypothesis_text,
                   h.canonical_signature, h.parent_node_id, h.campaign_id,
                   d.decision, d.dm_p, d.bh_verdict, d.reason,
                   d.rejection_type, d.evidence
            FROM hypotheses h
            LEFT JOIN decisions d ON d.hyp_pk = h.pk
            WHERE h.tenant = ? AND h.model = ?
            ORDER BY h.round DESC, h.hypothesis_id
            LIMIT ?
        """, [tenant.upper(), model.upper(), n]).fetchall()
        cat_stats = con.execute("""
            SELECT h.category,
                   COUNT(*) AS denendi,
                   SUM(CASE WHEN d.decision = 'accepted' THEN 1 ELSE 0 END) AS kabul
            FROM hypotheses h
            LEFT JOIN decisions d ON d.hyp_pk = h.pk
            WHERE h.tenant = ? AND h.model = ?
            GROUP BY h.category ORDER BY denendi DESC
        """, [tenant.upper(), model.upper()]).fetchall()
    finally:
        con.close()

    if not rows:
        return (f"# LEDGER DIGEST — {tenant}/{model}\n\n"
                "Bu hedefte hiç deneme yok (ilk round).\n")

    out = [f"# LEDGER DIGEST — {tenant}/{model}",
           f"(son {len(rows)} deneme; üretim: ledger.py digest)", ""]

    accepted = [r for r in rows if r[7] == "accepted"]
    rejected = [r for r in rows if r[7] and r[7] != "accepted"]
    pending = [r for r in rows if not r[7]]

    def _is_dead(r) -> bool:
        """Yalnızca KANITLI red türleri bir dalı ölü sayar. Tür yoksa (eski kayıt)
        ya da yeniden-denenebilir türse dal YAŞIYOR kabul edilir — şüphe halinde
        fikri yaşatma yönünde hata yap (bkz. REJECTION_TYPES tasarım notu)."""
        rt = r[11]
        return bool(rt) and rt in REJECTION_TYPES and not REJECTION_TYPES[rt][0]

    dead = [r for r in rejected if _is_dead(r)]
    revivable = [r for r in rejected if not _is_dead(r)]

    out.append("## Kabul edilenler (mevcut en-iyi zincir)")
    if accepted:
        for r in accepted:
            out.append(f"- r{r[0]} `{r[1]}` [{r[2]}] — {r[3]}")
            out.append(f"    dm_p={r[8]} bh={r[9]} · {r[10] or ''}")
    else:
        out.append("- (yok)")

    out.append("")
    out.append("## ÖLÜ dallar — KANITLA reddedildi, TEKRAR ÖNERME")
    if dead:
        for r in dead:
            out.append(f"- r{r[0]} `{r[1]}` [{r[2]}] **{r[11]}** — {r[3]}")
            out.append(f"    kanıt: {r[12] or '(!)'}")
            out.append(f"    gerekçe: {r[10] or '(gerekçe yok)'} · dm_p={r[8]} bh={r[9]}")
    else:
        out.append("- (yok)")

    out.append("")
    out.append("## YENİDEN DENENEBİLİR dallar — fikir ÖLMEDİ, deneme bilgi vermedi")
    out.append("Bunlar 'bu fikir işe yaramaz' DEĞİLDİR: uygulama modele ulaşmadı, "
               "sonuç anlaşılamadı ya da kazanç eşiğin altında kaldı. Kör nokta "
               "burada olabilir — re-draft (%10 kotası) için ÖNCE buraya bak.")
    if revivable:
        for r in revivable:
            rt = r[11] or "(tür yok — eski kayıt)"
            out.append(f"- r{r[0]} `{r[1]}` [{r[2]}] **{rt}** — {r[3]}")
            out.append(f"    gerekçe: {r[10] or '(gerekçe yok)'} · dm_p={r[8]} bh={r[9]}")
    else:
        out.append("- (yok)")

    if pending:
        out.append("")
        out.append("## Kararı bekleyenler")
        for r in pending:
            out.append(f"- r{r[0]} `{r[1]}` [{r[2]}] — {r[3]}")

    out.append("")
    out.append("## Kategori dağılımı (search policy'yi buna göre dengele)")
    for cat, denendi, kabul in cat_stats:
        out.append(f"- {cat}: {denendi} denendi, {kabul or 0} kabul")

    out.append("")
    out.append("## İmza listesi (canonical_signature) — bu hedefte ZATEN denendi")
    out.append("`ÖLÜ` imzalar: tekrar önerme. `denendi` imzalar: ölü DEĞİL — yeniden "
               "denenebilir, ama neden bu kez farklı olacağını açıkça yaz (ör. üst "
               "düğüm değişti, önceki uygulama hatası giderildi).")
    # Bir imza birden çok kez denenmiş olabilir; HEPSİ listelenir. Yalnızca ilk
    # kaydı göstermek (setdefault) YANILTICIYDI: aynı imzanın reddedilmiş bir
    # denemesi, daha yeni "pending" bir denemenin arkasında gizleniyordu — yani
    # agent'ın görmesi EN kritik olan bilgi ("bu zaten denendi ve REDDEDİLDİ")
    # tam da kaybolan bilgiydi (2026-07-16 smoke çıktısında görüldü).
    seen: dict[str, list[str]] = {}
    dead_sigs = {r[4] for r in dead}
    for r in rows:
        label = r[7] or "pending"
        if r[7] == "rejected":
            # Ham 'rejected' etiketi YETERSİZ: agent'ı "bu denenmiş, geç" körlüğüne
            # sokan tam da buydu. Ölü mü yoksa yeniden denenebilir mi, imza
            # satırında da görünmeli.
            label = f"ÖLÜ/{r[11]}" if _is_dead(r) else f"denendi/{r[11] or 'tür-yok'}"
        seen.setdefault(r[4], []).append(f"{r[1]}:{label}")
    for sig, entries in seen.items():
        flag = " <-- ÖLÜ (kanıtlı)" if sig in dead_sigs else ""
        out.append(f"- `{sig}` ({', '.join(entries)}){flag}")
    out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# self-test — dedup katmanının KENDİ kalibrasyonu (P4'ün --calibration-test'iyle
# aynı felsefe: eşik tahminle değil, bilinen senaryolarla sabitlenir)
# ---------------------------------------------------------------------------
_SIM_CASES = [
    # (senaryo, metin A, metin B, beklenen)
    ("aynı fikir, yeniden ifade",
     "ADM'de olan nem/dew-point feature'ini GDZ XGB'ye ekle (B8 feature asimetrisi)",
     "GDZ XGB modeline dew-point/nem degiskeni ekleyelim, ADM'de mevcut (B8)", "YAKALA"),
    ("aynı fikir, kısa hali",
     "ADM'de olan nem/dew-point feature'ini GDZ XGB'ye ekle (B8 feature asimetrisi)",
     "GDZ XGB'ye nem feature'i ekle", "YAKALA"),
    ("aynı cümle, ufak düzenleme",
     "ADM'de olan nem/dew-point feature'ini GDZ XGB'ye ekle (B8 feature asimetrisi)",
     "ADM'de olan nem/dew-point feature'ini GDZ XGB'ye ekleyelim (B8)", "YAKALA"),
    ("farklı feature, aynı kalıp",
     "ADM'de olan nem/dew-point feature'ini GDZ XGB'ye ekle (B8 feature asimetrisi)",
     "ADM'de olan GHI/radyasyon feature'ini GDZ XGB'ye ekle (PV blogu icin)", "AYIR"),
    ("tamamen farklı fikir",
     "ADM'de olan nem/dew-point feature'ini GDZ XGB'ye ekle (B8 feature asimetrisi)",
     "Pazartesi sabahi segmentini sample-weight ile upweight et", "AYIR"),
    ("aynı kategori, farklı segment",
     "Pazartesi sabahi segmentini sample-weight ile upweight et",
     "Pazar gecesi segmentini sample-weight ile upweight et", "AYIR"),
]


def selftest_similarity() -> bool:
    print("=" * 64)
    print("LEDGER DEDUP SELF-TEST (eşik kalibrasyonu)")
    print("=" * 64)
    print(f"SIMILARITY_WARN = {SIMILARITY_WARN}\n")
    print(f"{'senaryo':30} {'skor':>6}  {'beklenen':9} sonuç")
    all_ok = True
    for name, a, b, want in _SIM_CASES:
        s = text_similarity(a, b)
        fired = s >= SIMILARITY_WARN
        ok = fired if want == "YAKALA" else not fired
        all_ok &= ok
        print(f"{name:30} {s:6.3f}  {want:9} {'OK' if ok else '<<< FAIL'}")
    print()
    print("NOT: dedup İKİ katmanlıdır — metin skoru tek savunma değildir; "
          "canonical_signature TAM eşleşmesi bağımsız olarak yakalar (L9).")
    print(f"SONUÇ: {'GEÇTİ' if all_ok else 'KALDI'}")
    return all_ok


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="STLF-LAB kampanya ledger'ı (P5)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init")
    sub.add_parser("selftest")

    p_add = sub.add_parser("add")
    p_add.add_argument("--campaign", required=True)
    p_add.add_argument("--round", type=int, required=True)
    p_add.add_argument("--id", required=True)
    p_add.add_argument("--target", nargs=2, metavar=("TENANT", "MODEL"), required=True)
    p_add.add_argument("--category", required=True, choices=CATEGORIES)
    p_add.add_argument("--text", required=True)
    p_add.add_argument("--touches", required=True,
                       help="virgulle ayrilmis dosya/param imzasi, or. 'src/features.py:dewpoint'")
    p_add.add_argument("--parent", default=None)
    p_add.add_argument("--diff-ref", default=None)
    p_add.add_argument("--reasoning", default=None)

    p_r = sub.add_parser("rung")
    p_r.add_argument("--campaign", required=True)
    p_r.add_argument("--id", required=True)
    p_r.add_argument("--rung", type=int, required=True)
    p_r.add_argument("--n-folds", type=int, default=None)
    p_r.add_argument("--mape", type=float, default=None)
    p_r.add_argument("--delta", type=float, default=None)
    p_r.add_argument("--survived", action="store_true")

    p_d = sub.add_parser("decide")
    p_d.add_argument("--campaign", required=True)
    p_d.add_argument("--id", required=True)
    p_d.add_argument("--decision", required=True, choices=DECISIONS)
    p_d.add_argument("--rejection-type", default=None, choices=list(REJECTION_TYPES),
                     help="decision=rejected ise ZORUNLU. Emin degilsen: inconclusive")
    p_d.add_argument("--evidence", default=None,
                     help=f"{KILL_TYPES} icin ZORUNLU: fikri olduren kanitin script ciktisi")
    p_d.add_argument("--dm-p", type=float, default=None)
    p_d.add_argument("--bh-verdict", default=None)
    p_d.add_argument("--gate-passed", action="store_true")
    p_d.add_argument("--reason", required=True)

    p_dg = sub.add_parser("digest")
    p_dg.add_argument("--target", nargs=2, metavar=("TENANT", "MODEL"), required=True)
    p_dg.add_argument("--n", type=int, default=20)

    p_dc = sub.add_parser("dedup-check")
    p_dc.add_argument("--target", nargs=2, metavar=("TENANT", "MODEL"), required=True)
    p_dc.add_argument("--category", required=True, choices=CATEGORIES)
    p_dc.add_argument("--text", required=True)
    p_dc.add_argument("--touches", required=True)

    args = ap.parse_args()

    if args.cmd == "init":
        init_db()
    elif args.cmd == "selftest":
        sys.exit(0 if selftest_similarity() else 1)
    elif args.cmd == "add":
        add(args.campaign, args.round, args.id, args.target[0], args.target[1],
            args.category, args.text, args.touches, args.parent, args.diff_ref,
            args.reasoning)
    elif args.cmd == "rung":
        record_rung(args.campaign, args.id, args.rung, args.n_folds, args.mape,
                    args.delta, args.survived)
    elif args.cmd == "decide":
        decide(args.campaign, args.id, args.decision, args.dm_p, args.bh_verdict,
               args.gate_passed, args.reason, args.rejection_type, args.evidence)
    elif args.cmd == "digest":
        print(digest(args.target[0], args.target[1], args.n))
    elif args.cmd == "dedup-check":
        res = dedup_check(args.target[0], args.target[1], args.category, args.text,
                          args.touches)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

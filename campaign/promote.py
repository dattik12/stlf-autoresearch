# -*- coding: utf-8 -*-
"""
campaign/promote.py — STLF-LAB P6 round adım 6: HAKEM.
=========================================================
Rung'lardan sağ çıkan bir adayı GATE dilimi üzerinde son kez sınar ve kabul/red
kararını VERİR (L9 — bu karar agent'ın kanaati değil, bu script'in deterministik
kapı zinciridir): Ladder-gate → BH-FDR → L7 basitlik bütçesi. Üçü de geçerse
KABUL (merge + registry vX+1 + ledger kaydı + git commit); herhangi biri
düşerse RED (ledger'a rejection_type ile, L1/L9 uyumlu).

L1 — GATE numaraları SIZDIRILMAZ: `ep.ladder_gate()` kazanmadıkça sessiz kalır
(`{"passed": False}`, ham MAPE/DM YOK); bu script de kendi konsol çıktısında
GATE'in ham sayılarını ASLA basmaz — yalnızca geçti/geçmedi + (geçtiyse) hangi
kapıda kaldığını basar. Locked'a bu script HİÇ DOKUNMAZ; o `judge.py`'nindir.

BH-FDR KAPSAMI (tasarım kararı, LAB_PLAN §B-L9'un "DM+BH-FDR+gate" ifadesi tam
matematiksel kapsamı belirtmiyor): Ladder-gate kasıtlı olarak GEÇMEYEN
adayların p-değerini hiç açıklamıyor (adaptive-analysis koruması) — yani
klasik "tüm m testin p-değeri" BH-FDR'si burada uygulanamaz (çoğu testin
p'si yok). Bunun yerine BH-FDR, bu round'da Ladder-gate'i AŞMIŞ adaylar
kümesi üzerinde uygulanır (`campaign/_round_gate_pvalues.json`, round-scoped,
gitignored) — Ladder ilk filtre (etki büyüklüğü + adaptive-koruma), BH-FDR
Ladder'ı geçenler arasında ikinci bir çoklu-karşılaştırma katmanıdır.

Kullanım:
    python campaign/promote.py <id> [--round N] [--alpha 0.05]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CAMPAIGN_DIR = Path(__file__).resolve().parent
LAB_ROOT = CAMPAIGN_DIR.parent

sys.path.insert(0, str(CAMPAIGN_DIR))
import eval_protocol as ep  # noqa: E402
import ledger  # noqa: E402
from apply_and_check import _run, _find_hypothesis_dir, _numstat_files  # noqa: E402
from evaluate import (  # noqa: E402
    evaluate_origins, _get_active_campaign_id, _lookup_target, _patch_is_applied,
)

GATE_PVALUES_PATH = CAMPAIGN_DIR / "_round_gate_pvalues.json"
CROSS_TENANT_NOTES = CAMPAIGN_DIR / "cross_tenant_notes.md"
REGISTRY_ROOT = LAB_ROOT / "models_registry"

# Ledger'ın (ADM/GDZ, XGB/LGBM/CAT/CHRONOS) adlarından registry dizin adlarına
# (adm/gdz, xgboost/lgbm/cat/chronos — P1'de böyle üretildi, bkz. build_registry.py)
_REGISTRY_TENANT = {"ADM": "adm", "GDZ": "gdz"}
_REGISTRY_MODEL = {"XGB": "xgboost", "LGBM": "lgbm", "CAT": "cat", "CHRONOS": "chronos"}

# L7 (LAB_PLAN §B): diff <= ~50 satır VE feature sayısı net artışı <= +3.
L7_MAX_DIFF_LINES = 50
L7_MAX_FEATURE_DELTA = 3
# Feature-üretimi kalıpları (ham heuristik — bkz. check_l7_budget docstring'i).
_FEATURE_LINE_MARKERS = ("df[", ".loc[:, ", "feature_df[", "out[", "gbdt_preds[")


# ---------------------------------------------------------------------------
# BH-FDR (Benjamini-Hochberg) — LAB_PLAN'da adı geçiyor ama hiçbir yerde
# uygulanmamıştı; standart prosedür.
# ---------------------------------------------------------------------------
def benjamini_hochberg(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Sıralı p-değerleri için p(i) <= (i/m)*alpha koşulunu sağlayan en büyük
    i'ye kadar HEPSİ anlamlı kabul edilir (standart BH prosedürü, tekli-adım
    değil basamaklı). Döner: {id: anlamlı_mı (bool)}."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    if m == 0:
        return {}
    threshold_rank = 0
    for i, (_id, p) in enumerate(items, start=1):
        if p <= (i / m) * alpha:
            threshold_rank = i
    significant_ids = {items[i][0] for i in range(threshold_rank)}
    return {_id: (_id in significant_ids) for _id, _ in items}


def _round_key(campaign_id: str, round_no: int) -> str:
    return f"{campaign_id}:{round_no}"


def _load_gate_pvalues() -> dict:
    if GATE_PVALUES_PATH.exists():
        return json.loads(GATE_PVALUES_PATH.read_text(encoding="utf-8"))
    return {}


def _record_gate_pvalue(campaign_id: str, round_no: int, hyp_id: str, p: float) -> dict:
    store = _load_gate_pvalues()
    key = _round_key(campaign_id, round_no)
    store.setdefault(key, {})[hyp_id] = p
    GATE_PVALUES_PATH.write_text(json.dumps(store, indent=2), encoding="utf-8")
    return store[key]


# ---------------------------------------------------------------------------
# L7 — basitlik bütçesi
# ---------------------------------------------------------------------------
def check_l7_budget(patch_path: Path) -> dict:
    """diff satır sayısı KESİN sayılır (git diff'ten). Feature-sayısı deltası
    YAKLAŞIKTIR — patch metnindeki eklenen/çıkarılan satırlarda yaygın
    feature-atama kalıplarını (`df[...] =`, `.loc[:, "X"] =` vb.) sayar,
    gerçek feature matrisini yeniden üretmez (bunun için pipeline'ı yeniden
    koşturmak gerekirdi — evaluate.py'nin sandbox'ı her regen_one() çağrısında
    silindiği için stale bir feature_matrix.parquet'e güvenilemez). Sınırda
    çıkan sonuçlar için bir insanın `--groupby`/registry feature_list.txt
    diff'iyle DOĞRULAMASI önerilir — bu sayı kesin değil, ELEME içindir."""
    text = patch_path.read_text(encoding="utf-8")
    added = [l[1:] for l in text.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:] for l in text.splitlines() if l.startswith("-") and not l.startswith("---")]
    diff_lines = len(added) + len(removed)

    def _count_feature_lines(lines: list[str]) -> int:
        return sum(1 for l in lines if any(m in l for m in _FEATURE_LINE_MARKERS))

    feature_delta_approx = _count_feature_lines(added) - _count_feature_lines(removed)

    return {
        "diff_lines": diff_lines,
        "diff_lines_ok": diff_lines <= L7_MAX_DIFF_LINES,
        "feature_delta_approx": feature_delta_approx,
        "feature_delta_ok": feature_delta_approx <= L7_MAX_FEATURE_DELTA,
        "passed": diff_lines <= L7_MAX_DIFF_LINES and feature_delta_approx <= L7_MAX_FEATURE_DELTA,
    }


# ---------------------------------------------------------------------------
# registry vX+1 — BASİTLEŞTİRİLMİŞ sürüm (dürüst sınır, bkz. docstring)
# ---------------------------------------------------------------------------
def bump_registry(tenant: str, model: str, hyp_id: str, category: str,
                  hypothesis_text: str, evidence: str) -> Path | None:
    """v0.1'in TAM regenerasyonu (build_registry.py'nin dinamik config-okuma
    mantığı) DEĞİL — bu, bir sonraki iyileştirme adayı (P6.1). v1: mevcut EN
    YÜKSEK vN'yi bulur, içeriğini vN+1'e KOPYALAR, MODEL_CARD.md'ye bir
    "Kampanya Geçmişi" satırı ekler (hipotez/kategori/kanıt). feature_list.txt/
    params.json bu sürümde OTOMATİK güncellenmez — registry'nin ana amacı
    (P1: "kimlik + bilinen zayıflıklar" audit izi) korunur, ama tam senkron
    için insan `build_registry.py`'yi elle yeniden koşturup gözden geçirmeli."""
    reg_tenant = _REGISTRY_TENANT.get(tenant)
    reg_model = _REGISTRY_MODEL.get(model)
    if not reg_tenant or not reg_model:
        print(f"[promote] UYARI — registry dizin eşlemesi yok ({tenant}/{model}), "
              f"vX+1 ATLANDI.")
        return None
    model_dir = REGISTRY_ROOT / reg_tenant / reg_model
    versions = sorted(
        (d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith("v")),
        key=lambda d: [int(x) if x.isdigit() else x for x in d.name[1:].split(".")],
    )
    if not versions:
        print(f"[promote] UYARI — {model_dir} altında hiç sürüm yok, vX+1 ATLANDI.")
        return None
    latest = versions[-1]
    major, minor = latest.name[1:].split(".")
    new_version = f"v{major}.{int(minor) + 1}"
    new_dir = model_dir / new_version
    if new_dir.exists():
        print(f"[promote] UYARI — {new_dir} zaten var, üzerine YAZILMIYOR.")
        return new_dir

    import shutil
    shutil.copytree(latest, new_dir)
    card_path = new_dir / "MODEL_CARD.md"
    if card_path.exists():
        evidence_txt = evidence or "(GATE Ladder-gate geçti, promote.py kaydı)"
        note = (f"\n\n## Kampanya Geçmişi\n\n- **{new_version}** ← `{hyp_id}` "
               f"[{category}] kabul edildi: {hypothesis_text}\n"
               f"  kanıt: {evidence_txt}\n"
               f"  (Not: params.json/feature_list.txt bu sürümde OTOMATİK "
               f"güncellenmedi — v1 basitleştirmesi, bkz. promote.py "
               f"bump_registry docstring'i. `build_registry.py`'yi elle "
               f"yeniden koşturup gözden geçirin.)\n")
        with card_path.open("a", encoding="utf-8") as f:
            f.write(note)
    print(f"[promote] Registry {new_version} oluşturuldu: {new_dir}")
    return new_dir


def _append_cross_tenant_note(tenant: str, model: str, hyp_id: str, category: str,
                              hypothesis_text: str) -> None:
    other_tenant = "GDZ" if tenant == "ADM" else "ADM"
    line = (f"- [{tenant}-{model} r?/{hyp_id}] [{category}] kabul edildi: "
           f"{hypothesis_text} — {other_tenant}-{model} kampanyası açılırsa "
           f"bunu kontrol et (bağımsız doğrulama gerekir, kör kopyalama değil).\n")
    with CROSS_TENANT_NOTES.open("a", encoding="utf-8") as f:
        f.write(line)


# ---------------------------------------------------------------------------
def _reject(campaign_id: str, hyp_id: str, rejection_type: str, reason: str,
           dm_p: float | None = None, bh_verdict: str | None = None) -> None:
    ledger.decide(campaign_id, hyp_id, "rejected", dm_p, bh_verdict, False, reason,
                  rejection_type=rejection_type, evidence=None)
    print(f"[promote] RED — {hyp_id}: {reason}")


def promote(hyp_id: str, round_no: int | None, alpha: float) -> bool:
    hyp_dir = _find_hypothesis_dir(hyp_id, round_no)
    round_actual = int(hyp_dir.parent.name)
    patch_path = hyp_dir / "patch.diff"
    campaign_id = _get_active_campaign_id()
    tenant, model = _lookup_target(hyp_id, campaign_id)

    if not _patch_is_applied(patch_path):
        print(f"[promote] HATA — '{hyp_id}' patch'i uygulanmamış. Önce apply_and_check.py.")
        return False

    # --- ledger'dan kategori/metin oku (registry notu + cross-tenant için) ---
    import duckdb
    con = duckdb.connect(str(CAMPAIGN_DIR / "ledger.duckdb"), read_only=True)
    row = con.execute(
        "SELECT category, hypothesis_text FROM hypotheses "
        "WHERE campaign_id=? AND hypothesis_id=?", [campaign_id, hyp_id]).fetchone()
    con.close()
    category, hypothesis_text = row if row else ("bilinmiyor", "")

    # --- 1) GATE değerlendirmesi (SESSİZ — ham sayı asla basılmaz, L1) -------
    gate_origins = ep.load_split(tenant)["gate"]
    print(f"[promote] {hyp_id}: GATE değerlendirmesi koşuluyor "
          f"({len(gate_origins)} origin, ~{len(gate_origins) * 280 / 60:.0f} dk sürebilir)...")
    gate_result = evaluate_origins(tenant, model, gate_origins, hyp_id, patch_path)
    if gate_result["status"] != "OK":
        _reject(campaign_id, hyp_id, "inconclusive",
               f"GATE değerlendirmesi yetersiz veri döndü ({gate_result.get('n_common', 0)} "
               f"ortak origin) — teknik sorun, fikir hakkında hüküm değil.")
        return False

    tau = ep.load_tau(tenant)
    gate = ep.ladder_gate(gate_result["candidate_mape_array"],
                          gate_result["baseline_mape_array"], tau)

    if not gate["passed"]:
        # Ladder GEÇMEDİ — `ep.ladder_gate()` KASITLI OLARAK sadece
        # {"passed": False} döndürür, delta/DM'i içeride SAKLAR (L1: adaptive-
        # analysis koruması, "kazanmadıkça sessiz"). BU YÜZDEN promote.py da
        # kendi ham `gate_result` verisine (candidate_worse_significant vb.)
        # bakıp "harmful mi below_threshold mi" diye bir ayrım YAPAMAZ — o veri
        # ladder_gate()'in BİLEREK gizlediği veridir, promote.py'nin onu
        # ARKA KAPIDAN kullanması L1'i delik deşik eder. Tek geçerli sınıflama:
        # `below_threshold`, kanıtsız, sayısız — fikir ölmedi, redraft edilebilir.
        _reject(campaign_id, hyp_id, "below_threshold",
               "GATE'te Ladder-gate geçilemedi (τ eşiği aşılmadı) — ham sayılar "
               "L1 gereği ifşa edilmez, fikir ölmedi, redraft edilebilir.")
        print("[promote] SONUÇ: RED (Ladder-gate) — ham GATE sayıları L1 gereği gösterilmez.")
        return False

    # Ladder-gate GEÇTİ — `ladder_gate()`'in KENDİ tasarımı gereği bu noktadan
    # sonra delta/dm_p AÇIKLANIR ("gectiyse DM testiyle dogrulanir ve
    # iyilesme miktari da rapor edilir", eval_protocol.ladder_gate docstring).
    # Yani BH-FDR/L7/kabul adımlarında dm_p'yi ledger'a yazmak L1 ihlali
    # DEĞİLDİR — o an zaten "kazandı" ve açıklama anı gerçekleşti.
    dm_p = gate["dm_p_value"]
    print(f"[promote] GATE: Ladder-gate GEÇTİ (delta > τ={tau:.4f}).")

    # --- 2) BH-FDR (bu round'da Ladder'ı geçmiş adaylar arasında) ------------
    round_pvalues = _record_gate_pvalue(campaign_id, round_actual, hyp_id, dm_p)
    bh_verdicts = benjamini_hochberg(round_pvalues, alpha=alpha)
    if not bh_verdicts.get(hyp_id, False):
        _reject(campaign_id, hyp_id, "below_threshold",
               f"Ladder-gate geçti ama BH-FDR düzeltmesi sonrası (round içi "
               f"{len(round_pvalues)} Ladder-geçen aday arasında) anlamsızlaştı.",
               dm_p=dm_p, bh_verdict="fail")
        print("[promote] SONUÇ: RED (BH-FDR).")
        return False
    print(f"[promote] BH-FDR: GEÇTİ (round içi {len(round_pvalues)} aday arasında).")

    # --- 3) L7 basitlik bütçesi ----------------------------------------------
    l7 = check_l7_budget(patch_path)
    if not l7["passed"]:
        _reject(campaign_id, hyp_id, "below_threshold",
               f"İstatistiksel olarak geçti ama L7 bütçesi aşıldı: "
               f"diff={l7['diff_lines']} satır (limit {L7_MAX_DIFF_LINES}), "
               f"feature_delta≈{l7['feature_delta_approx']} (limit "
               f"{L7_MAX_FEATURE_DELTA}) — fikir çalışıyor, küçültülüp "
               f"redraft edilmeli.",
               dm_p=dm_p, bh_verdict="pass")
        print(f"[promote] SONUÇ: RED (L7) — diff={l7['diff_lines']} satır, "
              f"feature_delta≈{l7['feature_delta_approx']}.")
        return False
    print(f"[promote] L7: GEÇTİ (diff={l7['diff_lines']} satır, "
         f"feature_delta≈{l7['feature_delta_approx']}).")

    # --- 4) KABUL: merge + registry + ledger + cross-tenant not -------------
    commit_msg = (f"campaign: {campaign_id} r{round_actual} {hyp_id} kabul edildi "
                 f"[{category}]\n\n{hypothesis_text}\n\nGATE Ladder-gate+BH-FDR+L7 "
                 f"geçti (dm_p={dm_p:.4f}).\n\nCo-Authored-By: STLF-LAB campaign "
                 f"<noreply@local>")
    # SADECE bu adayın patch.diff'inin dokunduğu dosyalar stage edilir —
    # "adm live"/"gdz talep" dizinlerinin TAMAMINI `git add` etmek, o dizinde
    # duran İLGİSİZ bir değişikliği (ör. bir sonraki round'un henüz temizlenmemiş
    # kalıntısı) bu candidate'ın commit'ine sessizce karıştırırdı.
    touched = _numstat_files(patch_path)
    if not touched:
        print("[promote] KRİTİK HATA — patch.diff'in dokunduğu dosya listesi boş, commit atlanıyor.")
        return False
    add_res = _run(["git", "add", *touched])
    commit_res = _run(["git", "commit", "-m", commit_msg])
    if commit_res.returncode != 0:
        print(f"[promote] KRİTİK HATA — git commit başarısız:\n{commit_res.stderr}")
        return False
    print(f"[promote] Merge edildi (git commit): {commit_res.stdout.strip().splitlines()[0] if commit_res.stdout else ''}")

    bump_registry(tenant, model, hyp_id, category, hypothesis_text,
                 evidence=f"GATE dm_p={dm_p:.4f}, Ladder-gate+BH-FDR+L7 geçti")
    _append_cross_tenant_note(tenant, model, hyp_id, category, hypothesis_text)

    ledger.decide(campaign_id, hyp_id, "accepted", dm_p, "pass", True,
                 f"GATE Ladder-gate+BH-FDR+L7 geçti — merge edildi.")
    print(f"[promote] SONUÇ: KABUL — {hyp_id} kalıcı hale geldi.")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    ok = promote(args.id, args.round, args.alpha)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

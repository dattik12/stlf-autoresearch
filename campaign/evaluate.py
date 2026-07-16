# -*- coding: utf-8 -*-
"""
campaign/evaluate.py — STLF-LAB P6 round adım 4b/5: aday değerlendirme.
========================================================================
Bir hipotezin (apply_and_check.py tarafından çalışma ağacına UYGULANMIŞ
durumdaki) etkisini fold bazında ölçer: DEV diliminden bir rung'un origin
altkümesinde hem ADAYI hem BASELINE'ı GERÇEKTEN koşturur (asof_regen.regen_one
— retrain-pahalı, L5), origin-düzeyi MAPE üretir, paired DM testiyle karşılaştırır.

GERÇEK MALİYET (2026-07-16 ölçüldü, bkz. §H): bir origin ~250-300 saniye —
Chronos'u atlamak (SKIP_CHRONOS, L5) yalnızca ~%7-15 hızlanma veriyor; asıl
maliyet feature engineering + 3 GBDT'nin eğitimi. Rung boyutları bu GERÇEK
sayıyla kuruldu (RUNG_ORIGIN_COUNTS), LAB_PLAN'ın aspirasyonel "9-10 fold"
sayısı DEĞİL.

Çıktı disiplini (LAB_PLAN §P6): bu script yalnızca DEV üzerinde çalışır ve
sonuçları TAM AÇIK basar (filtre yok — dev'de "kazanmadıkça sessiz" kuralı
YOK, o yalnızca GATE'te, promote.py'de geçerli). Locked'a bu script HİÇ
DOKUNMAZ (L1) — `judge.py` ayrı bir süreçtir.

BASELINE ÖNBELLEĞİ: bir round'daki 9 aday da AYNI baseline koduna (git HEAD'in
o anki commit'i, patch UYGULANMAMIŞ hali) karşı karşılaştırılır. Baseline'ı
her aday için yeniden koşturmak 9 kat israf olurdu — `campaign/_baseline_cache.json`
(gitignored) HEAD+tenant+model+origin anahtarıyla saklar, HEAD değişmediği
sürece (bir promote OLMADIĞI sürece) geçerli kalır.

Bu modül hem CLI'dır hem de promote.py'nin GATE değerlendirmesi için
import ettiği bir KÜTÜPHANEDİR (`evaluate_origins`).

Kullanım:
    python campaign/evaluate.py <id> --rung 0 [--round N]
    python campaign/evaluate.py <id> --rung 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CAMPAIGN_DIR = Path(__file__).resolve().parent
LAB_ROOT = CAMPAIGN_DIR.parent

sys.path.insert(0, str(CAMPAIGN_DIR))
import eval_protocol as ep  # noqa: E402
from apply_and_check import _run, _find_hypothesis_dir  # noqa: E402

BASELINE_CACHE_PATH = CAMPAIGN_DIR / "_baseline_cache.json"
LOCK_PATH = CAMPAIGN_DIR / ".active_campaign"

# GERÇEK ölçüm (2026-07-16): ~250-300s/origin. DM testi n>=5 ister
# (eval_protocol.diebold_mariano). rung0=5 -> en ucuz anlamlı sinyal; rung1=15
# -> ikinci elemeden sağ çıkanlar için daha derin; rung2=None(tüm dev) -> tek
# hayatta kalanın gate-öncesi son onayı. η=3 successive halving (9→3→1) rung0/
# rung1 ile eşleşir; rung2 opsiyoneldir (round dilerse rung1'den doğrudan
# promote.py'nin gate değerlendirmesine geçebilir).
RUNG_ORIGIN_COUNTS = {0: 5, 1: 15, 2: None}


def _load_tenant_modules(tenant: str):
    """ADM/GDZ'nin config+asof_regen modüllerini yükler. TEK bir invocation
    içinde YALNIZCA bir tenant yüklenir (ikisi birden yüklenirse run_context/
    forecast_logger gibi aynı-adlı modüller sys.path'te çakışır — bu yüzden
    her CLI çağrısı tek tenant'la sınırlı, L11'in zaten garanti ettiği şey)."""
    if tenant == "ADM":
        root = LAB_ROOT / "adm live"
        sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "src"))
        import config_live as C
        import asof_regen as AR
        return C, AR
    if tenant == "GDZ":
        root = LAB_ROOT / "gdz talep" / "live"
        sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "src"))
        import config_live_gdz as C
        import asof_regen_gdz as AR
        return C, AR
    raise ValueError(f"bilinmeyen tenant: {tenant}")


def _current_head() -> str:
    return _run(["git", "rev-parse", "HEAD"]).stdout.strip()


def _patch_is_applied(patch_path: Path) -> bool:
    """Patch şu an UYGULANMIŞ mı? (`git apply --check -R` başarılıysa evet —
    ters-uygulama temiz gider demek, yani ileri yönde zaten uygulanmış.)"""
    r = _run(["git", "apply", "--check", "-R", str(patch_path)])
    return r.returncode == 0


def _get_active_campaign_id() -> str:
    if not LOCK_PATH.exists():
        print("[evaluate] HATA — aktif kampanya kilidi yok. Önce preflight.py start.")
        sys.exit(1)
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))["campaign"]


def _lookup_target(hyp_id: str, campaign_id: str) -> tuple[str, str]:
    """Ledger'dan bu hipotezin (tenant, model) hedefini okur."""
    ledger_path = CAMPAIGN_DIR / "ledger.duckdb"
    if not ledger_path.exists():
        print("[evaluate] HATA — ledger yok. Önce `ledger.py add` ile hipotezi kaydet.")
        sys.exit(1)
    import duckdb
    con = duckdb.connect(str(ledger_path), read_only=True)
    try:
        row = con.execute(
            "SELECT tenant, model FROM hypotheses WHERE campaign_id = ? AND hypothesis_id = ?",
            [campaign_id, hyp_id]).fetchone()
    finally:
        con.close()
    if row is None:
        print(f"[evaluate] HATA — ledger'da yok: {campaign_id}/{hyp_id}. Önce `ledger.py add`.")
        sys.exit(1)
    return row[0], row[1]


# ---------------------------------------------------------------------------
# regen tek-origin çalıştırma + parse (baseline VEYA aday — fark sadece
# çalışma ağacının o an hangi durumda olduğu: patch uygulanmış mı değil mi)
# ---------------------------------------------------------------------------
def _run_one_origin(tenant: str, model: str, origin: str, scratch_tag: str) -> float | None:
    """Çalışma ağacının O ANKİ haliyle (aday ya da baseline, çağıran belirler)
    tek bir origin'i regen eder, hedef modelin MAPE'sini döner. GBDT kampanyası
    ise SKIP_CHRONOS=True (L5) — hedef model CHRONOS DEĞİLSE Chronos hiç koşmaz."""
    C, AR = _load_tenant_modules(tenant)
    scratch = C.LIVE_DIR / "data" / "_campaign_eval" / scratch_tag / "output"
    C.OUTPUT_DIR = scratch
    C.SKIP_CHRONOS = (model != "CHRONOS")  # L5

    res = AR.regen_one(origin)
    models_path = res.get("models_path")
    if not models_path or not Path(models_path).exists():
        print(f"[evaluate] UYARI — {origin}: models_REGEN üretilmedi.")
        return None

    actuals = ep._load_actuals(tenant)
    fold = ep.load_origin_fold(tenant, Path(models_path), actuals)
    if fold is None or fold.empty:
        print(f"[evaluate] UYARI — {origin}: actual join boş (henüz gerçekleşmemiş saatler?).")
        return None
    col = f"{model}_pred"
    if col not in fold.columns:
        print(f"[evaluate] HATA — {origin}: '{col}' kolonu REGEN çıktısında yok.")
        return None
    valid = fold[["y_actual", col]].dropna()
    if valid.empty:
        return None
    return ep._mape_loss(valid["y_actual"].to_numpy(), valid[col].to_numpy())


# ---------------------------------------------------------------------------
# baseline önbelleği (HEAD-anahtarlı — bir promote HEAD'i ilerletmedikçe geçerli)
# ---------------------------------------------------------------------------
def _load_baseline_cache() -> dict:
    if BASELINE_CACHE_PATH.exists():
        return json.loads(BASELINE_CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def _save_baseline_cache(cache: dict) -> None:
    BASELINE_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _baseline_key(tenant: str, model: str, head: str, origin: str) -> str:
    return f"{head}|{tenant}|{model}|{origin}"


def get_baseline_mapes(tenant: str, model: str, origins: list[str],
                       patch_path: Path) -> dict[str, float]:
    """Verilen origin'ler için baseline (HEAD, patch UYGULANMAMIŞ) MAPE'sini
    döner — önbellekte varsa oradan, yoksa patch'i GEÇİCİ olarak geri alıp
    koşturur, sonra patch'i YENİDEN uygular (adayın çağıran tarafından beklenen
    'uygulanmış' durumunu bozmadan)."""
    head = _current_head()
    cache = _load_baseline_cache()
    missing = [o for o in origins if _baseline_key(tenant, model, head, o) not in cache]

    if missing:
        was_applied = _patch_is_applied(patch_path)
        if was_applied:
            r = _run(["git", "apply", "-R", str(patch_path)])
            if r.returncode != 0:
                print(f"[evaluate] HATA — baseline için patch geri alınamadı:\n{r.stderr}")
                sys.exit(1)
        try:
            for o in missing:
                print(f"[evaluate] baseline koşuluyor: {tenant}/{model} {o} ...")
                mape = _run_one_origin(tenant, model, o, scratch_tag="_baseline")
                if mape is not None:
                    cache[_baseline_key(tenant, model, head, o)] = mape
            _save_baseline_cache(cache)
        finally:
            if was_applied:
                r = _run(["git", "apply", str(patch_path)])
                if r.returncode != 0:
                    print(f"[evaluate] KRİTİK HATA — patch yeniden uygulanamadı:\n{r.stderr}")
                    print("            Çalışma ağacı TUTARSIZ durumda kalmış olabilir — "
                          "elle kontrol et (`git status`, `git apply <patch>`).")
                    sys.exit(1)

    return {o: cache[_baseline_key(tenant, model, head, o)]
            for o in origins if _baseline_key(tenant, model, head, o) in cache}


def get_candidate_mapes(tenant: str, model: str, origins: list[str],
                        hyp_id: str) -> dict[str, float]:
    """Adayın (çalışma ağacı ŞU AN bu haliyle) MAPE'sini döner — önbelleksiz,
    her çağrıda taze koşulur (adayın kodu round içinde SABİT kalır ama farklı
    rung'lar farklı origin kümesi ister, önbellek burada gerekmez/yanıltıcı olur)."""
    out = {}
    for o in origins:
        print(f"[evaluate] aday koşuluyor: {tenant}/{model} {o} ({hyp_id}) ...")
        mape = _run_one_origin(tenant, model, o, scratch_tag=hyp_id)
        if mape is not None:
            out[o] = mape
    return out


def select_rung_origins(tenant: str, rung: int) -> list[str]:
    split = ep.load_split(tenant)
    dev = split["dev"]
    n = RUNG_ORIGIN_COUNTS.get(rung)
    return dev if n is None else dev[:min(n, len(dev))]


# ---------------------------------------------------------------------------
# ana değerlendirme — evaluate.py CLI VE promote.py'nin gate değerlendirmesi
# tarafından ORTAK kullanılır (origins listesi çağıran tarafından verilir)
# ---------------------------------------------------------------------------
def evaluate_origins(tenant: str, model: str, origins: list[str], hyp_id: str,
                     patch_path: Path) -> dict:
    if len(origins) < 5:
        print(f"[evaluate] UYARI — {len(origins)} origin < 5, DM testi için yetersiz "
              f"olabilir (eval_protocol.diebold_mariano en az 5 ister).")

    baseline = get_baseline_mapes(tenant, model, origins, patch_path)
    candidate = get_candidate_mapes(tenant, model, origins, hyp_id)

    common = sorted(set(baseline) & set(candidate))
    if len(common) < 5:
        return {"status": "YETERSIZ_VERI", "n_common": len(common),
               "baseline": baseline, "candidate": candidate}

    b_arr = np.array([baseline[o] for o in common])
    c_arr = np.array([candidate[o] for o in common])
    dm = ep.diebold_mariano(c_arr, b_arr)

    return {
        "status": "OK",
        "tenant": tenant, "model": model, "hyp_id": hyp_id,
        "n": len(common), "origins": common,
        "baseline_mape_mean": float(b_arr.mean()),
        "candidate_mape_mean": float(c_arr.mean()),
        "delta_mape": float(b_arr.mean() - c_arr.mean()),  # pozitif = aday DAHA İYİ
        "dm_stat": dm["dm_stat"], "dm_p_value": dm["p_value"],
        "candidate_better_significant": bool(dm.get("a_better", False)),
        "candidate_worse_significant": bool(dm.get("b_better", False)),
        # HAM diziler — DEV modunda bu fonksiyonun çağıranı (evaluate.py CLI'ı)
        # bunları TAM AÇIK basar; ama promote.py GATE'te bunları asla doğrudan
        # BASMAZ, yalnızca ep.ladder_gate()'e girdi olarak kullanır (L1 — gate
        # sonucu kazanmadıkça sessiz kalmalı, ham sayı sızdırılmaz).
        "candidate_mape_array": c_arr,
        "baseline_mape_array": b_arr,
    }


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--rung", type=int, required=True, choices=list(RUNG_ORIGIN_COUNTS))
    args = ap.parse_args()

    hyp_dir = _find_hypothesis_dir(args.id, args.round)
    patch_path = hyp_dir / "patch.diff"
    campaign_id = _get_active_campaign_id()
    tenant, model = _lookup_target(args.id, campaign_id)

    if not _patch_is_applied(patch_path):
        print(f"[evaluate] HATA — '{args.id}' patch'i çalışma ağacında UYGULANMIŞ "
              f"görünmüyor. Önce `apply_and_check.py {args.id}` çalıştır.")
        sys.exit(1)

    origins = select_rung_origins(tenant, args.rung)
    print(f"[evaluate] {tenant}/{model} — rung{args.rung}, {len(origins)} origin: {origins}")

    result = evaluate_origins(tenant, model, origins, args.id, patch_path)

    print()
    print("=" * 60)
    print(f"DEV SONUÇLARI (TAM AÇIK — filtre yok, sadece GATE'te filtrelenir)")
    print("=" * 60)
    if result["status"] != "OK":
        print(f"SONUÇ: {result['status']} (ortak origin: {result.get('n_common', 0)})")
        sys.exit(1)
    print(f"  n_origin (ortak)   : {result['n']}")
    print(f"  baseline MAPE (ort): {result['baseline_mape_mean']:.4f}")
    print(f"  aday MAPE (ort)    : {result['candidate_mape_mean']:.4f}")
    print(f"  delta (poz=aday iyi): {result['delta_mape']:+.4f}")
    print(f"  DM p-value         : {result['dm_p_value']:.4f}")
    print(f"  aday anlamlı-iyi   : {result['candidate_better_significant']}")
    print(f"  aday anlamlı-kötü  : {result['candidate_worse_significant']}")
    print()
    print(f"[evaluate] Sıradaki: `ledger.py rung --id {args.id} --rung {args.rung} "
          f"--n-folds {result['n']} --mape {result['candidate_mape_mean']:.4f} "
          f"--delta {result['delta_mape']:.4f}` (+ hayatta kaldıysa --survived)")


if __name__ == "__main__":
    main()

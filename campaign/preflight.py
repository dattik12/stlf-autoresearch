# -*- coding: utf-8 -*-
"""
campaign/preflight.py — STLF-LAB P6.0/P6 round adım 0.
========================================================
Her round'un İLK adımı budur (LAB_PLAN.md §P6, "ROUND AKIŞI" adım 0). İki işi var:

  1. **L11 kilidi**: aynı anda yalnızca TEK kampanya aktif olabilir (8 kombinasyon
     hiçbir zaman paralel LLM-agent olarak koşmaz). `.active_campaign` dosyası bunu
     KOD seviyesinde garanti eder — politika değil, mekanik engel.
  2. **L0 eval-kilidi hash kontrolü**: eval_protocol.py / split JSON / veri pipeline
     dosyalarının hash'i round başından round başına DEĞİŞMEMİŞ olmalı; değiştiyse
     round geçersiz sayılır (agent'ın "hakem"i kurcalamadığının kanıtı).

Kullanım:
    python campaign/preflight.py --campaign gdz_xgboost start   # her round'un 0. adımı
    python campaign/preflight.py --campaign gdz_xgboost end     # kampanya biterken/duraklarken

`start`: kilit yoksa ALIR. Kilit AYNI kampanyaya aitse heartbeat'i tazeler, devam eder.
         Kilit BAŞKA kampanyaya aitse ve heartbeat TAZE ise (< STALE_HOURS) REDDEDER.
         Heartbeat BAYAT ise (önceki oturum çökmüş/terk edilmiş sayılır) devralır.

NOT (tasarım kararı, 2026-07-16 doğrulandı): kilit PID-canlılığıyla DEĞİL, heartbeat
zaman damgasıyla korunur. Gerekçe: `preflight.py` her çağrıda taze bir alt-process'te
çalışır ve hemen çıkar; ayrıca ajan/kabuk oturumları araçtan araca (Claude Code/OpenCode/
elle) farklı process-ağaçları kurabilir (L13 — araç-bağımsızlık). PID kontrolü bu yüzden
HER ZAMAN "sahip artık çalışmıyor" der ve kilidi anlamsız kılar — bu, bu dosya yazılırken
gerçek bir test koşusunda YAKALANDI. Heartbeat/TTL, hangi araç sürücü olursa olsun aynı
şekilde çalışır: aynı kampanya round attıkça (`start` çağırdıkça) heartbeat tazelenir;
STALE_HOURS boyunca hiç round atılmazsa kampanya "terk edilmiş" sayılır ve devralınabilir.

`end`:   kiliyi SADECE sahibiyse siler.

NOT: Bu dosya kendisi de L0 kapsamındadır (agent tarafından değiştirilemez) — hash
manifestine preflight.py'nin kendisi de dahildir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

CAMPAIGN_DIR = Path(__file__).resolve().parent
LOCK_PATH = CAMPAIGN_DIR / ".active_campaign"
MANIFEST_PATH = CAMPAIGN_DIR / ".eval_lock_manifest.json"

# Bir kilit bu kadar saat boyunca tazelenmezse "terk edilmiş" sayılır ve devralınabilir.
# Tek bir round (retrain-pahalı, rung'lu) saatler sürebilir (ör. 90 fold × birkaç dk) —
# eşik bunu rahatça kapsayacak kadar yüksek, ama bir gecelik unutmayı da yakalayacak
# kadar düşük tutuldu.
STALE_HOURS = 12

# L0 — bu dosyalar hipotez round'ları arasında ASLA değişmemeli (agent yazma-yasaklı).
# Yollar campaign/ köküne göreli.
#
# DÜZELTME (2026-07-16, P5 öncesi): ilk sürüm burada `splits/split_manifest.json`
# arıyordu — P3 dosyaları `state/split_{adm,gdz}.json` adıyla yazdığı için bu yol hiç
# var olmadı ve manifest sessizce yalnızca 3 .py dosyasını koruyordu. Yani split ve
# donmuş τ değerleri fiilen KORUMASIZDI (LAB_PLAN §B-L0 bunları açıkça yazma-yasaklı
# ilan etmesine rağmen). Yollar gerçek P3 çıktılarıyla hizalandı ve eksik yol artık
# sessizce atlanmıyor (bkz. _build_manifest) — aynı kayma bir daha sessiz kalmasın.
L0_PROTECTED = [
    "eval_protocol.py",
    "judge.py",
    "preflight.py",
    "program.md",     # kampanya anayasası (P5) — agent kendi kurallarını değiştiremez
    "promote.py",     # hakem (P6) — agent kendi kabul kapılarını gevşetemez
    "evaluate.py",    # ölçüm zinciri (P6) — MAPE formülü/baseline mantığı kendi lehine oynatılamaz
    "apply_and_check.py",  # L3 fast-fail + L0/kapsam kontrolü — kurcalanırsa kendi korumasını delik deşik eder
    "diagnose.py",    # L1 dev-only filtresi burada (_dev_only_origins) — kurcalanırsa locked/gate sızar (2026-07-16 denetimi)
    "state/split_adm.json",
    "state/split_gdz.json",
    "state/tau_adm.json",
    "state/tau_gdz.json",
    "state/eval_lock.json",
]

_TS_FMT = "%Y-%m-%dT%H:%M:%S"


def _now() -> str:
    return datetime.now().strftime(_TS_FMT)


def _parse_ts(s: str) -> datetime:
    return datetime.strptime(s, _TS_FMT)


def _hash_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _build_manifest() -> tuple[dict, list[str]]:
    """Korunan dosyaların hash'lerini ve BULUNAMAYAN yolların listesini döndürür."""
    out, missing = {}, []
    for rel in L0_PROTECTED:
        p = CAMPAIGN_DIR / rel
        if p.exists():
            out[rel] = _hash_file(p)
        else:
            missing.append(rel)
    return out, missing


def check_eval_lock() -> None:
    current, missing = _build_manifest()
    if missing:
        print(f"[preflight] UYARI — L0 listesindeki şu yollar bulunamadı, KORUNMUYORLAR: {missing}")
        print("            Yol adı kaymış ya da dosya silinmiş olabilir; L0_PROTECTED'ı doğrula.")
    if not MANIFEST_PATH.exists():
        MANIFEST_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
        print(f"[preflight] L0 manifest ilk kez oluşturuldu ({len(current)} dosya).")
        return
    saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mismatches = [rel for rel, h in current.items() if rel in saved and saved[rel] != h]
    if mismatches:
        print(f"[preflight] HATA — L0 ihlali: şu dosyalar round'lar arasında değişmiş: {mismatches}")
        print("            Bu round GEÇERSİZ. İnsan onayı olmadan bu dosyalar değiştirilemez.")
        sys.exit(1)
    if set(current) - set(saved):
        saved.update(current)
        MANIFEST_PATH.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(f"[preflight] L0 manifest OK ({len(current)} dosya, değişiklik yok).")


def acquire_lock(campaign_name: str) -> None:
    started_at = _now()  # varsayılan: yeni kilit (ilk alım veya devralma)

    if LOCK_PATH.exists():
        try:
            info = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
            owner = info.get("campaign")
            heartbeat = _parse_ts(info["heartbeat"])
        except Exception:
            print("[preflight] UYARI — kilit dosyası bozuk/okunamadı, sıfırdan alınıyor.")
            owner, heartbeat = None, None

        if owner and owner != campaign_name:
            age = (datetime.now() - heartbeat) if heartbeat else timedelta(days=999)
            if age < timedelta(hours=STALE_HOURS):
                print(f"[preflight] REDDEDİLDİ — aktif kampanya var: '{owner}' "
                      f"(son heartbeat {age} önce, eşik {STALE_HOURS}sa). "
                      f"'{campaign_name}' şimdi başlayamaz.")
                print("            L11: kampanyalar SIRALI işlenir, paralel değil.")
                sys.exit(1)
            print(f"[preflight] Terk edilmiş kilit devralınıyor: '{owner}' "
                  f"(son heartbeat {age} önce, eşik {STALE_HOURS}sa aşıldı).")
        elif owner == campaign_name:
            # Aynı kampanya devam ediyor — orijinal started_at korunur, sadece heartbeat tazelenir.
            started_at = info.get("started_at", started_at)
            print(f"[preflight] '{campaign_name}' zaten aktif kilit sahibi, heartbeat tazeleniyor.")

    LOCK_PATH.write_text(json.dumps({
        "campaign": campaign_name,
        "started_at": started_at,
        "heartbeat": _now(),
    }, indent=2), encoding="utf-8")
    print(f"[preflight] Kilit/heartbeat OK: '{campaign_name}'.")


def release_lock(campaign_name: str) -> None:
    if not LOCK_PATH.exists():
        print("[preflight] Kilit zaten yok.")
        return
    info = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if info.get("campaign") != campaign_name:
        print(f"[preflight] UYARI — kilit '{info.get('campaign')}' adına, "
              f"'{campaign_name}' silmeye çalışıyor. Silinmedi.")
        sys.exit(1)
    LOCK_PATH.unlink()
    print(f"[preflight] Kilit serbest bırakıldı: '{campaign_name}'.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True, help="örn. gdz_xgboost")
    ap.add_argument("phase", choices=["start", "end"])
    args = ap.parse_args()

    if args.phase == "start":
        acquire_lock(args.campaign)
        check_eval_lock()
    else:
        release_lock(args.campaign)


if __name__ == "__main__":
    main()

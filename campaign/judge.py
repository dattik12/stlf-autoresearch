# -*- coding: utf-8 -*-
"""
judge.py — STLF-LAB P3: Hakem süreci (L1 izolasyonu).

LAB_PLAN.md §P3 + §B-L1. Locked fold verisi/skorları kampanya agent'ına HİÇBİR
biçimde gösterilmez. Bu script AYRI PROCESS olarak çalışır (kampanya agent'ının
kendi Python sürecinde import EDİLMEZ — subprocess.run ile çağrılır, agent
stdout'ta SADECE "GEÇTİ"/"KALDI" görür, hiçbir sayısal MAPE/DM değeri basılmaz).

Kampanya başına en fazla `--max-views` (varsayılan 5) bakış (LAB_PLAN §B-L1
"Kampanya başına maks 5 hakem bakışı, sayaç ledger'da"). Aşılırsa hakem
ÇALIŞMAZ, "BUDGET_ASILDI" ile çıkar.

Kullanım:
    python campaign/judge.py --tenant GDZ --campaign-id gdz_xgb_r1 \\
        --candidate-col ENSEMBLE --baseline-col XGB
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_protocol as ep  # noqa: E402

STATE_DIR = ep.STATE_DIR
VIEW_LEDGER_PATH = STATE_DIR / "judge_view_ledger.json"
JUDGE_LOG_PATH = STATE_DIR / "judge_ledger.json"  # sayisal SIZDIRMAYAN denetim izi


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_json(path: Path, obj: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_and_increment_view_budget(campaign_id: str, max_views: int) -> tuple[bool, int]:
    ledger = _load_json(VIEW_LEDGER_PATH)
    n = ledger.get(campaign_id, 0)
    if n >= max_views:
        return False, n
    ledger[campaign_id] = n + 1
    _save_json(VIEW_LEDGER_PATH, ledger)
    return True, n + 1


def _append_audit_entry(campaign_id: str, tenant: str, candidate_col: str,
                         baseline_col: str, decision: str, view_no: int) -> None:
    """Denetim izi — KASITLI OLARAK sayısal skor İÇERMEZ (L1: "kesin MAPE bile
    verilmez"). Sadece karar + zaman damgası + bakış numarası."""
    log = _load_json(JUDGE_LOG_PATH)
    entries = log.setdefault(campaign_id, [])
    entries.append({
        "tenant": tenant,
        "candidate_col": candidate_col,
        "baseline_col": baseline_col,
        "decision": decision,
        "view_no": view_no,
        "ts": datetime.now(timezone.utc).isoformat(),
    })
    _save_json(JUDGE_LOG_PATH, log)


def judge(tenant: str, candidate_col: str, baseline_col: str, campaign_id: str,
          horizon: str | None = None, max_views: int = 5, alpha: float = 0.05) -> str:
    """LOCKED dilimde candidate vs baseline karşılaştırır. Karar kuralı: candidate
    baseline'dan İSTATİSTİKSEL OLARAK ANLAMLI DERECEDE KÖTÜ DEĞİLSE (DM testi,
    tek-yönlü, alpha) GEÇTİ — yani gate aşamasının zaten gösterdiği kazancın
    locked'ta da (aşırı-uyum olmadığı) TEYİT edilmesi aranır, tekrar bir "daha
    iyi olma" ispatı değil (bu, gate+judge iki-aşamalı huniye uygundur: gate
    filtreler, judge doğrular)."""
    ok, view_no = _check_and_increment_view_budget(campaign_id, max_views)
    if not ok:
        print("BUDGET_ASILDI")
        return "BUDGET_ASILDI"

    if not ep.verify_lock(tenant):
        print("KILIT_GECERSIZ")
        _append_audit_entry(campaign_id, tenant, candidate_col, baseline_col, "KILIT_GECERSIZ", view_no)
        return "KILIT_GECERSIZ"

    split = ep.load_split(tenant)
    table = ep.build_fold_table(tenant, horizon=horizon)
    locked_dates = set(pd.to_datetime(split["locked"]))

    cand = table[(table["model"] == candidate_col) & (table["origin_date"].isin(locked_dates))]
    base = table[(table["model"] == baseline_col) & (table["origin_date"].isin(locked_dates))]
    cand = cand.sort_values("origin_date")
    base = base.sort_values("origin_date")

    common = sorted(set(cand["origin_date"]) & set(base["origin_date"]))
    if len(common) < 5:
        print("YETERSIZ_VERI")
        _append_audit_entry(campaign_id, tenant, candidate_col, baseline_col, "YETERSIZ_VERI", view_no)
        return "YETERSIZ_VERI"

    cand_mape = cand.set_index("origin_date").loc[common, "mape"].to_numpy()
    base_mape = base.set_index("origin_date").loc[common, "mape"].to_numpy()

    dm = ep.diebold_mariano(cand_mape, base_mape)
    # Tek-yonlu: candidate ANLAMLI DERECEDE kotu degilse GECTI (mean_diff>0 ve
    # p<alpha ise candidate DAHA KOTU VE anlamli -> KALDI; aksi halde GECTI).
    candidate_significantly_worse = bool(dm["mean_diff"] > 0 and dm["p_value"] < alpha)
    decision = "KALDI" if candidate_significantly_worse else "GEÇTİ"

    _append_audit_entry(campaign_id, tenant, candidate_col, baseline_col, decision, view_no)
    print(decision)
    return decision


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant", required=True, choices=ep.TENANTS)
    ap.add_argument("--campaign-id", required=True)
    ap.add_argument("--candidate-col", required=True)
    ap.add_argument("--baseline-col", required=True)
    ap.add_argument("--horizon", default=None, choices=["T+1", "T+2", None])
    ap.add_argument("--max-views", type=int, default=5)
    args = ap.parse_args()
    judge(args.tenant, args.candidate_col, args.baseline_col, args.campaign_id,
          horizon=args.horizon, max_views=args.max_views)


if __name__ == "__main__":
    main()

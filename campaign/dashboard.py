# -*- coding: utf-8 -*-
"""
campaign/dashboard.py — STLF-LAB P8 (dışarıdan izleme, iskelet).
==================================================================
Kullanıcı talebi (2026-07-16): P3.folds ilerledikçe 8 modelin MAPE'sini
gözlemlemek + kampanya döngüsünü (ne deneniyor/kabul/red) dışarıdan izlemek.

Bu script READ-ONLY bir HTML anlık görüntüsü üretir: `eval_protocol.
build_fold_table()`'dan 4 temel modelin (XGB/LGBM/CAT/CHRONOS) origin-bazlı
MAPE serisini + fold envanteri ilerlemesini (mevcut/365 hedef) + varsa aktif
kampanyanın ledger özetini okur. LOCKED veriye HİÇ dokunmaz (L1 — bu izleme
katmanı için de bağlayıcı, nihai raporun anlamını korumak için).

Kullanım:
    python campaign/dashboard.py [--out campaign/dashboard.html]

Not: LİVE-UPDATING değildir — bir anlık görüntüdür. Güncellemek için yeniden
çalıştır (birkaç saniye sürer, ağır compute yok).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CAMPAIGN_DIR = Path(__file__).resolve().parent
LAB_ROOT = CAMPAIGN_DIR.parent
sys.path.insert(0, str(CAMPAIGN_DIR))
import eval_protocol as ep  # noqa: E402

TARGET_FOLDS = 365
MODELS = ["XGB", "LGBM", "CAT", "CHRONOS"]


def _tenant_series(tenant: str) -> dict:
    table = ep.build_fold_table(tenant)
    if table.empty:
        return {"n_origins": 0, "series": {m: [] for m in MODELS}}
    n_origins = table["origin_date"].nunique()
    series = {}
    for m in MODELS:
        sub = table[table["model"] == m].sort_values("origin_date")
        series[m] = [
            {"date": d.strftime("%Y-%m-%d"), "mape": round(float(v), 3)}
            for d, v in zip(sub["origin_date"], sub["mape"])
        ]
    return {"n_origins": int(n_origins), "series": series}


def _campaign_state() -> dict:
    """Aktif kampanya var mı + ledger özeti. YOKSA açıkça 'idle' döner —
    uydurma veri yok."""
    lock_path = CAMPAIGN_DIR / ".active_campaign"
    ledger_path = CAMPAIGN_DIR / "ledger.duckdb"
    if not lock_path.exists() or not ledger_path.exists():
        return {"active": False}

    active_campaign = json.loads(lock_path.read_text(encoding="utf-8"))
    import duckdb
    con = duckdb.connect(str(ledger_path), read_only=True)
    try:
        campaign_id = active_campaign.get("campaign")
        rows = con.execute("""
            SELECT h.round, h.hypothesis_id, h.category, h.hypothesis_text,
                   d.decision, d.rejection_type, d.reason, h.ts
            FROM hypotheses h LEFT JOIN decisions d ON d.hyp_pk = h.pk
            WHERE h.campaign_id = ? ORDER BY h.round DESC, h.hypothesis_id
        """, [campaign_id]).fetchall()
        cat_stats = con.execute("""
            SELECT h.category, COUNT(*) denendi,
                   SUM(CASE WHEN d.decision='accepted' THEN 1 ELSE 0 END) kabul
            FROM hypotheses h LEFT JOIN decisions d ON d.hyp_pk = h.pk
            WHERE h.campaign_id = ? GROUP BY h.category
        """, [campaign_id]).fetchall()
    finally:
        con.close()

    hyps = [{"round": r[0], "id": r[1], "category": r[2], "text": r[3],
            "decision": r[4] or "pending", "rejection_type": r[5],
            "reason": r[6], "ts": r[7]} for r in rows]
    n_accepted = sum(1 for h in hyps if h["decision"] == "accepted")
    n_rejected = sum(1 for h in hyps if h["decision"] == "rejected")
    n_pending = sum(1 for h in hyps if h["decision"] == "pending")

    return {
        "active": True,
        "campaign_id": active_campaign.get("campaign"),
        "started_at": active_campaign.get("started_at"),
        "heartbeat": active_campaign.get("heartbeat"),
        "n_hypotheses": len(hyps), "n_accepted": n_accepted,
        "n_rejected": n_rejected, "n_pending": n_pending,
        "hypotheses": hyps[:30],
        "categories": [{"category": c, "denendi": d, "kabul": k or 0}
                       for c, d, k in cat_stats],
    }


def build(out_path: Path) -> Path:
    data = {
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "target_folds": TARGET_FOLDS,
        "tenants": {t: _tenant_series(t) for t in ("ADM", "GDZ")},
        "campaign": _campaign_state(),
    }
    template_path = CAMPAIGN_DIR / "dashboard_template.html"
    html = template_path.read_text(encoding="utf-8")
    html = html.replace("__DASHBOARD_DATA__", json.dumps(data, ensure_ascii=False))
    out_path.write_text(html, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CAMPAIGN_DIR / "dashboard.html"))
    args = ap.parse_args()
    p = build(Path(args.out))
    print(f"[dashboard] üretildi: {p}")

"""GDZ subprocess'inin aynı adlı ADM helper'larını yüklememesini korur."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


LIVE_DIR = Path(__file__).parents[1]


def test_run_daily_binds_only_gdz_helpers():
    code = r'''
import json
import run_daily

functions = {
    "run_context": run_daily.start_run,
    "forecast_logger": run_daily.write_forecast_log,
    "scorecard": run_daily.build_daily_scorecard,
}
result = {}
for name, fn in functions.items():
    config = fn.__globals__.get("C")
    result[name] = {
        "edas_id": getattr(config, "EDAS_ID", None),
        "config_file": str(getattr(config, "__file__", "")),
        "module_file": str(__import__(fn.__module__).__file__),
    }
print(json.dumps(result))
'''
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=LIVE_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    result = json.loads(completed.stdout.strip().splitlines()[-1])

    for helper, details in result.items():
        assert details["edas_id"] == "GDZ", (helper, details)
        assert "gdz talep" in details["config_file"].lower(), (helper, details)
        assert "gdz talep" in details["module_file"].lower(), (helper, details)

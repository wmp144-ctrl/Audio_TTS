#!/usr/bin/env python3
"""Real status report for all 18 models on this machine.

    python scripts/check_models.py            # current status (files, runtime, state)
    python scripts/check_models.py --test     # also run the trial test for models that have files
    python scripts/check_models.py --json report.json
    python scripts/check_models.py --markdown report.md

The report uses the same checks as the GUI: files on disk with exact sizes,
runtime environment present, and an actual trial transcription on
app/assets/test_fa.wav (only with --test).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.model_manager import ModelManager  # noqa: E402
from app.hardware.detector import detect  # noqa: E402
from app.storage.state import READY  # noqa: E402


def collect(manager: ModelManager, run_test: bool) -> list[dict]:
    rows = []
    for model in manager.registry.models():
        state = manager.state.get(model.id)
        verification = manager.verify_files(model)
        rt_status = manager.runtime.status(model.runtime)
        blockers = manager.blockers(model)
        row = {
            "order": model.order,
            "id": model.id,
            "name": model.name,
            "source": model.source_url,
            "repo": model.repo,
            "revision": model.revision,
            "adapter": model.adapter,
            "runtime": model.runtime,
            "download_MB": model.size_mb,
            "downloaded": verification.ok,
            "missing_files": verification.missing_files,
            "runtime_installed": rt_status.installed,
            "status": state.get("status"),
            "error": state.get("error", ""),
            "tested_at": state.get("verified_at", 0),
            "tested_device": state.get("tested_device", ""),
            "test_text": state.get("test_text", ""),
            "blockers": blockers,
            "trial_test": "",
        }
        if run_test:
            if not verification.ok:
                row["trial_test"] = "skipped: files not downloaded"
            elif blockers:
                row["trial_test"] = "skipped: " + " ".join(blockers)
            else:
                try:
                    res = manager.test(model.id, progress=lambda v, m: None)
                    row["trial_test"] = f"OK ({res.elapsed_sec:.1f}s, {res.device}): {res.text[:80]}"
                except Exception as exc:  # noqa: BLE001
                    row["trial_test"] = f"FAILED: {exc}"
        rows.append(row)
    return rows


def to_markdown(rows: list[dict], system_info) -> str:
    lines = [
        "# گزارش وضعیت واقعی مدل‌ها",
        "",
        f"تاریخ گزارش: {time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "## مشخصات سیستم",
        "```",
        system_info.summary_fa(),
        "```",
        "",
        "| # | مدل | Runtime | دانلود | Runtime نصب | وضعیت | آزمون واقعی |",
        "|---|------|---------|--------|--------------|--------|--------------|",
    ]
    for r in rows:
        test = r["trial_test"] or (f"موفق ({time.strftime('%Y-%m-%d %H:%M', time.localtime(r['tested_at']))}, {r['tested_device']})" if r["status"] == READY and r["tested_at"] else "انجام نشده")
        lines.append(
            f"| {r['order']} | {r['name']} | {r['runtime']} | {'بله' if r['downloaded'] else 'خیر'} | "
            f"{'بله' if r['runtime_installed'] else 'خیر'} | {r['status']} | {test} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="run the real trial test for downloaded models")
    parser.add_argument("--json", default="", help="write JSON report to this path")
    parser.add_argument("--markdown", default="", help="write Markdown report to this path")
    args = parser.parse_args()

    manager = ModelManager()
    system = detect()
    if args.test:
        print("Running trial tests; large models may take a long time ...", flush=True)
    rows = collect(manager, args.test)

    print(system.summary_fa())
    print()
    print(f"{'#':>2}  {'Model':<32} {'Runtime':<12} {'Files':<6} {'RuntimeEnv':<10} {'Status':<30} Trial test")
    for r in rows:
        print(
            f"{r['order']:>2}  {r['id']:<32} {r['runtime']:<12} {'yes' if r['downloaded'] else 'no':<6} "
            f"{'yes' if r['runtime_installed'] else 'no':<10} {str(r['status']):<30} {r['trial_test'] or ('-' if not r['tested_at'] else 'previously OK')}"
        )
    print()
    ready = sum(1 for r in rows if r["status"] == READY)
    downloaded = sum(1 for r in rows if r["downloaded"])
    print(f"Summary: downloaded={downloaded}/18, Ready={ready}/18")

    if args.json:
        Path(args.json).write_text(json.dumps({"system": system.to_dict(), "models": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
        print("JSON report:", args.json)
    if args.markdown:
        Path(args.markdown).write_text(to_markdown(rows, system), encoding="utf-8")
        print("Markdown report:", args.markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())

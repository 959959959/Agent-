from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from live_clip_agent.acceptance import (
    build_acceptance_report,
    discover_client_jobs,
    discover_task_runs,
    sync_manifest,
    write_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="盘点本地客户端任务并生成 V1 真实素材验收报告"
    )
    parser.add_argument(
        "--tasks-root",
        action="append",
        default=[],
        help="客户端 tasks 目录；可重复传入",
    )
    parser.add_argument(
        "--client-data",
        action="append",
        default=[],
        help="本地客户端数据目录；可重复传入",
    )
    parser.add_argument(
        "--output-dir", default="V1验收报告", help="报告与验收清单输出目录"
    )
    parser.add_argument("--manifest", help="验收清单；默认位于输出目录")
    parser.add_argument("--target-count", type=int, default=30)
    args = parser.parse_args()

    repository = Path(__file__).resolve().parent.parent
    local_app_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    client_data = [Path(value) for value in args.client_data] or [
        local_app_data / "LiveClipAgent"
    ]
    roots = [Path(value) for value in args.tasks_root] or [
        client_data[0] / "tasks"
    ]
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repository / output_dir
    manifest_path = Path(args.manifest) if args.manifest else output_dir / "v1_30_manifest.json"
    if not manifest_path.is_absolute():
        manifest_path = repository / manifest_path

    runs = discover_task_runs(roots)
    client_jobs = discover_client_jobs(client_data)
    manifest = sync_manifest(
        manifest_path, runs, target_count=args.target_count, client_jobs=client_jobs
    )
    report = build_acceptance_report(runs, manifest)
    json_path, markdown_path = write_report(report, output_dir)
    print(json.dumps({
        "status": report["status"],
        "rollout_decision": report["rollout_decision"]["decision"],
        "rollout_reasons": report["rollout_decision"]["reasons"],
        "task_runs": report["inventory"]["task_runs"],
        "client_jobs": len(client_jobs),
        "registered_materials": report["inventory"]["registered_materials"],
        "unique_sources": report["inventory"]["unique_sources"],
        "source_shortage": report["inventory"]["source_shortage"],
        "formal_v1_completed": report["inventory"]["formal_v1_completed"],
        "manifest": str(manifest_path.resolve()),
        "json_report": str(json_path),
        "markdown_report": str(markdown_path),
    }, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())

"""Start the desktop client or its bundled Agent worker."""

import importlib
import json
import os
import runpy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def configure_output_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="backslashreplace")


def enable_draft_only_edit_spec() -> None:
    """Apply the portable draft-only switch before the Agent reads EditSpec.

    This keeps the frozen pipeline unchanged and makes the temporary behavior
    fully reversible from Start-LiveClipAgent.bat.  Fail closed if a queued
    production task has no writable EditSpec: draft-only mode must never fall
    through to Jianying export by accident.
    """
    configured = os.environ.get("LIVE_CLIP_DRAFT_ONLY", "").strip().lower()
    if configured not in {"1", "true", "yes", "on"}:
        return
    try:
        edit_spec_index = sys.argv.index("--edit-spec") + 1
        edit_spec_path = Path(sys.argv[edit_spec_index]).resolve()
    except (ValueError, IndexError):
        raise SystemExit("仅草稿模式已启用，但任务没有 EditSpec；为避免误导出，已停止任务")
    try:
        payload = json.loads(edit_spec_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"仅草稿模式无法读取 EditSpec；为避免误导出，已停止任务：{exc}")
    if not isinstance(payload, dict):
        raise SystemExit("仅草稿模式要求 EditSpec 为 JSON 对象；为避免误导出，已停止任务")
    output = payload.setdefault("output", {})
    if not isinstance(output, dict):
        raise SystemExit("仅草稿模式要求 EditSpec.output 为 JSON 对象；为避免误导出，已停止任务")
    output["draft_only"] = True
    try:
        edit_spec_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError as exc:
        raise SystemExit(f"仅草稿模式无法写入 EditSpec；为避免误导出，已停止任务：{exc}")
    print("便携包仅草稿模式：已锁定 1–12 步完成后跳过剪映导出")


def main() -> int:
    configure_output_encoding()
    if getattr(sys, "frozen", False) and len(sys.argv) > 1:
        direct_script = Path(sys.argv[1])
        bundle_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)).resolve()
        if direct_script.suffix.lower() == ".py" and direct_script.is_file():
            script = direct_script.resolve()
            if bundle_root not in script.parents:
                raise SystemExit(f"invalid bundled script: {script}")
            sys.argv = [str(script), *sys.argv[2:]]
            try:
                runpy.run_path(str(script), run_name="__main__")
            except SystemExit as exc:
                return int(exc.code or 0)
            return 0
    if "--internal-script" in sys.argv:
        index = sys.argv.index("--internal-script")
        try:
            script_name = sys.argv[index + 1]
        except IndexError:
            raise SystemExit("--internal-script requires a script name")
        del sys.argv[index:index + 2]
        root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        script = (root / script_name).resolve()
        if root.resolve() not in script.parents or not script.is_file():
            raise SystemExit(f"invalid bundled script: {script_name}")
        sys.argv[0] = str(script)
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as exc:
            return int(exc.code or 0)
        return 0
    internal_commands = {
        "--legacy-pipeline": "auto_run",
        "--windows-export": "auto_exporter",
        "--open-draft": "open_draft",
        "--dialog-helper": "desktop_client.dialog_helper",
    }
    for flag, module_name in internal_commands.items():
        if flag in sys.argv:
            sys.argv.remove(flag)
            module = importlib.import_module(module_name)
            return module.main()
    if "--agent" in sys.argv:
        sys.argv.remove("--agent")
        enable_draft_only_edit_spec()
        from live_clip_agent.cli import main as agent_main

        return agent_main()

    from desktop_client.server import main as desktop_main

    return desktop_main()


if __name__ == "__main__":
    raise SystemExit(main())

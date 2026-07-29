"""Start the desktop client or its bundled Agent worker."""

import importlib
import runpy
import sys
from pathlib import Path


def configure_output_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure:
            reconfigure(encoding="utf-8", errors="backslashreplace")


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
        from live_clip_agent.cli import main as agent_main

        return agent_main()

    from desktop_client.server import main as desktop_main

    return desktop_main()


if __name__ == "__main__":
    raise SystemExit(main())

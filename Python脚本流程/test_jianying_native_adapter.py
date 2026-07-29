from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from live_clip_agent.jianying_native_adapter import (
    JianyingNativeAdapterError,
    apply_native_operations,
    probe_native_adapter,
)


class JianyingNativeAdapterTests(unittest.TestCase):
    def _sealed(self, root: Path) -> Path:
        draft = root / "draft"
        draft.mkdir()
        (draft / "draft_content.json").write_text("sealed-base64", encoding="ascii")
        (draft / "draft_info.json").write_text(
            json.dumps({"new_version": "110.0.0"}), encoding="utf-8"
        )
        (draft / "draft_meta_info.json").write_text(
            json.dumps({"draft_new_version": "139.0.0"}), encoding="utf-8"
        )
        return draft

    def test_sealed_draft_never_falls_back_without_native_bridge(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            draft = self._sealed(root)
            executable = root / "8.9.0.13361" / "JianyingPro.exe"
            executable.parent.mkdir()
            executable.touch()
            capability = probe_native_adapter(draft, executable)
            self.assertFalse(capability.ready)
            self.assertEqual(capability.reason, "native_bridge_not_configured")
            with self.assertRaisesRegex(JianyingNativeAdapterError, "不会退回 5.9"):
                apply_native_operations(draft, executable, [{"type": "subtitle_style"}])

    def test_bridge_evidence_must_prove_native_save_and_reopen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            draft = self._sealed(root)
            executable = root / "8.9.0.13361" / "JianyingPro.exe"
            executable.parent.mkdir()
            executable.touch()
            bridge = root / "bridge.exe"
            bridge.touch()
            original = __import__("os").environ.get("LIVECLIP_JIANYING_NATIVE_BRIDGE")
            __import__("os").environ["LIVECLIP_JIANYING_NATIVE_BRIDGE"] = str(bridge)
            try:
                bad = lambda *args, **kwargs: SimpleNamespace(
                    returncode=0, stdout='{"saved_with_draft_store":true}', stderr=""
                )
                with self.assertRaisesRegex(JianyingNativeAdapterError, "未通过验证门禁"):
                    apply_native_operations(draft, executable, [], runner=bad)
                good = lambda *args, **kwargs: SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        "saved_with_draft_store": True,
                        "cipher_preserved": True,
                        "reopen_verified": True,
                    }),
                    stderr="",
                )
                self.assertTrue(
                    apply_native_operations(draft, executable, [], runner=good)["reopen_verified"]
                )
            finally:
                if original is None:
                    __import__("os").environ.pop("LIVECLIP_JIANYING_NATIVE_BRIDGE", None)
                else:
                    __import__("os").environ["LIVECLIP_JIANYING_NATIVE_BRIDGE"] = original


if __name__ == "__main__":
    unittest.main()

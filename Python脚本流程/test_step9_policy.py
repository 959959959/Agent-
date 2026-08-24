import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent / "步骤9-花字音效.py"
SPEC = importlib.util.spec_from_file_location("step9_flower_sfx", SCRIPT)
STEP9 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(STEP9)


class Step9PolicyTests(unittest.TestCase):
    def test_zero_flower_limit_disables_flower_gate(self):
        policy = {"max_flower_texts": 0, "sound_effects_enabled": True}
        self.assertFalse(STEP9._feature_enabled(
            policy, "flower_text_enabled", "max_flower_texts"
        ))
        self.assertTrue(STEP9._feature_enabled(
            policy, "sound_effects_enabled", "max_sound_effects"
        ))


if __name__ == "__main__":
    unittest.main()

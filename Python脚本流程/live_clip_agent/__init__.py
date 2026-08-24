"""无人值守直播切片 Agent 核心。"""

import sys
from pathlib import Path


FLOW_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = FLOW_ROOT.parent
LEGACY_SCRIPT_ROOT = PROJECT_ROOT / "Python脚本流程"
if LEGACY_SCRIPT_ROOT.is_dir() and str(LEGACY_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_SCRIPT_ROOT))

from .contracts import ContractError, load_manifest, load_skill, load_style_pack
from .timeline import build_timeline, validate_timeline
from .analysis_pipeline import analyze_for_selection
from .edit_spec import compile_edit_spec, validate_edit_spec

__all__ = [
    "ContractError",
    "build_timeline",
    "analyze_for_selection",
    "compile_edit_spec",
    "load_manifest",
    "load_skill",
    "load_style_pack",
    "validate_timeline",
    "validate_edit_spec",
]

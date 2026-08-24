"""质量失败驱动的自动重剪控制器。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


REPAIR_ACTIONS = {
    "traceability": "reselect_non_overlapping_segments",
    "content_duration": "adjust_structure_or_extend_context",
    "required_structure": "reselect_required_content",
    "technical_media": "restart_adapter_and_export",
    "content_hook": "replace_hook",
    "subtitle_numbers": "retranscribe_and_verify_numbers",
    "similarity": "change_style_or_reselect_segments",
    "strategy_fit": "change_style_or_reselect_segments",
    "delivery_evidence": "repair_delivery_evidence",
    "asset_availability": "use_licensed_fallback_or_stop",
}


@dataclass(frozen=True)
class RecutAttempt:
    round_number: int
    actions: list[str]
    passed: bool
    report: dict[str, Any]


def repair_actions(report: dict[str, Any]) -> list[str]:
    actions = []
    for gate in report.get("gates", []):
        if gate.get("passed"):
            continue
        if str(gate.get("gate")) == "delivery_evidence":
            details = gate.get("details") or gate.get("evidence") or {}
            failure_text = " ".join(str(item) for item in (gate.get("failure_reasons") or []))
            failure_text += " " + str(details)
            if any(token in failure_text.lower() for token in ("subtitle", "word_timing", "semantic")):
                if "retranscribe_and_verify_numbers" not in actions:
                    actions.append("retranscribe_and_verify_numbers")
        action = REPAIR_ACTIONS.get(str(gate.get("gate")), "stop_and_report")
        if action not in actions:
            actions.append(action)
    return actions or ["stop_and_report"]


def run_recut_loop(
    initial_report: dict[str, Any],
    max_rounds: int,
    repair: Callable[[int, list[str], dict[str, Any]], dict[str, Any]],
) -> tuple[dict[str, Any], list[RecutAttempt]]:
    rounds = min(max(int(max_rounds), 0), 3)
    report = initial_report
    attempts: list[RecutAttempt] = []
    for round_number in range(1, rounds + 1):
        if report.get("passed"):
            break
        actions = repair_actions(report)
        report = repair(round_number, actions, report)
        attempts.append(RecutAttempt(round_number, actions, bool(report.get("passed")), report))
    return report, attempts

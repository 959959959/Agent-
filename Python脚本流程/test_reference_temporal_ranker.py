from live_clip_agent.reference_temporal_ranker import (
    build_overlapping_candidates,
    commercial_structure,
    score_reference_text,
    train_reference_model,
)
from live_clip_agent.candidate_ranker import audio_selection_block_reason


def _policy():
    return {
        "temporal_ranker": {
            "positive_phrases": [
                "大家看清楚这个面料和工艺真的很漂亮",
                "只有十五件要的扣一马上上车",
                "专柜一万多今天这个价格非常划算",
            ],
            "negative_phrases": [
                "今天吃饭休息不需要讲了",
                "人民日报有句话教育下去",
                "算了结束不用讲解",
            ],
        }
    }


def test_reference_model_prefers_sales_evidence():
    model = train_reference_model(_policy())
    assert model["trained"]
    assert score_reference_text("看清楚正品面料工艺", model) > score_reference_text(
        "算了结束不用讲", model
    )


def test_overlapping_windows_keep_hook_and_cta_across_bad_breaks():
    sentences = [
        {"sentence_id": "s0", "text": "不要眨眼", "start_ms": 0, "end_ms": 1300},
        {"sentence_id": "s1", "text": "看清楚这个正品面料", "start_ms": 1350, "end_ms": 3600},
        {"sentence_id": "s2", "text": "要的扣一马上上车", "start_ms": 3700, "end_ms": 5900},
    ]
    candidates, report = build_overlapping_candidates(sentences, _policy())
    assert report["trained"]
    assert any(
        set(item["structure"]) >= {"hook", "product_demo"}
        for item in candidates
    )
    assert any("price_cta" in item["structure"] for item in candidates)


def test_hard_negative_is_not_automatic_candidate():
    structure, signals = commercial_structure("算了结束不需要讲")
    assert signals["hard_negative"] == 1.0
    candidates, _ = build_overlapping_candidates(
        [{"sentence_id": "s0", "text": "算了结束不需要讲", "start_ms": 0, "end_ms": 2000}],
        _policy(),
    )
    assert structure == []
    assert candidates and not candidates[0]["automatic_eligible"]


def test_audio_verified_temporal_window_is_not_blocked_by_visual_subtitle_guess():
    candidate = {
        "temporal_shadow_candidate": True,
        "sentences": [{"audio_verified": True}],
        "multimodal_review": {
            "decision": "needs_human_review",
            "reasons": ["subtitle_incorrect"],
            "audio_evidence_available": False,
        },
    }
    assert audio_selection_block_reason(candidate) is None

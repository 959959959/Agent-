"""
步骤3：ASR 转写、逐词时间戳、Qwen 文本校正和自动剪辑过滤。

用法：python "步骤3-ASR转写.py" <草稿路径>

输出：
  asr_result.json     完整转写、可供步骤4消费的 selection_sentences 和过滤分析
  asr_result_v2.json  Agent 使用的标准化、已过滤 ASR 数据
  asr_result.txt      完整逐句文本和毫秒时间戳
"""

from __future__ import annotations

import gc
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import difflib
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_clip_agent.asr_pipeline import normalize_asr_result
from live_clip_agent.simplified_chinese import to_simplified
from live_clip_agent.subtitle_qc import (
    annotate_automatic_review_signals,
    align_secondary_transcript,
    build_subtitle_qc_report,
    discard_unresolved_high_risk_sentences,
)


MODEL_NAME = os.environ.get("WHISPERX_MODEL", "large-v3")
ASR_ENGINE = os.environ.get("ASR_ENGINE", "faster-whisper").strip().lower()
ASR_DEVICE = os.environ.get("ASR_DEVICE", "auto").strip().lower()
ASR_BEAM_SIZE = max(1, int(os.environ.get("ASR_BEAM_SIZE", "5")))
ASR_BEST_OF = max(1, int(os.environ.get("ASR_BEST_OF", "5")))
ASR_TEMPERATURE = float(os.environ.get("ASR_TEMPERATURE", "0"))
ASR_VAD_MIN_SILENCE_MS = max(100, int(os.environ.get("ASR_VAD_MIN_SILENCE_MS", "350")))
ASR_VERIFY_AUDIO = os.environ.get("ASR_VERIFY_AUDIO", "1").strip().lower() in {"1", "true", "yes", "on"}
ASR_VERIFY_THRESHOLD = float(os.environ.get("ASR_VERIFY_THRESHOLD", "0.88"))
ASR_VERIFY_MAX_SEGMENTS = max(1, int(os.environ.get("ASR_VERIFY_MAX_SEGMENTS", "80")))
ASR_VERIFY_RETRIES = max(1, int(os.environ.get("ASR_VERIFY_RETRIES", "3")))
ASR_SECONDARY_ENGINE = os.environ.get("ASR_SECONDARY_ENGINE", "funasr").strip().lower()
ASR_SECONDARY_MODEL = os.environ.get("ASR_SECONDARY_MODEL", "paraformer-zh").strip()
ASR_SECONDARY_DEVICE = os.environ.get("ASR_SECONDARY_DEVICE", "cpu").strip().lower()
ASR_SECONDARY_DISAGREEMENT = max(
    0.0, min(1.0, float(os.environ.get("ASR_SECONDARY_DISAGREEMENT", "0.78")))
)
ASR_SUBTITLE_QC_STRICT = os.environ.get("ASR_SUBTITLE_QC_STRICT", "1").strip().lower() in {
    "1", "true", "yes", "on"
}
ASR_AUTO_DISCARD_HIGH_RISK = os.environ.get(
    "ASR_AUTO_DISCARD_HIGH_RISK", "1"
).strip().lower() in {"1", "true", "yes", "on"}
ASR_AUTO_DISCARD_MIN_SAFE_MS = max(
    1_000, int(os.environ.get("ASR_AUTO_DISCARD_MIN_SAFE_MS", "8000"))
)
ASR_MIN_COVERAGE = max(0.0, min(1.0, float(os.environ.get("ASR_MIN_COVERAGE", "0.70"))))
LAST_ASR_ERROR = ""
MIN_GAP_MS = int(os.environ.get("ASR_SENTENCE_GAP_MS", "500"))
MIN_SENTENCE_CHARS = int(os.environ.get("ASR_MIN_SENTENCE_CHARS", "4"))
MAX_SENTENCE_CHARS = int(os.environ.get("ASR_MAX_SENTENCE_CHARS", "30"))
SEMANTIC_UNIT_MAX_CHARS = int(os.environ.get("ASR_SEMANTIC_UNIT_MAX_CHARS", "14"))
SEMANTIC_MAX_SENTENCE_MS = int(os.environ.get("ASR_SEMANTIC_MAX_SENTENCE_MS", "5500"))
SEMANTIC_MAX_SENTENCE_CHARS = int(os.environ.get("ASR_SEMANTIC_MAX_SENTENCE_CHARS", "28"))
def _env_flag(name: str, *, default: bool = False) -> bool:
    """Read a boolean environment flag while keeping an explicit off switch."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_experience_policy() -> dict[str, Any]:
    """Load the compact paired-reference policy from the task Skill snapshot."""
    path = os.environ.get("LIVE_CLIP_SKILL", "")
    if not path:
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        value = payload.get("experience_policy", {}) if isinstance(payload, dict) else {}
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError):
        return {}


def _experience_prompt(policy: dict[str, Any], role: str) -> str:
    section = policy.get(role, {}) if isinstance(policy, dict) else {}
    if not isinstance(section, dict) or not section:
        return ""
    # Keep prompts bounded and auditable. The source audio remains authoritative.
    return (
        "\n\n本地成功成片经验（仅作为当前素材的偏好提示，不得凭空增删事实）："
        + json.dumps(section, ensure_ascii=False, separators=(",", ":"))[:5000]
        + "\n规则：优先参考已确认的术语、断句和结构；价格、数量、尺码、材质必须以当前音频为准；不确定时保留原始内容并标记待复核。"
    )


def _experience_values(value: Any) -> list[str]:
    """Return bounded phrase/term values from either a list or count map."""
    source = value.keys() if isinstance(value, dict) else (value or [])
    result: list[str] = []
    for item in source:
        text = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", str(item or "")).lower()
        if len(text) >= 4 and text not in result:
            result.append(text[:160])
        if len(result) >= 120:
            break
    return result


def _experience_similarity(text: str, values: list[str]) -> tuple[float, str]:
    """Match current grounded ASR against learned successful source speech."""
    normalized = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", str(text or "")).lower()
    if len(normalized) < 4:
        return 0.0, ""
    best_score = 0.0
    best_value = ""
    for candidate in values:
        if normalized == candidate:
            score = 1.0
        elif normalized in candidate or candidate in normalized:
            ratio = min(len(normalized), len(candidate)) / max(len(normalized), len(candidate))
            score = 0.88 + 0.12 * ratio
        else:
            score = difflib.SequenceMatcher(None, normalized, candidate).ratio()
        if score > best_score:
            best_score, best_value = score, candidate
    return best_score, best_value


def _experience_audio_evidence(
    text: str, experience_policy: dict[str, Any] | None
) -> dict[str, Any]:
    """Build a conservative Step-3 rescue decision from paired references.

    Experience never edits the transcript.  It can only keep words that are
    present in the current ASR, and every rescue remains auditable downstream.
    """
    audio = (
        experience_policy.get("audio", {})
        if isinstance(experience_policy, dict) else {}
    )
    positive = audio.get("positive", {}) if isinstance(audio, dict) else {}
    negative = audio.get("negative", {}) if isinstance(audio, dict) else {}
    positive_values = _experience_values(
        (positive or {}).get("phrases") if isinstance(positive, dict) else []
    )
    negative_values = _experience_values(
        (negative or {}).get("phrases") if isinstance(negative, dict) else []
    )
    if isinstance(negative, dict):
        negative_values.extend(
            item for item in _experience_values(negative.get("terms"))
            if item not in negative_values
        )
    positive_score, positive_match = _experience_similarity(text, positive_values)
    negative_score, negative_match = _experience_similarity(text, negative_values)
    rescue = bool(
        positive_score >= 0.72
        and positive_score >= negative_score + 0.12
        and negative_score < 0.78
    )
    return {
        "used": bool(positive_values or negative_values),
        "rescue": rescue,
        "positive_similarity": round(positive_score, 4),
        "negative_similarity": round(negative_score, 4),
        "positive_match": positive_match,
        "negative_match": negative_match,
        "source": "paired_reference_experience",
    }


def _experience_window_evidence(
    sentences: list[dict[str, Any]], experience_policy: dict[str, Any] | None
) -> dict[int, dict[str, Any]]:
    """Align learned positive phrases to the best current sentence window.

    Finished edits often join several source ASR sentences into one learned
    phrase.  Matching each sentence independently both loses the middle of a
    successful run and can rescue a later duplicate of a short phrase.  A
    monotonic best-window match fixes both problems: one learned phrase is
    consumed once and every grounded sentence in that winning window receives
    the same auditable evidence.
    """
    audio = (
        experience_policy.get("audio", {})
        if isinstance(experience_policy, dict) else {}
    )
    positive = audio.get("positive", {}) if isinstance(audio, dict) else {}
    negative = audio.get("negative", {}) if isinstance(audio, dict) else {}
    positive_values = _experience_values(
        (positive or {}).get("phrases") if isinstance(positive, dict) else []
    )
    negative_values = _experience_values(
        (negative or {}).get("phrases") if isinstance(negative, dict) else []
    )
    if isinstance(negative, dict):
        negative_values.extend(
            value for value in _experience_values(negative.get("terms"))
            if value not in negative_values
        )
    normalized_sentences = [
        re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", str(item.get("text") or "")).lower()
        for item in sentences
    ]
    evidence_by_index: dict[int, dict[str, Any]] = {}
    occupied: set[int] = set()
    # Short, specific phrases go first so a later long reference cannot steal
    # their strongest occurrence. Long phrases still span several sentences.
    for phrase in sorted(positive_values, key=len):
        best: tuple[float, int, int, str] | None = None
        for start in range(len(normalized_sentences)):
            joined = ""
            for end in range(start, min(len(normalized_sentences), start + 10)):
                joined += normalized_sentences[end]
                if not joined:
                    continue
                score = difflib.SequenceMatcher(None, joined, phrase).ratio()
                candidate = (score, start, end + 1, joined)
                if best is None or candidate[0] > best[0]:
                    best = candidate
                # Once the window is much longer than the learned phrase,
                # adding more speech can only dilute this occurrence.
                if len(joined) > max(len(phrase) * 2, len(phrase) + 40):
                    break
        if best is None:
            continue
        score, start, end, joined = best
        negative_score, negative_match = _experience_similarity(joined, negative_values)
        if score < 0.72 or score < negative_score + 0.12 or negative_score >= 0.78:
            continue
        window_indexes = set(range(start, end))
        # Different learned phrases may legitimately touch, but they must not
        # overwrite stronger evidence already assigned to the same sentence.
        for index in sorted(window_indexes):
            previous = evidence_by_index.get(index, {})
            if float(previous.get("positive_similarity") or 0.0) > score:
                continue
            evidence_by_index[index] = {
                "used": True,
                "rescue": True,
                "positive_similarity": round(score, 4),
                "negative_similarity": round(negative_score, 4),
                "positive_match": phrase,
                "negative_match": negative_match,
                "window_start_index": start,
                "window_end_index": end,
                "source": "paired_reference_experience_window",
            }
        occupied.update(window_indexes)
    return evidence_by_index


# Semantic segmentation is the production default. Qwen chooses only semantic
# word boundaries; _sentences_from_breaks keeps every word and snaps sentence
# starts/ends to the original ASR timestamps. Set ASR_SEMANTIC_SEGMENT=0 to opt out.
ASR_SEMANTIC_SEGMENT = _env_flag("ASR_SEMANTIC_SEGMENT", default=True)
ASR_SEMANTIC_STRICT = _env_flag("ASR_SEMANTIC_STRICT", default=True)
try:
    ASR_BREAK_BEFORE_PHRASES = json.loads(os.environ.get("ASR_BREAK_BEFORE_PHRASES", "[]"))
    ASR_BREAK_AFTER_PHRASES = json.loads(os.environ.get("ASR_BREAK_AFTER_PHRASES", "[]"))
    ASR_PROTECTED_PHRASES = json.loads(os.environ.get("ASR_PROTECTED_PHRASES", "[]"))
except json.JSONDecodeError:
    ASR_BREAK_BEFORE_PHRASES, ASR_BREAK_AFTER_PHRASES, ASR_PROTECTED_PHRASES = [], [], []
MIN_KEEP_MS = int(os.environ.get("ASR_MIN_KEEP_MS", "1000"))
AUDIO_SUFFIXES = {".mp3", ".aac", ".wav", ".m4a"}
MODEL_REQUIRED_FILES = {"model.bin", "config.json", "tokenizer.json"}
WORD_CACHE_VERSION = 2
WORD_CACHE_NAME = "_step3_whisperx_words.json"

FILTER_PATTERNS = (
    (
        re.compile(r"^(?:感谢大家|小爱心|可以吗|没什么|是不是|不好拆的)+$"),
        "直播互动或口头填充",
    ),
)

_PRICE_NUMBER = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万]+)"
_PRICE_AMOUNT = rf"{_PRICE_NUMBER}(?:多|来)?"
_PRICE_NO_UNIT_AMOUNT = r"(?:\d{2,5}|[零〇一二两三四五六七八九十百千万]*[十百千万][零〇一二两三四五六七八九十百千万]*(?:多|来)?)"
_PRICE_NUMBER_BOUNDARY = r"(?![\d零〇一二两三四五六七八九十百千万]|套|件|单|个|斤|场)"
_PRICE_FACT_RE = re.compile(
    rf"(?:原价|现价|到手(?:价)?|售价|价格|开价|开个|本来开|只要|不到|不超|便宜)?"
    rf"{_PRICE_AMOUNT}(?:元|块钱|折|块(?!戴|穿|拿|放|用|看|搭|来|去))|"
    rf"(?:原价|现价|到手(?:价)?|售价|价格|开价|开个|本来开|之前开(?:的)?|开(?:的|到)?|"
    rf"改(?:个|到)?|成本)\D{{0,5}}{_PRICE_NO_UNIT_AMOUNT}{_PRICE_NUMBER_BOUNDARY}|"
    rf"卖(?:到|了)?\D{{0,3}}{_PRICE_NO_UNIT_AMOUNT}{_PRICE_NUMBER_BOUNDARY}|"
    rf"{_PRICE_NO_UNIT_AMOUNT}\D{{0,3}}(?:给他们|给大家|改掉)|"
    rf"(?:衣服|上衣|外套|裙子|连衣裙|裤子|套装)\D{{0,2}}{_PRICE_NO_UNIT_AMOUNT}{_PRICE_NUMBER_BOUNDARY}|"
    rf"{_PRICE_NO_UNIT_AMOUNT}(?:这个|这件|这款)?(?:衣服|上衣|外套|裙子|连衣裙|裤子|套装)"
)
_BARE_PRICE_RE = re.compile(r"^(?:这个|是|就|才|大概|差不多)?\d{3,5}(?:的)?(?:吗|吧|是不是)?$")
_PURE_CTA_RE = re.compile(
    r"^(?:来|去|赶紧|马上|直接|现在|姐妹们?|宝宝们?|家人们?)*"
    r"(?:上车|上链接|拍下|下单|立即购买|点击购买|去拍|拍它|点链接|看链接|加购|抢购)+"
    r"(?:吧|啊|呀|哈|哦|啦|了|可以吗|好不好)*$"
)
_NEGATIVE_STOCK_RE = re.compile(
    r"(?:全都?没了|全没了|没码就没码了|没码了?|没货了?|已经?卖完了?|卖完了?|"
    r"缺货了?|断码了?|不补货了?)"
)
_NEGATIVE_STOCK_CLAUSE_RE = re.compile(
    r"(?:衣服|上衣|外套|裙子|连衣裙|裤子|套装|这件|这款|这个尺码)?"
    r"(?:全都?没了|全没了|没码就没码了|没码了?|没货了?|已经?卖完了?|卖完了?|"
    r"缺货了?|断码了?|不补货了?)"
)
_SHORT_PRODUCT_PRAISE_RE = re.compile(
    r"^(?:(?:这件|这款|这个|它)?(?:真的?|也|太|好|很)*)"
    r"(?:漂亮|好看|高级|有质感|显气质)"
    r"(?:是吧|对吧|吧|啊|呀|呢|哦|哈)?$"
)
_ENGLISH_PRODUCT_PRAISE_RE = re.compile(
    r"^(?:这件|这款|这个|它|塞|哇塞|真的是|真的|很|太|好|so)*"
    r"(?:beautiful|nice|goodlooking)"
    r"(?:(?:真的是|真的|很|太|好|so)*(?:beautiful|nice|goodlooking))*"
    r"(?:是吧|对吧|吧|啊|呀|呢|哦|哈)?$",
    re.IGNORECASE,
)
_MEASUREMENT_HOMOPHONE_RE = re.compile(
    r"^(?:这)?一场是[零〇一二两三四五六七八九十百\d]{2,6}"
    r"(?:到[零〇一二两三四五六七八九十百\d]{2,6})?(?:的|吗|对吗|是不是|对哇)?"
)
_QUALITY_CHANNEL_RE = re.compile(
    r"(?:纯手工|手工做|手工工艺|(?:不做|不是|没有|拒绝)?A[、,，/]?B货|"
    r"唯一正版渠道|正版渠道|正品渠道|原版渠道)"
)
_COMMERCE_ACTION_RE = re.compile(
    r"(?:改价|改个价|改一下价格|现场改|随便改个|挂车|上车|上链接|"
    r"[一二三四五六七八九十\d]+号链接|[一二三四五六七八九十\d]+张上+)"
)
_DANGLING_DETAIL_RE = re.compile(r"(?:细节|工艺|面料|材质|版型|做工)$")
_LONG_FILLER_SIGNALS = (
    "我都说了", "直播这一场", "休息", "看见了吗", "你知道吗", "知道吧",
    "感谢大家", "不讲废话", "今天直播", "我要休息",
)
_ADDRESS_OR_LOGISTICS_RE = re.compile(
    r"(?:地址|定位|导航|路线|发货地|从哪发货|仓库|中检仓|物流园|产业园|园区|"
    r"档口|市场|基地|工厂店|直播基地|"
    r"(?:北京|上海|广州|深圳|杭州|东莞|义乌|南沙|十三行|四季青|白马)"
    r"(?:市|区|县|镇|路|街|市场|园区|档口|仓|港)?|"
    r"[\u4e00-\u9fff]{2,8}(?:省|市|区|县|镇|乡|村|路|街|巷|园区|市场|档口)|"
    r"\d+(?:号|栋|楼|室))"
)
_LIVE_SCHEDULE_RE = re.compile(
    r"(?:我(?:的)?|我们(?:的)?)?"
    r"(?:下一场|下场|下次|下一次|以后|之后|明天|后天|今晚|下周|这周|本周)"
    r"(?:的)?(?:直播|开播)"
    r"(?:时间)?(?:是|在|定在|安排在|改到|放在|大概在|预计在)?"
    r"(?:[零〇一二两三四五六七八九十\d]{1,4}年)?"
    r"(?:[零〇一二两三四五六七八九十\d]{1,3}月)?"
    r"(?:上旬|中旬|下旬|月初|月底|"
    r"[零〇一二两三四五六七八九十\d]{1,3}(?:日|号)|"
    r"(?:周|星期|礼拜)[一二三四五六日天1-7]|"
    r"(?:早上|上午|中午|下午|晚上|凌晨)?"
    r"[零〇一二两三四五六七八九十两\d]{1,3}(?:点|时)(?:半|"
    r"[零〇一二两三四五六七八九十\d]{1,2}分)?)?"
    r"(?:左右|前后|开|来|播|见|再见)?"
)
_PRODUCT_DETAIL_TERMS = (
    "面料", "材质", "版型", "做工", "细节", "走线", "剪裁", "刺绣", "印花",
    "领口", "袖口", "裙摆", "裤脚", "裤头", "腰头", "纽扣", "扣子", "拉链", "内里",
    "成分", "克重", "厚度", "薄款", "弹力", "透气", "柔软", "垂感", "纹理",
    "褶皱", "颜色", "色系", "尺码", "衣长", "裙长", "裤长", "胸围", "腰围", "肩宽", "袖长", "长度",
    "显瘦", "遮肉", "修身", "宽松", "上身", "试穿", "穿着", "质感",
    "这个位置", "那个位置", "这个地方", "这里", "那里", "看清楚",
    "下身", "打结", "打个结", "整套去搭", "装法", "风格", "特色", "纱", "苎麻", "蛀麻",
    "纯棉", "长绒棉", "棉麻", "亚麻", "羊毛", "天丝", "莱赛尔", "真丝", "桑蚕丝", "聚酯", "氨纶",
)
_PRODUCT_ENTITY_TERMS = (
    "衣服", "服装", "上衣", "衬衫", "T恤", "针织", "吊带", "马甲", "外套", "西装",
    "裙子", "连衣裙", "半身裙", "裤子", "短裤", "长裤", "牛仔", "套装", "商品",
    "这件", "这款", "这一件", "这一款",
)
_PRODUCT_EXPLANATION_TERMS = (
    "新品", "新款", "库存", "缺货", "没货", "货源", "供应链", "原版", "正版", "品质",
    "款式", "设计", "工艺", "适合", "好看", "漂亮", "百搭", "高级感", "涨价",
    "收到", "上新", "限量", "稀缺", "一整套", "整套去搭", "供应",
)
_QUOTE_TERMS = (
    "值得", "选择", "自信", "优雅", "经典", "态度", "审美", "品位", "气质",
    "永不过时", "经得起", "时间会", "生活", "世界", "每一秒", "变化", "潮起潮落",
    "越喜欢", "才是", "不是为了", "不需要", "看懂了", "自然知道", "成就", "热爱",
    "思维决定", "行动决定", "决定结果", "自然就知道",
)
_QUOTE_BLOCKERS = (
    "感谢", "小爱心", "公屏", "评论区", "点关注", "关注一下", "主播", "管理员",
    "在不在", "听到吗", "看得到吗", "能看到吗", "看清楚吗", "是不是", "好不好",
    "对不对", "有没有", "谁要", "要不要", "想不想", "上车", "上链接", "下单",
)

# Step 3 owns the strict content whitelist.  Step 4 may rank or further reject
# the retained material, but it must never be asked to recover interaction,
# address/logistics chatter or other filler removed here.  Pure CTA is kept as a
# temporary low-value "购买引导" candidate so later ranking can decide.
_CTA_BOUNDARY_PHRASES = ("上车", "上链接", "拍下", "下单", "立即购买", "点击购买", "去拍", "拍它")
_INLINE_PRICE_CTA_RE = re.compile(
    r"(?<!\d)\d{2,5}(?:元|块钱)?(?:上车|上链接|一号链接|二号链接|三号链接)"
)
_FILLER_SUFFIX_RE = re.compile(r"(?:不讲|不说|少说|别说)废话|(?:哎)?(?:拜拜|掰掰)$")
_CTA_FOLLOWING_TOPIC_RE = re.compile(
    r"^(?:我觉得|我认为|我想|其实|但是|不过|然后|接下来|当你|如果|这(?:个|件|款)|"
    r"面料|材质|版型|做工|细节|搭配|我们|大家|你们|世界|生活|品质|选择)"
)
_DEPENDENT_LEFT_RE = re.compile(
    r"(?:当你|如果|只要|等到|直到).{1,20}(?:了|后|时|时候|的话)?[，,]?$"
)
_DEPENDENT_RIGHT_RE = re.compile(r"^(?:都是|才是|就是|因此|所以|从而)")
_CONTEXT_CONTINUATION_MAX_GAP_MS = 1500
_CONTEXT_CONTINUATION_MAX_CHAIN_MS = 15000


def _has_price_fact(text: str) -> bool:
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    return bool(
        _PRICE_FACT_RE.search(value)
        or _BARE_PRICE_RE.fullmatch(value)
        or re.search(r"(?<!\d)\d{2,5}(?:元|块钱)?(?:上车|上链接|一号链接|二号链接|三号链接)", value)
    )


def _has_colloquial_price(text: str) -> bool:
    """Recognize spoken prices such as ``七百八`` without confusing counts."""
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    if not value or re.search(r"(?:件|单|套|个|斤|场|天)(?:$|[的是吗吧])", value):
        return False
    number = _PRICE_NO_UNIT_AMOUNT
    # ASR often embeds an unqualified price in a longer live-selling clause:
    # “来九千五的”“到手七百八吧”.  Require a price-introducing word so a
    # bare quantity such as “三套” is not promoted to a price.
    contextual_amount = re.search(
        rf"(?:来|到|是|开|卖|改|降|给|做到|看到的)"
        rf"(?:.{0,6}){number}(?:呗|吧|的|是不是|对不对)",
        value,
    )
    simple_contextual_amount = re.search(
        r"(?:来|到|是|开|卖|改|降|给|做到|看到的)"
        r"[^零〇一二两三四五六七八九十百千万\d]{0,8}"
        r"(?:\d{2,5}|[零〇一二两三四五六七八九十百千万]{2,8})"
        r"(?:呗|吧|的|是不是|对不对)",
        value,
    )
    repeated_tail = re.search(
        r"([零〇一二两三四五六七八九十百千万]*[十百千万][零〇一二两三四五六七八九十百千万]*)"
        r"(?:呗|吧)\1$",
        value,
    )
    return bool(
        repeated_tail
        or contextual_amount
        or simple_contextual_amount
        or re.search(
            rf"(?:贵|开|改|降|砍|做到|给到|到手|卖|就|才|只要|看到的)"
            rf".{{0,5}}{number}(?:呗|吧|的|是不是|对不对)?$",
            value,
        )
        or re.fullmatch(
            rf"{number}(?:呗|吧|的|是不是|对不对)?(?:{number})?",
            value,
        )
    )


def _is_address_or_logistics(text: str) -> bool:
    return bool(_ADDRESS_OR_LOGISTICS_RE.search(re.sub(r"\s+", "", str(text or ""))))


def _is_live_schedule_chatter(text: str) -> bool:
    """Reject announcements about a future/next live session.

    A scheduling notice is operational live-room chatter, even when it shares
    one ASR row with useful product narration.  The row is split before this
    predicate is applied, so the useful product prefix/suffix remains eligible.
    """
    return bool(_LIVE_SCHEDULE_RE.search(re.sub(r"\s+", "", str(text or ""))))


def _is_repetitive_filler(text: str) -> bool:
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    if len(value) < 8:
        return False
    match = re.search(r"(.{1,4})\1{2,}", value)
    return bool(match and len(match.group(0)) >= max(6, len(value) // 2))


def _is_negative_stock_chatter(text: str) -> bool:
    """Reject availability outcomes that add no sellable product detail."""
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    if not _NEGATIVE_STOCK_RE.search(value) or _has_price_fact(value):
        return False
    useful_details = tuple(
        term for term in _PRODUCT_DETAIL_TERMS
        if term not in {"尺码", "这件", "这款"}
    )
    return not any(term in value for term in useful_details)


def _is_filler_with_dangling_detail_word(text: str) -> bool:
    """Reject long live-room chatter kept only by one pasted product noun."""
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    match = _DANGLING_DETAIL_RE.search(value)
    if not match or match.start() < 10:
        return False
    prefix = value[:match.start()]
    return any(signal in prefix for signal in _LONG_FILLER_SIGNALS)


def _is_material_ratio_detail(text: str) -> bool:
    """Keep material/composition claims even when ASR renders the noun oddly."""
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    if not value:
        return False
    return bool(
        re.search(r"(?:百分之百|百分百|100%)(?:的)?[\u4e00-\u9fff]{1,12}", value)
        or re.search(r"(?:纯|全)[\u4e00-\u9fff]{1,8}(?:棉|麻|羊毛|真丝|桑蚕丝|聚酯|氨纶|面料|材质|成分)", value)
    )


def _retained_content_type(text: str) -> str | None:
    """Return the content classes Step 3 is allowed to retain."""
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    if not value:
        return None
    if (
        _is_address_or_logistics(value)
        or _is_live_schedule_chatter(value)
        or _is_repetitive_filler(value)
    ):
        return None
    if _is_negative_stock_chatter(value):
        return None
    if _is_filler_with_dangling_detail_word(value):
        return None
    # Questions that explicitly point at construction/finish or supply are
    # product demonstrations, not generic audience interaction.  They often
    # lack a noun because the camera is already on the garment.
    if re.search(r"(?:工艺|细节|面料|材质|版型|做工|供应)", value) and re.search(
        r"(?:看见|看到|看清|能看|可以看|漂亮|美)", value
    ):
        return "商品细节"
    # Clothing ASR frequently turns ``衣长`` into ``一场``. Resolve that
    # contextual measurement before considering the same digits as a price.
    if _MEASUREMENT_HOMOPHONE_RE.search(value):
        return "商品细节"
    if _has_price_fact(value) or _has_colloquial_price(value):
        return "价格"
    if _PURE_CTA_RE.fullmatch(value):
        return "购买引导"
    if _COMMERCE_ACTION_RE.search(value):
        return "购买引导"
    if _is_material_ratio_detail(value):
        return "商品细节"
    if any(term in value for term in _PRODUCT_DETAIL_TERMS):
        return "商品细节"
    if _SHORT_PRODUCT_PRAISE_RE.fullmatch(value) or _ENGLISH_PRODUCT_PRAISE_RE.fullmatch(value):
        return "商品讲解"
    if _QUALITY_CHANNEL_RE.search(value):
        return "商品讲解"
    if any(term in value for term in ("库存", "缺货", "没货", "货源", "供应链", "原版", "正版")):
        return "商品讲解"
    if (
        any(term in value for term in _PRODUCT_ENTITY_TERMS)
        and any(term in value for term in _PRODUCT_EXPLANATION_TERMS)
    ):
        return "商品讲解"
    if (
        8 <= _text_length(value) <= 60
        and any(term in value for term in _QUOTE_TERMS)
        and not any(term in value for term in _QUOTE_BLOCKERS)
    ):
        return "金句"
    return None


def _is_contextual_product_continuation(text: str) -> bool:
    """Recognize short product-demo language only when prior context anchors it.

    Live sellers often demonstrate a garment with pronouns and gestures instead
    of repeating the product noun: ``这样穿``, ``一整套去搭`` or ``好漂亮``.
    Those phrases are too ambiguous to keep on their own, but are meaningful
    continuations immediately after a concrete detail, product or price claim.
    The caller is responsible for enforcing that forward context requirement.
    """
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    if not value or _text_length(value) > 48:
        return False
    if (
        _is_address_or_logistics(value)
        or _is_negative_stock_chatter(value)
        or _is_repetitive_filler(value)
        or _is_filler_with_dangling_detail_word(value)
        or _PURE_CTA_RE.fullmatch(value)
    ):
        return False
    praise = re.search(
        r"(?:漂亮|好看|高级|有质感|显气质|很美|好美)(?:啊|呀|吧|对吧|是吧|真的?)*",
        value,
    )
    styling = any(
        term in value
        for term in (
            "搭配", "去搭", "这样搭", "这么搭", "一整套", "整套", "一套",
            "这样穿", "这么穿", "上身效果", "穿着效果", "整体效果", "这个效果",
            "就是这种感觉", "就是这个感觉", "这样子", "这么样",
        )
    )
    # Deictic live-demo language is meaningful only beside a concrete product
    # anchor.  Keep it out of the strong whitelist, but make it eligible for
    # the bidirectional context pass below.
    positional_demo = bool(re.search(
        r"(?:这个|那个|这里|那里|这个位置|那个位置|这边|下身|上身)"
        r".{0,10}(?:看清楚|看见|看到|效果|显瘦|显高|显气质|舒服|合适|可以)",
        value,
    ))
    demonstrative = bool(
        re.search(r"(?:这样|这么)(?:子)?(?:也|就|都)?(?:可以|行|好看|漂亮)", value)
        or re.search(r"(?:可以|能)(?:这样|这么)(?:穿|搭|弄|系|放|配)?", value)
    )
    show_question = bool(re.search(
        r"(?:可以|能)?(?:看见|看到|看清).{0,10}(?:吗|没|没有|是不是)?$", value
    )) and not re.search(r"订单|公屏|评论区|供应", value)
    commerce_tail = bool(
        _COMMERCE_ACTION_RE.search(value)
        or re.fullmatch(r"(?:价格|就行了|可以吗|是不是|对不对)", value)
    )
    return bool(
        praise or styling or demonstrative or positional_demo
        or show_question or commerce_tail
    )


def _context_anchor_strength(content_type: str | None) -> int:
    return 3 if content_type in {"商品讲解", "商品细节", "价格", "购买引导"} else 0


def _bidirectional_context_anchor(
    index: int, rows: list[dict[str, Any]], *, max_sentences: int = 2,
    max_gap_ms: int = 3000,
) -> tuple[int | None, str | None]:
    """Find a nearby strong product sentence without crossing hard filler."""
    current = rows[index]
    for distance in range(1, max_sentences + 1):
        for candidate_index in (index - distance, index + distance):
            if not 0 <= candidate_index < len(rows):
                continue
            left, right = sorted((index, candidate_index))
            if any(row.get("hard_discard") for row in rows[left + 1:right]):
                continue
            candidate = rows[candidate_index]
            if _context_anchor_strength(candidate.get("content_type")) < 3:
                continue
            gap = (
                int(current["start"]) - int(candidate["end"])
                if candidate_index < index
                else int(candidate["start"]) - int(current["end"])
            )
            if 0 <= gap <= max_gap_ms:
                return candidate_index, f"sentence_{candidate_index:05d}"
    return None, None


def _has_hard_discard_signal(text: str) -> bool:
    """Return whether a clause must terminate product-continuation context."""
    value = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    return bool(
        not value
        or _is_address_or_logistics(value)
        or _is_live_schedule_chatter(value)
        or _is_negative_stock_chatter(value)
        or _is_filler_with_dangling_detail_word(value)
        or _FILLER_SUFFIX_RE.fullmatch(value)
    )


def _text_length(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def _sentence(words: list[dict[str, Any]], start_index: int, end_index: int) -> dict[str, Any]:
    selected = words[start_index:end_index]
    confidences = [
        float(word["confidence"])
        for word in selected
        if word.get("confidence") is not None
    ]
    return {
        "text": "".join(str(word["text"]) for word in selected).strip(),
        "start": int(selected[0]["start"]),
        "end": int(selected[-1]["end"]),
        "word_start": start_index,
        "word_end": end_index,
        "words": selected,
        "confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
    }


def _split_word_range(
    words: list[dict[str, Any]], start_index: int, end_index: int, max_chars: int
) -> list[dict[str, Any]]:
    """在逐词边界切长句，绝不按字符比例估算时间。"""
    result: list[dict[str, Any]] = []
    cursor = start_index
    while cursor < end_index:
        split_at = cursor
        chars = 0
        while split_at < end_index:
            word_chars = max(1, _text_length(str(words[split_at]["text"])))
            if split_at > cursor and chars + word_chars > max_chars:
                break
            chars += word_chars
            split_at += 1
        split_at = max(cursor + 1, split_at)
        result.append(_sentence(words, cursor, split_at))
        cursor = split_at
    return result


def build_sentences(
    words: list[dict[str, Any]],
    min_gap_ms: int = MIN_GAP_MS,
    min_sentence_chars: int = MIN_SENTENCE_CHARS,
    max_sentence_chars: int = MAX_SENTENCE_CHARS,
) -> list[dict[str, Any]]:
    """按真实逐词时间戳断句，并在逐词边界拆分长句、合并短句。"""
    if not words:
        return []

    ranges: list[tuple[int, int]] = []
    start_index = 0
    for index, word in enumerate(words):
        next_start = int(words[index + 1]["start"]) if index + 1 < len(words) else None
        gap = next_start - int(word["end"]) if next_start is not None else min_gap_ms
        if gap >= min_gap_ms:
            ranges.append((start_index, index + 1))
            start_index = index + 1
    if start_index < len(words):
        ranges.append((start_index, len(words)))

    sentences: list[dict[str, Any]] = []
    for range_start, range_end in ranges:
        sentences.extend(_split_word_range(words, range_start, range_end, max_sentence_chars))

    merged: list[dict[str, Any]] = []
    for sentence in sentences:
        if _text_length(sentence["text"]) < min_sentence_chars and merged:
            previous = merged[-1]
            previous["text"] += sentence["text"]
            previous["end"] = sentence["end"]
            previous["word_end"] = sentence["word_end"]
            previous["words"] = previous.get("words", []) + sentence.get("words", [])
            confidence_values = [
                float(word["confidence"])
                for word in previous["words"]
                if word.get("confidence") is not None
            ]
            previous["confidence"] = (
                round(sum(confidence_values) / len(confidence_values), 4)
                if confidence_values else None
            )
        else:
            merged.append(sentence)
    if (
        len(merged) > 1
        and _text_length(merged[0]["text"]) < min_sentence_chars
    ):
        first = merged.pop(0)
        merged[0]["text"] = first["text"] + merged[0]["text"]
        merged[0]["start"] = first["start"]
        merged[0]["word_start"] = first["word_start"]
        merged[0]["words"] = first.get("words", []) + merged[0].get("words", [])
        confidence_values = [
            float(word["confidence"])
            for word in merged[0]["words"]
            if word.get("confidence") is not None
        ]
        merged[0]["confidence"] = (
            round(sum(confidence_values) / len(confidence_values), 4)
            if confidence_values else None
        )
    return merged


def _sentences_from_breaks(
    words: list[dict[str, Any]], breaks: list[Any]
) -> list[dict[str, Any]]:
    """Build lossless sentences from half-open word indices returned by Qwen."""
    if not words or not isinstance(breaks, list):
        return []
    normalized: list[int] = []
    previous = 0
    for value in breaks:
        try:
            boundary = int(value)
        except (TypeError, ValueError):
            return []
        if boundary <= previous or boundary > len(words):
            return []
        normalized.append(boundary)
        previous = boundary
    if not normalized or normalized[-1] != len(words):
        return []
    return [
        _sentence(words, start, end)
        for start, end in zip([0, *normalized[:-1]], normalized)
    ]


def _semantic_sentences_are_valid(sentences: list[dict[str, Any]]) -> bool:
    """Reject model boundaries that would immediately create discard fragments."""
    return bool(sentences) and all(
        (
            (
                int(item.get("end", 0)) - int(item.get("start", 0)) >= MIN_KEEP_MS
                and _text_length(str(item.get("text", ""))) >= MIN_SENTENCE_CHARS
            )
            or bool(
                _FILLER_SUFFIX_RE.fullmatch(
                    re.sub(r"[\s，。！？；：、,.!?;:]", "", str(item.get("text", "")))
                )
            )
        )
        for item in sentences
    )


def _normalize_model_word_breaks(words: list[dict[str, Any]], breaks: Any) -> list[int]:
    """Salvage valid monotonic Qwen boundaries and guarantee full coverage."""
    if not words or not isinstance(breaks, list):
        return []
    result: list[int] = []
    previous = 0
    for value in breaks:
        try:
            boundary = int(value)
        except (TypeError, ValueError):
            continue
        if boundary <= previous or boundary <= 0 or boundary > len(words):
            continue
        result.append(boundary)
        previous = boundary
    if not result or result[-1] != len(words):
        result.append(len(words))
    return result


def _repair_short_semantic_sentences(
    words: list[dict[str, Any]], sentences: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge only invalid short fragments while retaining other Qwen cuts."""
    if not words or not sentences:
        return sentences, []
    breaks = [int(item.get("word_end", 0) or 0) for item in sentences]
    repairs: list[dict[str, Any]] = []
    while len(breaks) > 1:
        current = _sentences_from_breaks(words, breaks)
        invalid_index = next(
            (
                index
                for index, item in enumerate(current)
                if int(item.get("end", 0)) - int(item.get("start", 0)) < MIN_KEEP_MS
                or _text_length(str(item.get("text", ""))) < MIN_SENTENCE_CHARS
            ),
            None,
        )
        if invalid_index is None:
            return current, repairs
        item = current[invalid_index]
        if invalid_index == 0:
            removed_boundary_index = 0
            direction = "next"
        elif invalid_index == len(current) - 1:
            removed_boundary_index = invalid_index - 1
            direction = "previous"
        else:
            previous_gap = max(
                0,
                int(item.get("start", 0)) - int(current[invalid_index - 1].get("end", 0)),
            )
            next_gap = max(
                0,
                int(current[invalid_index + 1].get("start", 0)) - int(item.get("end", 0)),
            )
            if previous_gap <= next_gap:
                removed_boundary_index = invalid_index - 1
                direction = "previous"
            else:
                removed_boundary_index = invalid_index
                direction = "next"
        removed = breaks.pop(removed_boundary_index)
        repairs.append({
            "text": str(item.get("text", "")),
            "start_ms": int(item.get("start", 0)),
            "end_ms": int(item.get("end", 0)),
            "removed_word_boundary": removed,
            "merged_into": direction,
        })
    repaired = _sentences_from_breaks(words, breaks)
    return repaired, repairs


def _repair_mixed_semantic_sentences(
    words: list[dict[str, Any]], sentences: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split mixed CTA/content rows and merge dependent clause fragments.

    The model still chooses semantic boundaries, but two deterministic repairs
    protect editability across different materials:

    * a short price/CTA clause followed by a new opinion or product topic gets
      its own real word-timestamp boundary;
    * a dependent clause such as ``当你看懂了`` stays attached to the clause
      that completes its meaning.
    """
    if not words or not sentences:
        return sentences, []
    boundaries = {
        int(item.get("word_end", 0) or 0)
        for item in sentences
        if int(item.get("word_end", 0) or 0) > 0
    }
    boundaries.add(len(words))
    inserted: set[int] = set()
    repairs: list[dict[str, Any]] = []

    # A model boundary may land inside a protected CTA (for example
    # ``260上 | 车我觉得...``).  Remove that boundary before looking for the
    # real split after the complete CTA.
    word_texts = [str(word.get("text") or "") for word in words]
    for boundary in sorted(boundaries):
        if boundary <= 0 or boundary >= len(words):
            continue
        left = "".join(word_texts[max(0, boundary - 3):boundary])
        right = "".join(word_texts[boundary:min(len(words), boundary + 3)])
        protected = next(
            (
                phrase
                for phrase in _CTA_BOUNDARY_PHRASES
                for split in range(1, len(phrase))
                if left.endswith(phrase[:split]) and right.startswith(phrase[split:])
            ),
            None,
        )
        if protected:
            boundaries.discard(boundary)
            repairs.append({
                "action": "merge_split_cta",
                "phrase": protected,
                "word_boundary": boundary,
            })
            continue
        complete_cta = next(
            (phrase for phrase in _CTA_BOUNDARY_PHRASES if right.startswith(phrase)),
            None,
        )
        if complete_cta and re.search(r"\d{2,5}$", left):
            boundaries.discard(boundary)
            repairs.append({
                "action": "merge_price_with_following_cta",
                "phrase": complete_cta,
                "word_boundary": boundary,
            })

    # Split known filler endings before dependent-clause repair, otherwise a
    # valid quote can be merged with “拜拜” and fail the minimum-duration gate.
    joined_words = "".join(word_texts)
    offsets = [0]
    for value in word_texts:
        offsets.append(offsets[-1] + len(value))
    for match in re.finditer(r"(?:不讲|不说|少说|别说)废话|(?:哎)?(?:拜拜|掰掰)", joined_words):
        boundary = next(
            (index for index, offset in enumerate(offsets) if offset >= match.start()),
            len(words),
        )
        if 0 < boundary < len(words):
            boundaries.add(boundary)
            repairs.append({
                "action": "split_before_filler_suffix",
                "word_boundary": boundary,
                "filler": match.group(0),
            })

    working_sentences = _sentences_from_breaks(words, sorted(boundaries)) or sentences

    for sentence in working_sentences:
        word_start = max(0, int(sentence.get("word_start", 0) or 0))
        word_end = min(len(words), int(sentence.get("word_end", 0) or 0))
        if word_end <= word_start:
            continue
        values = [str(word.get("text", "")) for word in words[word_start:word_end]]
        joined = "".join(values)
        offsets = [0]
        for value in values:
            offsets.append(offsets[-1] + len(value))
        for phrase in _CTA_BOUNDARY_PHRASES:
            position = joined.find(phrase)
            if position < 0:
                continue
            phrase_end = position + len(phrase)
            local_boundary = next(
                (index for index, offset in enumerate(offsets) if offset >= phrase_end),
                len(values),
            )
            boundary = word_start + local_boundary
            if not (word_start < boundary < word_end):
                continue
            tail_text = "".join(str(word.get("text", "")) for word in words[boundary:word_end]).lstrip("，。！？,.!? ")
            tail_duration = int(words[word_end - 1]["end"]) - int(words[boundary]["start"])
            independent_tail = bool(
                _CTA_FOLLOWING_TOPIC_RE.search(tail_text)
                or (
                    _text_length(tail_text) >= 12
                    and any(token in tail_text for token in ("觉得", "认为", "自然", "值得", "变化", "品质", "选择"))
                )
            )
            if tail_duration < MIN_KEEP_MS or not independent_tail:
                continue
            boundaries.add(boundary)
            inserted.add(boundary)
            repairs.append({
                "action": "split_after_cta",
                "phrase": phrase,
                "word_boundary": boundary,
                "tail_text": tail_text,
            })

    repaired = _sentences_from_breaks(words, sorted(boundaries))
    if not repaired:
        return sentences, repairs
    removable: set[int] = set()
    for left, right in zip(repaired, repaired[1:]):
        boundary = int(left.get("word_end", 0) or 0)
        if boundary in inserted:
            continue
        left_text = str(left.get("text", "")).rstrip()
        right_text = str(right.get("text", "")).lstrip()
        combined_duration = int(right.get("end", 0)) - int(left.get("start", 0))
        if (
            (
                _DEPENDENT_LEFT_RE.search(left_text)
                or _DEPENDENT_RIGHT_RE.search(right_text)
            )
            # A connector such as “所以” does not make an address, logistics
            # aside or other hard filler part of the preceding product demo.
            # Keep the model boundary so the valid left clause survives.
            and not _has_hard_discard_signal(right_text)
            and combined_duration <= max(SEMANTIC_MAX_SENTENCE_MS, 8_000)
        ):
            removable.add(boundary)
            repairs.append({
                "action": "merge_dependent_clause",
                "word_boundary": boundary,
                "left_text": left_text,
                "right_text": right_text,
            })
    if removable:
        repaired = _sentences_from_breaks(
            words, sorted(boundary for boundary in boundaries if boundary not in removable)
        )
        boundaries.difference_update(removable)

    # The filler split above can expose a meaningful sub-second completion
    # such as ``你自然就知道 | 哎拜拜``. Merge only the meaningful fragment
    # back into its preceding clause; keep the filler as its own discard row.
    post_split = repaired or sentences
    completion_boundaries: set[int] = set()
    for index, item in enumerate(post_split):
        duration = int(item.get("end", 0)) - int(item.get("start", 0))
        compact = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(item.get("text", "")))
        if duration >= MIN_KEEP_MS or _FILLER_SUFFIX_RE.fullmatch(compact):
            continue
        boundary = (
            int(post_split[index - 1].get("word_end", 0) or 0)
            if index > 0
            else int(item.get("word_end", 0) or 0)
        )
        if 0 < boundary < len(words):
            completion_boundaries.add(boundary)
            repairs.append({
                "action": "merge_short_semantic_completion",
                "word_boundary": boundary,
                "text": compact,
            })
    if completion_boundaries:
        boundaries.difference_update(completion_boundaries)
        repaired = _sentences_from_breaks(words, sorted(boundaries))
    return repaired or sentences, repairs


def _repair_product_topic_transitions(
    words: list[dict[str, Any]], sentences: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Move a material word back to its claim and keep one product flow intact.

    Semantic models sometimes return ``这是百分之百的 | 亚麻然后这个位置能看清楚吗``.
    The first cut strands the material name.  Material plus a following detail
    demonstration is one coherent product explanation, so remove the broken
    boundary and keep it together for Step 4's long-form audio selection.
    """
    if not words or not sentences:
        return sentences, []

    word_texts = [str(word.get("text") or "") for word in words]
    joined = "".join(word_texts)
    offsets = [0]
    for value in word_texts:
        offsets.append(offsets[-1] + len(value))

    boundaries = {
        int(item.get("word_end", 0) or 0)
        for item in sentences
        if 0 < int(item.get("word_end", 0) or 0) <= len(words)
    }
    boundaries.add(len(words))
    repairs: list[dict[str, Any]] = []

    def boundary_before_char(position: int) -> int:
        for index in range(len(words)):
            if offsets[index] <= position < offsets[index + 1]:
                return index
        return len(words)

    material_terms = (
        "桑蚕丝", "莱赛尔", "长绒棉", "聚酯纤维", "羊毛", "天丝", "真丝",
        "亚麻", "棉麻", "纯棉", "棉", "氨纶", "莫代尔", "雪纺", "醋酸",
    )
    material_pattern = "|".join(sorted(map(re.escape, material_terms), key=len, reverse=True))
    claim_pattern = re.compile(
        rf"(?:百分之百的|百分百的|面料(?:是|为)?|材质(?:是|为)?|成分(?:是|为)?|"
        rf"这是|这个是|用的是)[^，。！？,.!?]{{0,10}}?(?:{material_pattern})"
        rf"(?=(?:然后|接着|接下来|再看|这个位置|这里))"
    )
    for match in claim_pattern.finditer(joined):
        connector_position = match.end()
        connector_boundary = boundary_before_char(connector_position)
        claim_start_boundary = boundary_before_char(match.start())
        removed = sorted(
            value for value in boundaries
            if claim_start_boundary < value < connector_boundary
        )
        if removed:
            boundaries.difference_update(removed)
        if removed:
            repairs.append({
                "action": "merge_material_with_product_detail",
                "word_boundary": connector_boundary,
                "claim_text": joined[match.start():match.end()],
                "next_text": joined[connector_position:connector_position + 18],
                "removed_word_boundaries": removed,
            })

    repaired = _sentences_from_breaks(words, sorted(boundaries))
    return repaired or sentences, repairs


def _repair_clothing_measurement_homophones(
    words: list[dict[str, Any]], sentences: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Repair the high-confidence ``衣长`` -> ``一场`` clothing ASR error."""
    repairs: list[dict[str, Any]] = []
    context_terms = (
        "细节", "工艺", "面料", "材质", "版型", "位置", "这里", "看清楚",
        "上衣", "裙子", "裤子", "衣服", "亚麻", "天丝", "真丝",
    )
    for index, sentence in enumerate(sentences):
        compact = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(sentence.get("text") or ""))
        if not re.match(r"^这一场是\d{2,3}的?", compact):
            continue
        neighborhood = "".join(
            str(sentences[near].get("text") or "")
            for near in range(max(0, index - 2), min(len(sentences), index + 3))
            if near != index
        )
        if not any(term in neighborhood for term in context_terms):
            continue
        start = max(0, int(sentence.get("word_start", 0) or 0))
        end = min(len(words), int(sentence.get("word_end", 0) or 0))
        for word_index in range(start, max(start, end - 2)):
            triplet = [
                re.sub(r"\W+", "", str(words[word_index + offset].get("text") or ""))
                for offset in range(3)
            ]
            if triplet != ["这", "一", "场"]:
                continue
            words[word_index + 1]["text"] = "衣"
            original_last = str(words[word_index + 2].get("text") or "")
            words[word_index + 2]["text"] = original_last.replace("场", "长")
            repairs.append({
                "action": "correct_clothing_measurement_homophone",
                "word_boundary": word_index,
                "from": "这一场",
                "to": "这衣长",
            })
            break
    if not repairs:
        return sentences, []
    boundaries = [
        int(sentence.get("word_end", 0) or 0)
        for sentence in sentences
        if int(sentence.get("word_end", 0) or 0) > 0
    ]
    rebuilt = _sentences_from_breaks(words, boundaries)
    return rebuilt or sentences, repairs


def _repair_common_fashion_homophones(
    words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Repair narrow, context-backed ASR homophones before semantic splitting."""
    repairs: list[dict[str, Any]] = []
    values = [re.sub(r"\s+", "", str(word.get("text") or "")) for word in words]

    def neighborhood(index: int, radius: int = 12) -> str:
        return "".join(values[max(0, index - radius):min(len(values), index + radius + 1)])

    for index in range(len(words)):
        if values[index] == "哑麻" and any(
            marker in neighborhood(index) for marker in ("百分之百", "百分百", "面料", "材质")
        ):
            words[index]["text"] = "亚麻"
            values[index] = "亚麻"
            repairs.append({"action": "correct_material_homophone", "word_index": index, "from": "哑麻", "to": "亚麻"})
        elif index + 1 < len(words) and values[index:index + 2] == ["哑", "麻"] and any(
            marker in neighborhood(index) for marker in ("百分之百", "百分百", "面料", "材质")
        ):
            words[index]["text"] = "亚"
            values[index] = "亚"
            repairs.append({"action": "correct_material_homophone", "word_index": index, "from": "哑麻", "to": "亚麻"})

    joined = "".join(values)
    if "每一分每一秒都是顺其变化潮起潮落" in joined:
        for index in range(len(words) - 1):
            if values[index:index + 2] == ["顺", "其"]:
                words[index]["text"], words[index + 1]["text"] = "瞬", "息"
                values[index:index + 2] = ["瞬", "息"]
                repairs.append({"action": "correct_quote_homophone", "word_index": index, "from": "顺其变化", "to": "瞬息变化"})
                break
    joined = "".join(values)
    if "我直觉是做什么的卖什么的" in joined:
        for index in range(len(words) - 1):
            if values[index:index + 2] == ["直", "觉"]:
                words[index]["text"], words[index + 1]["text"] = "直播", "间"
                values[index:index + 2] = ["直播", "间"]
                repairs.append({
                    "action": "correct_live_commerce_term",
                    "word_index": index,
                    "from": "直觉",
                    "to": "直播间",
                    "evidence": "是做什么的+卖什么的",
                })
                break

    # “挂车上链接” is a fixed live-commerce handoff. Whisper/FunASR can map
    # the final three syllables to “双眼镜/双眼睛”; require the immediately
    # preceding “挂车” context and weak evidence in the ambiguous token before
    # changing it, so ordinary mentions of glasses are untouched.
    joined = "".join(values)
    for mistaken_suffix in ("挂车双眼镜", "挂车双眼睛"):
        position = joined.find(mistaken_suffix)
        if position < 0:
            continue
        offsets = [0]
        for value in values:
            offsets.append(offsets[-1] + len(value))
        wrong_start = position + len("挂车")
        wrong_end = position + len(mistaken_suffix)
        indexes = [
            index for index in range(len(values))
            if offsets[index] < wrong_end and offsets[index + 1] > wrong_start
        ]
        confidences = [float(words[index].get("confidence", 1.0) or 0.0) for index in indexes]
        if indexes and any(confidence < 0.70 for confidence in confidences):
            replacement = "上链接"
            cursor = 0
            for index in indexes:
                length = len(values[index])
                words[index]["text"] = replacement[cursor:cursor + length]
                values[index] = words[index]["text"]
                cursor += length
            repairs.append({
                "action": "correct_live_commerce_cta_homophone",
                "word_index": indexes[0],
                "from": mistaken_suffix[len("挂车"):],
                "to": "上链接",
                "evidence": "挂车+low_confidence",
            })
        break

    # Live-commerce ASR often maps the fixed phrase “细节工艺大家一定要玩明白”
    # to the phonetically similar “细节容易大点一定要玩明白”.  Apply this only
    # when the full product-detail phrase is present and at least one of the
    # ambiguous words has weak confidence; this is a reusable context rule,
    # not a material-specific transcript replacement.
    joined = "".join(values)
    mistaken = "细节容易大点一定要玩明白"
    position = joined.find(mistaken)
    if position >= 0:
        offsets = [0]
        for value in values:
            offsets.append(offsets[-1] + len(value))
        wrong_start = position + len("细节")
        wrong_end = wrong_start + len("容易大点")
        indexes = [
            index for index in range(len(values))
            if offsets[index] < wrong_end and offsets[index + 1] > wrong_start
        ]
        confidences = [
            float(words[index].get("confidence", 1.0) or 0.0) for index in indexes
        ]
        if indexes and any(confidence < 0.85 for confidence in confidences):
            replacement = "工艺大家"
            cursor = 0
            for index in indexes:
                length = len(values[index])
                words[index]["text"] = replacement[cursor:cursor + length]
                values[index] = words[index]["text"]
                cursor += length
            repairs.append({
                "action": "correct_context_backed_fashion_phrase",
                "word_index": indexes[0],
                "from": "容易大点",
                "to": "工艺大家",
                "evidence": "细节+一定要玩明白+low_confidence",
            })
    return repairs


def _write_semantic_debug(payload: dict[str, Any]) -> None:
    work_dir = os.environ.get("LIVE_CLIP_TASK_WORK_DIR", "").strip()
    if not work_dir:
        return
    try:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        (Path(work_dir) / "step3_qwen_semantic_debug.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass


def _sentences_from_unit_breaks(
    words: list[dict[str, Any]], units: list[dict[str, Any]], breaks: list[Any]
) -> list[dict[str, Any]]:
    """Map Qwen's contiguous unit boundaries back to original word indices."""
    if not units or not isinstance(breaks, list):
        return []
    word_breaks: list[int] = []
    previous = 0
    for value in breaks:
        try:
            boundary = int(value)
        except (TypeError, ValueError):
            return []
        if boundary <= previous or boundary > len(units):
            return []
        word_breaks.append(int(units[boundary - 1]["word_end"]))
        previous = boundary
    if not breaks or int(breaks[-1]) != len(units):
        return []
    return _sentences_from_breaks(words, word_breaks)


def _normalize_semantic_unit_breaks(
    units: list[dict[str, Any]],
    breaks: list[Any],
    max_sentence_ms: int = SEMANTIC_MAX_SENTENCE_MS,
    max_sentence_chars: int = SEMANTIC_MAX_SENTENCE_CHARS,
) -> list[int]:
    """Keep Qwen boundaries but split an oversized mixed-topic sentence locally.

    The inserted boundaries are still candidate-unit boundaries and therefore
    always map back to real word timestamps. This prevents Qwen from merging a
    selling point and nearby interaction/filler into one uneditable 8-12s row.
    """
    if not units or not isinstance(breaks, list):
        return []
    normalized_model: list[int] = []
    previous = 0
    for value in breaks:
        try:
            boundary = int(value)
        except (TypeError, ValueError):
            return []
        if boundary <= previous or boundary > len(units):
            return []
        normalized_model.append(boundary)
        previous = boundary
    if not normalized_model or normalized_model[-1] != len(units):
        return []

    result: list[int] = []
    group_start = 0
    for model_end in normalized_model:
        chunk_start = group_start
        for unit_index in range(group_start, model_end):
            unit_end = unit_index + 1
            duration = int(units[unit_index]["end"]) - int(units[chunk_start]["start"])
            chars = sum(
                _text_length(str(units[index].get("text", "")))
                for index in range(chunk_start, unit_end)
            )
            if unit_index > chunk_start and (
                duration > max_sentence_ms or chars > max_sentence_chars
            ):
                result.append(unit_index)
                chunk_start = unit_index
        result.append(model_end)
        group_start = model_end
    return list(dict.fromkeys(result))


def qwen_semantic_segment(
    words: list[dict[str, Any]],
    experience_policy: dict[str, Any] | None = None,
    secondary_segments: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Ask Qwen for semantic word boundaries; text and timing remain local.

    Qwen used to receive 14-character pre-cut units and could only keep or merge
    those unit edges.  A natural phrase such as ``能看清楚吗`` could therefore
    be pre-cut as ``能看|清楚吗`` with no legal clean boundary for the model to
    choose.  Word indexes are now the primary contract, so Qwen can choose any
    real ASR word end while the legacy unit response remains a safe fallback.
    """
    if not ASR_SEMANTIC_SEGMENT or not words:
        return []
    if not os.environ.get("DASHSCOPE_API_KEY"):
        message = "Qwen语义断句已开启，但自动化子进程没有 DASHSCOPE_API_KEY"
        if ASR_SEMANTIC_STRICT:
            raise RuntimeError(message)
        print(f"警告：{message}，回退本地断句", flush=True)
        return []

    import dashscope
    from dashscope import Generation, MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model

    dashscope.api_key = os.environ["DASHSCOPE_API_KEY"]
    # Keep the old units only for parsing responses from an older compatible
    # model/cache.  They are no longer the model's legal boundary lattice.
    units = build_sentences(words, max_sentence_chars=SEMANTIC_UNIT_MAX_CHARS)
    indexed = [
        f'{index + 1}:{word.get("text", "")}[{int(word["start"])}-{int(word["end"])}]'
        for index, word in enumerate(words)
    ]
    secondary_context = ""
    if secondary_segments:
        bounded_secondary = [
            f'{int(item.get("start", 0))}-{int(item.get("end", 0))}:{item.get("text", "")}'
            for item in secondary_segments[:200]
        ]
        secondary_context = (
            "\n\n下面是独立中文识别器的带时间结果，仅用于帮助判断语义和断点。"
            "两路文字冲突时不得猜测或改字，断点应落在两路共同支持的完整语义处：\n"
            + "\n".join(bounded_secondary)
        )
    prompt = f"""你是服饰直播口播的人工剪辑断句助手。下面是连续的逐词识别结果，每个词都有唯一编号和真实时间戳。
你可以在任意完整词之后断句，返回该词的编号；不能改变文字顺序，也不能增删文字。
请把可保留内容严格分成五类并各自成句：商品讲解、商品细节、真实价格、购买引导、能独立成立的总结金句。
直播互动、寒暄、口头填充，以及城市、园区、市场、档口、仓库、发货地、定位导航等地址物流口播，都必须与有效内容切开，方便步骤3直接删除。
“好漂亮是吧”“这件真好看”等简短商品赞美可以保留；但“没码了”“没货了”“全没了”“卖完了”“断码了”等只描述无法购买结果的库存闲聊，必须在真实词边界单独切开并删除，不能和前面的赞美或后面的商品细节粘在同一句。
不能因为一大段直播闲聊末尾刚好粘着“细节、工艺、面料、版型”等一个孤立商品词，就把整段判成商品讲解；必须把孤立词切开，无法独立表达卖点时一并删除。
含明确价格的“99元上链接”可以整体保留；只有“上车”“上链接”“拍下”“下单”而没有商品信息或价格的短句暂时也要单独切开并保留为购买引导。地址后继续出现材质、版型、尺码或价格时，必须在地址结束处断开，不能把有效商品内容粘在地址句里。

硬性要求：
1. 每句至少 1000 毫秒，通常 6 到 20 个汉字；完整语义优先，原则上不超过 {SEMANTIC_MAX_SENTENCE_MS} 毫秒或 {SEMANTIC_MAX_SENTENCE_CHARS} 个汉字。
2. 绝不在多字词、数量单位或固定短语内部断开，例如“库存”“价格”“套装”“老板娘”“20个货柜”。
3. 绝不能把问句、动宾短语或固定表达拆开，例如必须保留“能看清楚吗”“看到了吗”“你知道吗”的完整性。
4. 不能把“的、了、吗、是、给、你们”等承接成分孤立在相邻句首或句尾；每句必须能独立表达完整意思。
5. 保留“只有13件库存”“一拍四件就这么简单”、价格和数量短语的完整性。

{chr(10).join(indexed)}
{secondary_context}

只返回 JSON：{{"break_word_indexes":[12,27,...,{len(words)}]}}。
break_word_indexes 是每句最后一个词的编号，必须严格递增，最后一个必须等于 {len(words)}。"""
    prompt += _experience_prompt(experience_policy or {}, "asr")
    # Boundary selection is a structured text-classification task. Use the
    # profile's text role; keep asr_refine/Omni for typo and audio correction.
    model = role_model("segment_classification", "qwen-plus")
    if _uses_multimodal_dashscope(model):
        options: dict[str, Any] = dashscope_request_options()
        if _supports_disable_thinking(model):
            options["enable_thinking"] = False
        response = MultiModalConversation.call(
            api_key=os.environ["DASHSCOPE_API_KEY"],
            model=model,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            result_format="message",
            temperature=0,
            **options,
        )
    else:
        response = Generation.call(
            api_key=os.environ["DASHSCOPE_API_KEY"],
            model=model,
            messages=[{"role": "user", "content": prompt}],
            result_format="message",
            temperature=0.1,
            **dashscope_request_options(),
        )
    raw_response = _message_text(response)
    if response.status_code != 200:
        message = f"Qwen语义断句请求失败：{getattr(response, 'message', response.status_code)}"
        _write_semantic_debug({
            "status": "request_failed",
            "model": model,
            "status_code": response.status_code,
            "message": getattr(response, "message", ""),
            "raw_response": raw_response,
        })
        if ASR_SEMANTIC_STRICT:
            raise RuntimeError(message)
        print(f"警告：{message}，回退本地断句", flush=True)
        return []
    match = re.search(r"\{[\s\S]*\}", raw_response)
    if not match:
        _write_semantic_debug({
            "status": "invalid_json",
            "model": model,
            "raw_response": raw_response,
        })
        if ASR_SEMANTIC_STRICT:
            raise RuntimeError("Qwen语义断句没有返回JSON边界；禁止静默回退本地断句")
        return []
    try:
        payload = json.loads(match.group())
    except (json.JSONDecodeError, AttributeError):
        _write_semantic_debug({
            "status": "invalid_json",
            "model": model,
            "raw_response": raw_response,
        })
        if ASR_SEMANTIC_STRICT:
            raise RuntimeError("Qwen语义断句JSON无法解析；禁止静默回退本地断句")
        return []
    word_breaks = payload.get("break_word_indexes")
    if isinstance(word_breaks, list):
        normalized_word_breaks = _normalize_model_word_breaks(words, word_breaks)
        sentences = _sentences_from_breaks(words, normalized_word_breaks)
    else:
        # Backward compatibility for older model responses and cached fixtures.
        breaks = _normalize_semantic_unit_breaks(units, payload.get("breaks"))
        sentences = _sentences_from_unit_breaks(words, units, breaks)
        normalized_word_breaks = [
            int(item.get("word_end", 0) or 0) for item in sentences
        ]
    repaired_sentences, repairs = _repair_short_semantic_sentences(words, sentences)
    if repairs:
        print(
            f"Qwen语义断句边界修复：合并 {len(repairs)} 个短碎片，保留其余语义断点",
            flush=True,
        )
        sentences = repaired_sentences
    sentences, mixed_repairs = _repair_mixed_semantic_sentences(words, sentences)
    if mixed_repairs:
        print(
            f"Qwen语义断句内容修复：调整 {len(mixed_repairs)} 个CTA/依赖从句边界",
            flush=True,
        )
    sentences, topic_repairs = _repair_product_topic_transitions(words, sentences)
    if topic_repairs:
        print(
            f"Qwen语义断句话题修复：调整 {len(topic_repairs)} 个材质/现场询问边界",
            flush=True,
        )
    _write_semantic_debug({
        "status": "accepted" if _semantic_sentences_are_valid(sentences) else "invalid_boundaries",
        "model": model,
        "raw_response": raw_response,
        "returned_break_word_indexes": word_breaks,
        "normalized_break_word_indexes": normalized_word_breaks,
        "short_fragment_repairs": repairs,
        "mixed_semantic_repairs": mixed_repairs,
        "product_topic_repairs": topic_repairs,
        "accepted_sentences": [
            {
                "text": str(item.get("text", "")),
                "start_ms": int(item.get("start", 0)),
                "end_ms": int(item.get("end", 0)),
                "word_start": int(item.get("word_start", 0)),
                "word_end": int(item.get("word_end", 0)),
            }
            for item in sentences
        ],
    })
    if not _semantic_sentences_are_valid(sentences):
        message = "Qwen语义断句边界经短碎片修复后仍无效"
        if ASR_SEMANTIC_STRICT:
            raise RuntimeError(f"{message}；禁止静默回退本地断句")
        print(f"警告：{message}，回退本地断句", flush=True)
        return []
    return sentences


def refine_semantic_boundaries(
    sentences: list[dict[str, Any]],
    words: list[dict[str, Any]],
    break_before: list[str] | None = None,
    break_after: list[str] | None = None,
    protected_phrases: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Overlay deterministic human-review phrase boundaries on model breaks."""
    if not sentences or not words:
        return sentences
    before = [str(item) for item in (break_before or ASR_BREAK_BEFORE_PHRASES) if str(item)]
    after = [str(item) for item in (break_after or ASR_BREAK_AFTER_PHRASES) if str(item)]
    protected = [str(item) for item in (protected_phrases or ASR_PROTECTED_PHRASES) if str(item)]
    if not before and not after and not protected:
        return sentences
    word_texts = [str(word.get("text") or "") for word in words]
    joined = "".join(word_texts)
    offsets = [0]
    for value in word_texts:
        offsets.append(offsets[-1] + len(value))
    boundaries = {
        int(sentence.get("word_end"))
        for sentence in sentences
        if sentence.get("word_end") is not None
    }

    def boundary_for_char(position: int, side: str) -> int:
        for index in range(len(words)):
            if offsets[index] <= position < offsets[index + 1]:
                return index if side == "before" else index + 1
        return len(words)

    for phrase in before:
        cursor = 0
        while (position := joined.find(phrase, cursor)) >= 0:
            boundaries.add(boundary_for_char(position, "before"))
            cursor = position + max(1, len(phrase))
    for phrase in after:
        cursor = 0
        while (position := joined.find(phrase, cursor)) >= 0:
            boundaries.add(boundary_for_char(position + len(phrase) - 1, "after"))
            cursor = position + max(1, len(phrase))
    # Protected phrases are the final authority: retain their outer edges but
    # remove any model-generated break that landed inside the complete claim.
    for phrase in protected:
        cursor = 0
        while (position := joined.find(phrase, cursor)) >= 0:
            start_boundary = boundary_for_char(position, "before")
            end_boundary = boundary_for_char(position + len(phrase) - 1, "after")
            boundaries = {
                value for value in boundaries
                if not (start_boundary < value < end_boundary)
            }
            if start_boundary > 0:
                boundaries.add(start_boundary)
            boundaries.add(end_boundary)
            cursor = position + max(1, len(phrase))
    valid = sorted(value for value in boundaries if 0 < value <= len(words))
    if not valid or valid[-1] != len(words):
        valid.append(len(words))
    return _sentences_from_breaks(words, valid) or sentences


def _message_text(response: Any) -> str:
    content = response.output.choices[0].message.content
    if isinstance(content, list):
        return "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return str(content)


def _uses_multimodal_dashscope(model: str) -> bool:
    """Return whether DashScope routes the model through multimodal-generation."""
    normalized = model.strip().lower()
    return bool(
        re.match(r"^qwen3\.(?:5|6|7)-(?:plus|flash)(?:-|$)", normalized)
        or "-vl-" in normalized
        or normalized.startswith(("qwen-vl-", "qwen3-vl-"))
        or "-omni-" in normalized
    )


def _supports_disable_thinking(model: str) -> bool:
    return bool(re.match(r"^qwen3\.(?:5|6|7)-(?:plus|flash)(?:-|$)", model.strip().lower()))


def _number_tokens(text: str) -> list[str]:
    return re.findall(r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿]+)", text or "")


def _safe_correction(original: str, corrected: str) -> bool:
    """Reject a text-only correction that is likely a hallucinated rewrite."""
    value = re.sub(r"\s+", "", str(corrected or ""))
    source = re.sub(r"\s+", "", str(original or ""))
    if not value or len(value) > max(8, len(source) * 2) or len(value) < max(1, len(source) // 3):
        return False
    if _number_tokens(source) != _number_tokens(value):
        return False
    return difflib.SequenceMatcher(None, source, value, autojunk=False).ratio() >= 0.35


def qwen_correct(
    sentences: list[dict[str, Any]], experience_policy: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], int]:
    """仅校正文案；句子仍绑定原逐词范围，因此时间边界不会漂移。"""
    if not sentences:
        return sentences, 0
    if not os.environ.get("DASHSCOPE_API_KEY"):
        print("警告：未设置 DASHSCOPE_API_KEY，跳过文字校正并保留本地 ASR")
        return sentences, 0

    import dashscope
    from dashscope import Generation, MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model

    dashscope.api_key = os.environ["DASHSCOPE_API_KEY"]
    def correct_batch(batch: list[dict[str, Any]]) -> int:
        original = [str(item["text"]) for item in batch]
        numbered = "\n".join(f"句{index + 1}: {text}" for index, text in enumerate(original))
        prompt = f"""你是服饰直播 ASR 文本校正专家。请只修正错别字，不增删事实、金额、型号，
保持口语风格和句子数量。常见术语包括：雕花工艺、刺绣、早秋新款、棉、面料、纹理、上架、链接、
清货、吊带、假货、正版、库存、十三件、一拍四件。

{numbered}

只返回 JSON：{{"corrected":["句1", "句2"]}}。数组长度必须与输入一致。"""
        prompt += _experience_prompt(experience_policy or {}, "asr")
        model = role_model("asr_refine", "qwen-turbo")
        if _uses_multimodal_dashscope(model):
            messages = [{"role": "user", "content": [{"text": prompt}]}]
            call_options: dict[str, Any] = dashscope_request_options()
            if _supports_disable_thinking(model):
                call_options["enable_thinking"] = False
            response = MultiModalConversation.call(
                api_key=os.environ["DASHSCOPE_API_KEY"],
                model=model,
                messages=messages,
                result_format="message",
                temperature=0.1,
                **call_options,
            )
        else:
            response = Generation.call(
                api_key=os.environ["DASHSCOPE_API_KEY"],
                model=model,
                messages=[{"role": "user", "content": prompt}],
                result_format="message",
                temperature=0.1,
                **dashscope_request_options(),
            )
        if response.status_code != 200:
            raise RuntimeError(
                f"Qwen 文本校正失败：{getattr(response, 'code', response.status_code)} "
                f"{getattr(response, 'message', '')}"
            )
        match = re.search(r"\{[\s\S]*\}", _message_text(response))
        if not match:
            values = None
        else:
            try:
                values = json.loads(match.group()).get("corrected")
            except json.JSONDecodeError:
                values = None
        if not isinstance(values, list) or len(values) != len(batch):
            if len(batch) > 1:
                middle = len(batch) // 2
                return correct_batch(batch[:middle]) + correct_batch(batch[middle:])
            print(f'  Qwen未按格式返回，保留原句："{original[0][:30]}"')
            return 0
        changed = 0
        for index, value in enumerate(values):
            corrected = to_simplified(str(value).strip())
            if not corrected:
                corrected = original[index]
            if not _safe_correction(original[index], corrected):
                corrected = original[index]
            if corrected != original[index]:
                changed += 1
            batch[index]["text"] = corrected
        return changed

    corrected_count = 0
    # Audio-grounded text is authoritative.  A later text-only model must not
    # rewrite a span that has already been listened to successfully.
    eligible = [item for item in sentences if not item.get("audio_verified")]
    for offset in range(0, len(eligible), 40):
        corrected_count += correct_batch(eligible[offset : offset + 40])
    return sentences, corrected_count


def reconcile_corrected_boundaries(sentences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove a character Qwen added to one sentence when it belongs to the next."""
    for left, right in zip(sentences, sentences[1:]):
        left_text = str(left.get("text") or "")
        right_text = str(right.get("text") or "")
        raw_left = "".join(str(word.get("text") or "") for word in left.get("words", []))
        raw_right = "".join(str(word.get("text") or "") for word in right.get("words", []))
        # Preserve common fashion terms split across the ASR sentence edge.
        # For example raw “真吊” + “带” must not be text-corrected into
        # “真吊牌” + “带”.
        for term in ("吊带", "清货", "假货", "正版", "库存"):
            for split in range(1, len(term)):
                prefix, suffix = term[:split], term[split:]
                if raw_left.endswith(prefix) and raw_right.startswith(suffix):
                    position = left_text.rfind(prefix)
                    if position >= 0:
                        left_text = left_text[:position] + prefix
                        left["text"] = left_text
                    break
        for size in range(min(4, len(left_text), len(right_text)), 0, -1):
            token = right_text[:size]
            if (
                left_text.endswith(token)
                and raw_right.startswith(token)
                and not raw_left.endswith(token)
            ):
                left["text"] = left_text[:-size]
                break
    return sentences


def _sentence_confidence(sentence: dict[str, Any]) -> float | None:
    values = []
    for word in sentence.get("words", []):
        value = word.get("confidence", word.get("probability"))
        if value is not None:
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                continue
    if values:
        return sum(values) / len(values)
    return sentence.get("confidence")


def _needs_claim_audio_verification(text: str) -> bool:
    """High ASR probability does not guarantee a commercially correct claim."""
    value = str(text or "")
    number = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万]+)"
    return bool(
        re.search(number, value)
        or any(
            token in value
            for token in (
                "上车", "上链接", "链接", "拍下", "下单", "到手",
                "衣长", "胸围", "腰围", "肩宽", "袖长", "尺码",
                "仓", "发货", "货源", "供应链", "产地",
            )
        )
    )


def _safe_audio_correction(original: str, corrected: str) -> bool:
    """Validate an audio-grounded transcript while permitting number fixes."""
    value = re.sub(r"\s+", "", str(corrected or ""))
    source = re.sub(r"\s+", "", str(original or ""))
    if not value or len(value) > max(12, len(source) * 2) or len(value) < max(1, len(source) // 3):
        return False
    # Unlike text-only correction, this pass has the actual waveform.  A
    # change from an ASR-confused "50" to the spoken "衣长56" must remain
    # possible; keep a conservative lexical-similarity floor instead.
    return difflib.SequenceMatcher(None, source, value, autojunk=False).ratio() >= 0.25


def _extract_audio_segment(audio_path: Path, start_ms: int, end_ms: int) -> bytes:
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", f"{max(0, start_ms) / 1000:.3f}",
            "-i", str(audio_path), "-t", f"{max(1, end_ms - start_ms) / 1000:.3f}",
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode or not result.stdout:
        raise RuntimeError(result.stderr.decode("utf-8", errors="ignore")[-500:])
    return result.stdout


def qwen_verify_audio(
    audio_path: Path,
    sentences: list[dict[str, Any]],
    hotwords: dict[str, Any] | None = None,
    experience_policy: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Re-listen only uncertain spans; this fixes recognition errors, not just typos."""
    if not ASR_VERIFY_AUDIO or not os.environ.get("DASHSCOPE_API_KEY"):
        return sentences, 0
    import dashscope
    from dashscope import MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model

    dashscope.api_key = os.environ["DASHSCOPE_API_KEY"]
    claim_indexes = {
        index
        for index, item in enumerate(sentences)
        if _needs_claim_audio_verification(str(item.get("text", "")))
    }
    # Include one neighbouring row because semantic ASR can split a size,
    # warehouse/source phrase and its price/link handoff across boundaries.
    expanded_claim_indexes = {
        neighbour
        for index in claim_indexes
        for neighbour in (index - 1, index, index + 1)
        if 0 <= neighbour < len(sentences)
    }
    candidates = [
        item for index, item in enumerate(sentences)
        if (
            _sentence_confidence(item) is None
            or _sentence_confidence(item) < ASR_VERIFY_THRESHOLD
            or index in expanded_claim_indexes
            or bool(item.get("secondary_asr_disagreement"))
            or bool(item.get("requires_audio_review"))
        )
        and int(item.get("end", 0)) - int(item.get("start", 0)) <= 30_000
    ][:ASR_VERIFY_MAX_SEGMENTS]
    changed = 0
    for item in candidates:
        audio = None
        last_error: Exception | None = None
        verified = False
        attempts = 0
        for attempt in range(1, ASR_VERIFY_RETRIES + 1):
            attempts = attempt
            try:
                if audio is None:
                    audio = _extract_audio_segment(
                        audio_path, int(item["start"]), int(item["end"])
                    )
                terms = _hotword_prompt(hotwords) or ""
                prompt = (
                    "只听写这段音频中的实际口播，返回纯文字，不要解释、不要补写未听到的内容。"
                    "保持原说话顺序；数字、价格、型号必须按音频原样输出。"
                    f"当前本地识别为：{item.get('text', '')}。"
                    f"独立识别器结果为：{item.get('secondary_asr_text', '')}。{terms}"
                )
                prompt += _experience_prompt(experience_policy or {}, "asr")
                response = MultiModalConversation.call(
                    model=role_model("subtitle_refine", "qwen3.5-omni-flash"),
                    messages=[{"role": "user", "content": [
                        {"audio": f"data:audio/wav;base64,{base64.b64encode(audio).decode('ascii')}"},
                        {"text": prompt},
                    ]}],
                    result_format="message",
                    temperature=0.0,
                    **dashscope_request_options(),
                )
                if response.status_code != 200:
                    raise RuntimeError(
                        f"DashScope HTTP {response.status_code}: "
                        f"{getattr(response, 'message', '')}"
                    )
                content = _message_text(response)
                content = re.sub(r"```(?:json)?|[\r\n]", "", content).strip().strip('"')
                content = to_simplified(content)
                original_text = str(item.get("text", ""))
                if not _safe_audio_correction(original_text, content):
                    raise ValueError("音频复听结果与时间段内容不一致")
                item["audio_verified"] = True
                item["verified_terms"] = True
                item["audio_verification_text"] = content
                item["audio_verification_attempts"] = attempt
                item["audio_verified_number_change"] = (
                    _number_tokens(original_text) != _number_tokens(content)
                )
                if content != item.get("text"):
                    item["audio_verification_original_text"] = original_text
                    item["text"] = content
                    changed += 1
                verified = True
                break
            except Exception as exc:
                last_error = exc
                if attempt < ASR_VERIFY_RETRIES:
                    wait_seconds = min(4.0, 1.25 * (2 ** (attempt - 1)))
                    print(
                        f"  音频复核第{attempt}次失败，{wait_seconds:.1f}秒后自动重试：{exc}",
                        flush=True,
                    )
                    time.sleep(wait_seconds)
        if not verified:
            item["audio_verification_rejected"] = True
            item["audio_verification_attempts"] = attempts
            item["audio_verification_error"] = str(last_error or "unknown")[:500]
            print(
                f"  音频复核连续{attempts}次未确认，交由自动质检剔除：{last_error}",
                flush=True,
            )
    return sentences, changed


def _spoken_link_suffix(text: str) -> str:
    """Extract only a clearly spoken numbered-link phrase from model output."""
    compact = re.sub(r"[\s，。！？；：、,.!?;:]", "", str(text or ""))
    match = re.search(r"([一二三四五六七八九十百零两0-9]+)号(?:链|连)接", compact)
    if not match:
        return ""
    number = match.group(1)
    if number.isdigit():
        digits = "零一二三四五六七八九"
        value = int(number)
        if value < 10:
            number = digits[value]
        elif value < 20:
            number = "十" + (digits[value % 10] if value % 10 else "")
    return number + "号链接"


def qwen_recover_cta_suffixes(
    audio_path: Path,
    sentences: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Recover an acoustically confirmed ``X号链接`` omitted after a price CTA."""
    from live_clip_agent.credentials import get_secret

    key = get_secret("dashscope", "DASHSCOPE_API_KEY")
    if not key:
        return sentences, 0
    import dashscope
    from dashscope import MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model

    dashscope.api_key = key
    changed = 0
    for index, item in enumerate(sentences):
        original = re.sub(r"\s+", "", str(item.get("text") or ""))
        if (
            not re.search(r"\d+(?:\.\d+)?(?:元|块钱?)?上车$", original)
            or "号链接" in original
        ):
            continue
        start = max(0, int(item.get("start", 0)) - 200)
        next_end = (
            int(sentences[index + 1].get("end", item.get("end", 0)))
            if index + 1 < len(sentences) else int(item.get("end", 0)) + 1200
        )
        end = min(next_end, int(item.get("end", 0)) + 1200)
        try:
            audio = _extract_audio_segment(audio_path, start, end)
            response = MultiModalConversation.call(
                model=role_model("subtitle_refine", "qwen3.5-omni-flash"),
                messages=[{"role": "user", "content": [
                    {"audio": f"data:audio/wav;base64,{base64.b64encode(audio).decode('ascii')}"},
                    {"text": (
                        "只判断价格口播后是否紧接着说了‘几号链接’。"
                        "若听到，只返回原话中的‘X号链接’；没听到只返回‘无’。"
                        "禁止根据直播场景猜测或补写。"
                    )},
                ]}],
                result_format="message",
                temperature=0.0,
                **dashscope_request_options(),
            )
            if response.status_code != 200:
                continue
            suffix = _spoken_link_suffix(_message_text(response))
        except Exception:
            continue
        if not suffix:
            continue
        item["audio_verification_original_text"] = original
        item["text"] = original + suffix
        item["audio_verified_cta_suffix"] = suffix
        changed += 1
    return sentences, changed


def analyze_sentences(
    sentences: list[dict[str, Any]], min_keep_ms: int = MIN_KEEP_MS,
    experience_policy: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """返回逐句分析和供步骤4直接消费的保留句列表。"""
    analysis: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    expanded_sentences: list[dict[str, Any]] = []
    for sentence in sentences:
        words = list(sentence.get("words") or [])
        compact_words = [
            {
                **word,
                "text": str(word.get("text") or ""),
                "start": int(word.get("start", word.get("start_ms", 0))),
                "end": int(word.get("end", word.get("end_ms", 0))),
            }
            for word in words
            if str(word.get("text") or "").strip()
        ]
        normalized_word_texts = [
            re.sub(r"[\s，。！？；：、,.!?;:]", "", word["text"])
            for word in compact_words
        ]
        joined = "".join(normalized_word_texts)
        match = _NEGATIVE_STOCK_CLAUSE_RE.search(joined) if compact_words else None
        split_index = None
        if match and match.start() > 0:
            offsets = [0]
            for value in normalized_word_texts:
                offsets.append(offsets[-1] + len(value))
            split_index = next(
                (index for index in range(1, len(offsets)) if offsets[index] >= match.start()),
                None,
            )
        if split_index is None and compact_words and isinstance(experience_policy, dict):
            # Semantic segmentation can merge a learned keep phrase with a
            # long filler prefix.  Split at the phrase boundary so the
            # positive speech reaches the candidate pool instead of being
            # rejected as one mixed sentence.
            audio_policy = experience_policy.get("audio")
            positive_policy = audio_policy.get("positive") if isinstance(audio_policy, dict) else None
            learned_phrases = _experience_values(
                positive_policy.get("phrases") if isinstance(positive_policy, dict) else []
            )
            phrase_match = None
            for phrase in sorted(learned_phrases, key=len, reverse=True):
                position = joined.find(phrase)
                if position > 0 and (phrase_match is None or len(phrase) > len(phrase_match[0])):
                    phrase_match = (phrase, position)
            if phrase_match is not None:
                _, cut_at = phrase_match
                prefix = joined[:cut_at]
                if _retained_content_type(prefix) is None and len(prefix) >= 4:
                    offsets = [0]
                    for value in normalized_word_texts:
                        offsets.append(offsets[-1] + len(value))
                    split_index = next(
                        (index for index in range(1, len(offsets)) if offsets[index] >= cut_at),
                        None,
                    )
        if split_index is None and compact_words:
            # Real 154 reference: discard "今天直播…休息大半个月", but
            # retain its source-contiguous product lead-in "看见了吗细节".
            # Only split when a long known filler prefix precedes a concrete
            # detail anchor; an isolated dangling word remains rejected.
            product_tail = re.search(
                r"(?:看见了吗|看到了吗|看到吗|能看到吗|能看见吗|看清楚吗)"
                r"(?=.{0,8}(?:细节|工艺|面料|材质|版型|做工))",
                joined,
            )
            if (
                product_tail
                and product_tail.start() > 0
                and any(signal in joined[:product_tail.start()] for signal in _LONG_FILLER_SIGNALS)
            ):
                offsets = [0]
                for value in normalized_word_texts:
                    offsets.append(offsets[-1] + len(value))
                split_index = next(
                    (
                        index for index in range(1, len(offsets))
                        if offsets[index] >= product_tail.start()
                    ),
                    None,
                )
        if split_index is None and compact_words:
            filler_suffix = _FILLER_SUFFIX_RE.search(joined)
            if (
                filler_suffix
                and filler_suffix.start() > 0
                and _retained_content_type(joined[:filler_suffix.start()]) is not None
            ):
                offsets = [0]
                for value in normalized_word_texts:
                    offsets.append(offsets[-1] + len(value))
                split_index = next(
                    (index for index in range(1, len(offsets)) if offsets[index] >= filler_suffix.start()),
                    None,
                )
        if split_index is None and compact_words:
            price_cta = _INLINE_PRICE_CTA_RE.search(joined)
            if (
                price_cta
                and price_cta.start() > 0
                and (
                    _is_address_or_logistics(joined[:price_cta.start()])
                    or _retained_content_type(joined[:price_cta.start()]) is None
                )
            ):
                offsets = [0]
                for value in normalized_word_texts:
                    offsets.append(offsets[-1] + len(value))
                split_index = next(
                    (index for index in range(1, len(offsets)) if offsets[index] >= price_cta.start()),
                    None,
                )
        if split_index is None and compact_words:
            # A future/next-live announcement can be fused to useful product
            # speech in the same ASR row.  Split on either side of the notice:
            # ``下次直播在周三，看看这个位置`` keeps the suffix, while
            # ``这个版型很显瘦，下次直播周三`` keeps the prefix.
            schedule = _LIVE_SCHEDULE_RE.search(joined)
            if schedule:
                prefix = joined[:schedule.start()]
                suffix = joined[schedule.end():]
                cut_at = None
                if schedule.start() > 0 and (
                    _retained_content_type(prefix) is not None
                    or _is_contextual_product_continuation(prefix)
                ):
                    cut_at = schedule.start()
                elif schedule.end() < len(joined) and (
                    _retained_content_type(suffix) is not None
                    or _is_contextual_product_continuation(suffix)
                ):
                    cut_at = schedule.end()
                if cut_at is not None:
                    offsets = [0]
                    for value in normalized_word_texts:
                        offsets.append(offsets[-1] + len(value))
                    split_index = next(
                        (
                            index for index in range(1, len(offsets))
                            if offsets[index] >= cut_at
                        ),
                        None,
                    )
        if split_index is None and compact_words:
            # A single ASR row can combine a useful quality/channel claim
            # with an address aside, for example “南沙港……唯一正版渠道上很漂亮”.
            # Split before the quality claim so the address is discarded while
            # the product proof remains available to Step 4.
            address = _ADDRESS_OR_LOGISTICS_RE.search(joined)
            quality = _QUALITY_CHANNEL_RE.search(joined)
            if (
                address
                and quality
                and quality.start() > address.end()
            ):
                cut_at = quality.start()
                offsets = [0]
                for value in normalized_word_texts:
                    offsets.append(offsets[-1] + len(value))
                split_index = next(
                    (
                        index for index in range(1, len(offsets))
                        if offsets[index] >= cut_at
                    ),
                    None,
                )
        if split_index is None and compact_words:
            # Preserve a meaningful product-demo prefix when the same ASR row
            # later changes topic to an address or logistics aside. Backtrack
            # a transition connector so “所以在广州……” is discarded whole,
            # rather than leaving “所以在” attached to the product sentence.
            address = _ADDRESS_OR_LOGISTICS_RE.search(joined)
            if address and address.start() > 0:
                cut_at = address.start()
                # The broad Chinese place-name fallback may match a few words
                # before the actual location (for example
                # “漂亮所以在我中国街”). Prefer a transition occurring inside
                # that match, which preserves the final product adjective.
                internal_connector = re.search(
                    r"(?:所以|然后|接着|再加上|我们(?:在|从)|我(?:在|从)|在|从)",
                    address.group(0),
                )
                if internal_connector and internal_connector.start() > 0:
                    cut_at = address.start() + internal_connector.start()
                else:
                    prefix = joined[:cut_at]
                    connector = re.search(
                        r"(?:(?:所以|然后|接着|再加上|我们|我)(?:在|从)?|(?:在|从))$",
                        prefix,
                    )
                    if connector and connector.start() > 0:
                        cut_at = connector.start()
                meaningful_prefix = joined[:cut_at]
                if (
                    meaningful_prefix
                    and (
                        _retained_content_type(meaningful_prefix) is not None
                        or _is_contextual_product_continuation(meaningful_prefix)
                    )
                ):
                    offsets = [0]
                    for value in normalized_word_texts:
                        offsets.append(offsets[-1] + len(value))
                    split_index = next(
                        (
                            index for index in range(1, len(offsets))
                            if offsets[index] >= cut_at
                        ),
                        None,
                    )
        if split_index and split_index < len(compact_words):
            original_word_start = int(sentence.get("word_start", 0) or 0)
            for local_start, local_end in ((0, split_index), (split_index, len(compact_words))):
                selected_words = compact_words[local_start:local_end]
                if not selected_words:
                    continue
                piece = dict(sentence)
                piece["text"] = "".join(word["text"] for word in selected_words).strip()
                piece["start"] = selected_words[0]["start"]
                piece["end"] = selected_words[-1]["end"]
                piece["word_start"] = original_word_start + local_start
                piece["word_end"] = original_word_start + local_end
                piece["words"] = selected_words
                expanded_sentences.append(piece)
        else:
            expanded_sentences.append(sentence)

    experience_windows = _experience_window_evidence(
        expanded_sentences, experience_policy
    )
    context_active = False
    context_anchor_end: int | None = None
    previous_end: int | None = None
    for sentence_index, sentence in enumerate(expanded_sentences):
        duration = int(sentence["end"]) - int(sentence["start"])
        text = str(sentence.get("text") or "")
        content_type = _retained_content_type(text)
        experience_evidence = experience_windows.get(sentence_index) or {
            **_experience_audio_evidence(text, experience_policy),
            "rescue": False,
        }
        experience_rescued = bool(
            content_type is None and experience_evidence.get("rescue")
        )
        if experience_rescued:
            # The exact semantic role is decided again by Step 4.  At this
            # stage the paired finished edit proves only that the grounded
            # speech was useful, so use the neutral product-explanation class.
            content_type = "商品讲解"
        sentence_start = int(sentence["start"])
        sentence_end = int(sentence["end"])
        context_gap = (
            sentence_start - previous_end
            if previous_end is not None
            else _CONTEXT_CONTINUATION_MAX_GAP_MS + 1
        )
        contextual_continuation = bool(
            content_type is None
            and context_active
            and context_anchor_end is not None
            and 0 <= context_gap <= _CONTEXT_CONTINUATION_MAX_GAP_MS
            and sentence_end - context_anchor_end <= _CONTEXT_CONTINUATION_MAX_CHAIN_MS
            and _is_contextual_product_continuation(text)
        )
        if contextual_continuation:
            content_type = "商品讲解"
        reasons: list[str] = []
        compact_text = re.sub(r"[\s，。！？；：、,.!?;:]", "", text)
        short_praise = bool(
            duration >= 600 and _SHORT_PRODUCT_PRAISE_RE.fullmatch(compact_text)
        )
        short_product_proof = bool(
            duration >= 400
            and content_type in {"商品讲解", "商品细节", "价格"}
            and (
                _QUALITY_CHANNEL_RE.search(compact_text)
                or _ENGLISH_PRODUCT_PRAISE_RE.fullmatch(compact_text)
                or _MEASUREMENT_HOMOPHONE_RE.search(compact_text)
                or _has_colloquial_price(compact_text)
            )
        )
        short_contextual_continuation = bool(
            duration >= 600 and contextual_continuation
        )
        short_sentence_soft_keep_reason = ""
        if duration < min_keep_ms:
            if experience_rescued:
                short_sentence_soft_keep_reason = "experience_rescued"
            elif short_contextual_continuation:
                short_sentence_soft_keep_reason = "contextual_continuation"
            elif short_praise:
                short_sentence_soft_keep_reason = "short_praise"
            elif short_product_proof:
                short_sentence_soft_keep_reason = "short_product_proof"
        short_sentence_soft_keep = bool(short_sentence_soft_keep_reason)
        if duration < min_keep_ms and not short_sentence_soft_keep:
            reasons.append(f"时长<{min_keep_ms}ms")
        for pattern, reason in FILTER_PATTERNS:
            if pattern.search(text):
                reasons.append(reason)
        if content_type is None:
            compact = re.sub(r"[\s，。！？；：、,.!?;:]", "", text)
            if _is_address_or_logistics(compact):
                reasons.append("地址或物流信息")
            elif _is_live_schedule_chatter(compact):
                reasons.append("下次直播时间预告")
            elif _is_negative_stock_chatter(compact):
                reasons.append("无有效卖点的缺码缺货信息")
            elif _is_filler_with_dangling_detail_word(compact):
                reasons.append("直播闲聊末尾粘连孤立商品词")
            elif _PURE_CTA_RE.fullmatch(compact):
                reasons.append("无商品或价格信息的购买指令")
            else:
                reasons.append("非商品讲解、商品细节、价格、购买引导或金句")
        hard_discard = _has_hard_discard_signal(text)
        selection_state = (
            "context_keep" if contextual_continuation and not reasons
            else "keep" if not reasons
            else "discard"
        )
        item = {
            "text": sentence["text"],
            "start": sentence["start"],
            "end": sentence["end"],
            "dur_ms": duration,
            "content_type": content_type,
            "contextual_product_continuation": contextual_continuation,
            "experience_rescued": experience_rescued,
            "experience_evidence": experience_evidence,
            "short_sentence_soft_keep": short_sentence_soft_keep,
            "short_sentence_soft_keep_reason": short_sentence_soft_keep_reason,
            "selection_state": selection_state,
            "automatic_decision": (
                "pending_context_confirmation"
                if selection_state == "context_keep" else
                "confirmed" if selection_state == "keep" else "discarded"
            ),
            "context_score": 4 if contextual_continuation else _context_anchor_strength(content_type),
            "context_anchor_ids": (
                [f"sentence_{sentence_index - 1:05d}"] if contextual_continuation and sentence_index else []
            ),
            "hard_discard": hard_discard,
            "decision_reasons": (
                ["前文商品锚点内的展示延续"] if contextual_continuation
                else [f"明确内容类型:{content_type}"] if not reasons
                else list(reasons)
            ),
            "skip": bool(reasons),
            "skip_reasons": reasons,
        }
        analysis.append(item)
        if not reasons:
            if content_type in {"商品讲解", "商品细节", "价格"}:
                context_active = True
                if not contextual_continuation or context_anchor_end is None:
                    context_anchor_end = sentence_end
            elif content_type not in {"购买引导"}:
                context_active = False
                context_anchor_end = None
        else:
            # Only explicit topic barriers terminate product context. A soft
            # interaction or ambiguous demonstration may be rescued by the
            # following product sentence during the bidirectional pass.
            if hard_discard:
                context_active = False
                context_anchor_end = None
        previous_end = sentence_end

    # Second pass: a weak demonstration can be justified by either side. This
    # is deterministic and never crosses address/logistics/schedule barriers.
    for index, (sentence, item) in enumerate(zip(expanded_sentences, analysis)):
        if item["selection_state"] != "discard" or item.get("hard_discard"):
            continue
        if not _is_contextual_product_continuation(item["text"]):
            continue
        anchor_index, anchor_id = _bidirectional_context_anchor(index, analysis)
        if anchor_index is None:
            continue
        if int(item["dur_ms"]) < 600:
            continue
        item.update({
            "content_type": "商品讲解",
            "contextual_product_continuation": True,
            "selection_state": "context_keep",
            "automatic_decision": "pending_context_confirmation",
            "context_score": 4,
            "context_anchor_ids": [anchor_id],
            "decision_reasons": ["双向窗口内存在商品锚点", f"anchor={anchor_id}"],
            "skip": False,
            "skip_reasons": [],
            "short_sentence_soft_keep": int(item["dur_ms"]) < min_keep_ms,
            "short_sentence_soft_keep_reason": (
                "bidirectional_context" if int(item["dur_ms"]) < min_keep_ms else ""
            ),
        })

    for sentence, item in zip(expanded_sentences, analysis):
        if item["selection_state"] not in {"keep", "context_keep"}:
            continue
        selected.append({
            **sentence,
            "content_type": item.get("content_type"),
            "selection_state": item["selection_state"],
            "context_score": item.get("context_score", 0),
            "context_anchor_ids": list(item.get("context_anchor_ids") or []),
            "automatic_decision": (
                "pending_context_confirmation"
                if item["selection_state"] == "context_keep" else "confirmed"
            ),
            "experience_rescued": item.get("experience_rescued", False),
            "experience_evidence": item.get("experience_evidence", {}),
            "short_sentence_soft_keep": item.get("short_sentence_soft_keep", False),
            "short_sentence_soft_keep_reason": item.get("short_sentence_soft_keep_reason", ""),
        })
    return analysis, selected


def _find_audio(draft_path: Path) -> Path | None:
    preferred = draft_path / "audio.mp3"
    if preferred.is_file():
        return preferred
    return next(
        (
            path
            for path in draft_path.iterdir()
            if path.is_file()
            and path.suffix.lower() in AUDIO_SUFFIXES
            and "audio" in path.stem.lower()
        ),
        None,
    )


def _audio_fingerprint(audio_path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with audio_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    stat = audio_path.stat()
    return {
        "sha256": digest.hexdigest(),
        "size": stat.st_size,
        "model": MODEL_NAME,
    }


def _probe_audio_duration_ms(audio_path: Path) -> int | None:
    """Read the source duration so a partial transcript cannot pass as valid."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path),
            ],
            # Never let the Windows locale (often GBK) decode ffprobe output.
            # A media path or ffmpeg diagnostic may contain UTF-8 bytes; an
            # implicit locale decode can raise UnicodeDecodeError in
            # subprocess._readerthread and falsely fail the whole ASR step.
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15, check=False,
        )
        seconds = float(result.stdout.strip())
        return max(1, round(seconds * 1000))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _transcription_coverage(words: list[dict[str, Any]], duration_ms: int | None) -> float | None:
    if not words or not duration_ms:
        return None
    last_end = max(int(word.get("end", 0) or 0) for word in words)
    return max(0.0, min(1.0, last_end / duration_ms))


def _transcription_is_incomplete(words: list[dict[str, Any]], duration_ms: int | None) -> bool:
    """Treat a large unexplained tail as an ASR failure, not usable silence."""
    if not words:
        return True
    coverage = _transcription_coverage(words, duration_ms)
    return coverage is not None and duration_ms >= 10_000 and coverage < ASR_MIN_COVERAGE


def _load_word_cache(
    draft: Path, audio_path: Path
) -> tuple[list[dict[str, Any]], str, str] | None:
    cache_path = draft / WORD_CACHE_NAME
    if not cache_path.is_file():
        return None
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("cache_version") != WORD_CACHE_VERSION:
            return None
        if cached.get("audio") != _audio_fingerprint(audio_path):
            return None
        words = cached.get("words")
        if not isinstance(words, list) or not words:
            return None
        for word in words:
            if not isinstance(word, dict) or not {"text", "start", "end"}.issubset(word):
                return None
        return words, str(cached.get("language") or "zh"), str(cached.get("engine") or "whisperx")
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _save_word_cache(
    draft: Path,
    audio_path: Path,
    words: list[dict[str, Any]],
    language: str,
    engine: str,
) -> None:
    cache_path = draft / WORD_CACHE_NAME
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    payload = {
        "cache_version": WORD_CACHE_VERSION,
        "audio": _audio_fingerprint(audio_path),
        "language": language,
        "engine": engine,
        "words": words,
    }
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(cache_path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        print(f"警告：WhisperX 逐词缓存写入失败，将继续本次流程：{exc}")


def _local_model_snapshot() -> Path | None:
    """优先使用完整缓存，忽略只有 model.bin 的中断下载。"""
    roots = [Path.home() / ".cache" / "huggingface" / "hub"]
    if os.name == "nt":
        roots.append(Path(PROJECT_ROOT.anchor) / ".cache" / "huggingface" / "hub")
    candidates: list[Path] = []
    for root in roots:
        snapshots = root / "models--Systran--faster-whisper-large-v3" / "snapshots"
        if snapshots.is_dir():
            candidates.extend(
                path
                for path in snapshots.iterdir()
                if path.is_dir()
                and all((path / filename).is_file() for filename in MODEL_REQUIRED_FILES)
            )
    return max(candidates, key=lambda path: (path / "model.bin").stat().st_mtime) if candidates else None


def _hotword_prompt(hotwords: dict[str, Any] | None) -> str | None:
    values = []
    for key in ("product_names", "terms", "keywords"):
        raw = (hotwords or {}).get(key, [])
        if isinstance(raw, list):
            values.extend(
                str(item).strip()
                for item in raw
                if len(re.sub(r"\s+", "", str(item))) >= 2
            )
    if not values:
        return None
    return "服饰直播术语：" + "、".join(dict.fromkeys(values))


def _whisper_runtime() -> tuple[str, str]:
    """Choose a working runtime while keeping auto mode usable on CPU-only machines."""
    requested = ASR_DEVICE
    if requested == "cpu":
        return "cpu", "int8"
    if requested == "cuda":
        return "cuda", "float16"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", "float16"
    except (ImportError, OSError):
        pass
    return "cpu", "int8"


def _faster_whisper_words(
    audio_path: Path,
    hotwords: dict[str, Any] | None = None,
    *,
    disable_vad: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    """Python 3.14 兼容路径；输出与 WhisperX 对齐结果相同的逐词接口。"""
    from faster_whisper import WhisperModel
    from liveclip_gpu_path_fix import verify_gpu_runtime

    device, compute_type = _whisper_runtime()
    if device == "cuda":
        verify_gpu_runtime()
    print(f"加载 Faster-Whisper {MODEL_NAME}...")
    model_reference = _local_model_snapshot() or MODEL_NAME
    try:
        model = WhisperModel(str(model_reference), device=device, compute_type=compute_type)
    except Exception:
        if ASR_DEVICE != "auto" or device != "cuda":
            raise
        print("CUDA 模型初始化失败，自动回退 CPU int8")
        device, compute_type = "cpu", "int8"
        model = WhisperModel(str(model_reference), device=device, compute_type=compute_type)
    decode_options: dict[str, Any] = {
        "language": "zh",
        "beam_size": ASR_BEAM_SIZE,
        "best_of": ASR_BEST_OF,
        "temperature": ASR_TEMPERATURE,
        "word_timestamps": True,
        "vad_filter": not disable_vad,
        "condition_on_previous_text": False,
        "without_timestamps": False,
    }
    if not disable_vad:
        decode_options["vad_parameters"] = {
            "min_silence_duration_ms": ASR_VAD_MIN_SILENCE_MS,
        }
    prompt = _hotword_prompt(hotwords)
    if prompt:
        decode_options["initial_prompt"] = prompt
    segments, info = model.transcribe(str(audio_path), **decode_options)
    words: list[dict[str, Any]] = []
    for segment in segments:
        for word in segment.words or []:
            text = str(word.word or "").strip()
            if text and word.start is not None and word.end is not None:
                words.append(
                    {
                        "text": text,
                        "start": int(round(word.start * 1000)),
                        "end": int(round(word.end * 1000)),
                        "confidence": (
                            float(word.probability)
                            if getattr(word, "probability", None) is not None
                            else None
                        ),
                    }
                )
    del model
    gc.collect()
    return words, str(getattr(info, "language", "zh") or "zh")


def recover_omitted_cta_words(
    audio_path: Path,
    words: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Locally re-decode a CTA when the full ASR omitted ``X号链接``.

    Qwen first confirms that the suffix is actually audible.  Faster-Whisper
    then re-aligns the short window with that confirmed term as a hotword, so
    the recovered caption appears only when those words are spoken.
    """
    from live_clip_agent.credentials import get_secret

    key = get_secret("dashscope", "DASHSCOPE_API_KEY")
    if not key or not words:
        return words, 0
    import dashscope
    from dashscope import MultiModalConversation
    from live_clip_agent.dashscope_runtime import dashscope_request_options
    from live_clip_agent.model_runtime import role_model

    dashscope.api_key = key
    result = [dict(item) for item in words]
    changed = 0
    index = 0
    while index < len(result):
        if re.sub(r"\s+", "", str(result[index].get("text") or "")) != "车":
            index += 1
            continue
        prefix_start = max(0, index - 4)
        prefix = "".join(
            re.sub(r"\s+", "", str(item.get("text") or ""))
            for item in result[prefix_start:index + 1]
        )
        following = "".join(
            re.sub(r"\s+", "", str(item.get("text") or ""))
            for item in result[index + 1:index + 7]
        )
        if not re.search(r"\d+(?:\.\d+)?(?:元|块钱?)?上车$", prefix) or "号链接" in following:
            index += 1
            continue
        cta_start = int(result[prefix_start].get("start", 0))
        window_start = max(0, cta_start - 300)
        window_end = int(result[index].get("end", 0)) + 2600
        try:
            audio = _extract_audio_segment(audio_path, window_start, window_end)
            response = MultiModalConversation.call(
                model=role_model("subtitle_refine", "qwen3.5-omni-flash"),
                messages=[{"role": "user", "content": [
                    {"audio": f"data:audio/wav;base64,{base64.b64encode(audio).decode('ascii')}"},
                    {"text": (
                        "只判断价格口播后是否紧接着说了‘几号链接’。"
                        "若听到，只返回原话中的‘X号链接’；没听到只返回‘无’。"
                        "禁止根据直播场景猜测或补写。"
                    )},
                ]}],
                result_format="message",
                temperature=0.0,
                **dashscope_request_options(),
            )
            if response.status_code != 200:
                index += 1
                continue
            suffix = _spoken_link_suffix(_message_text(response))
            if not suffix:
                index += 1
                continue
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(audio)
            try:
                local_words, _language = _faster_whisper_words(
                    temporary,
                    {"terms": [suffix, "直播间"]},
                    disable_vad=True,
                )
            finally:
                temporary.unlink(missing_ok=True)
        except Exception:
            index += 1
            continue
        local_joined = "".join(str(item.get("text") or "") for item in local_words)
        digit_equivalents = {
            "0号链接": "零号链接", "1号链接": "一号链接", "2号链接": "二号链接",
            "3号链接": "三号链接", "4号链接": "四号链接", "5号链接": "五号链接",
            "6号链接": "六号链接", "7号链接": "七号链接", "8号链接": "八号链接",
            "9号链接": "九号链接", "10号链接": "十号链接",
        }
        normalized_local_joined = local_joined
        for numeric, chinese in digit_equivalents.items():
            normalized_local_joined = normalized_local_joined.replace(numeric, chinese)
        if suffix not in normalized_local_joined:
            index += 1
            continue
        for local in local_words:
            value = str(local.get("text") or "")
            if value in "0123456789" and f"{value}号链接" in local_joined:
                local["text"] = "零一二三四五六七八九"[int(value)]
        aligned = []
        for local in local_words:
            item = dict(local)
            item["start"] = window_start + int(local["start"])
            item["end"] = window_start + int(local["end"])
            if item["end"] <= cta_start or item["start"] >= window_end:
                continue
            item["audio_verified_local_alignment"] = True
            aligned.append(item)
        if not aligned:
            index += 1
            continue
        replace_end = max(int(item["end"]) for item in aligned)
        result = [
            item for item in result
            if int(item.get("end", 0)) <= cta_start
            or int(item.get("start", 0)) >= replace_end
        ] + aligned
        result.sort(key=lambda item: (int(item.get("start", 0)), int(item.get("end", 0))))
        changed += 1
        index = len(result)
    return result, changed


def _whisperx_torch_device() -> str:
    """Use CUDA for WhisperX Torch stages when the project CUDA wheel is available."""
    forced = os.environ.get("WHISPERX_TORCH_DEVICE", "").strip().lower()
    if forced in {"cpu", "cuda"}:
        return forced
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except (ImportError, OSError):
        return "cpu"


_SECONDARY_ASR_MODEL_INSTANCE: Any | None = None


def _secondary_sentence_segments(payload: Any) -> list[dict[str, Any]]:
    """Normalize the useful timestamped portion of a FunASR response."""
    rows = payload if isinstance(payload, list) else [payload]
    result: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        sentence_info = row.get("sentence_info")
        if isinstance(sentence_info, list):
            for sentence in sentence_info:
                if not isinstance(sentence, dict):
                    continue
                text = to_simplified(
                    str(sentence.get("text") or sentence.get("sentence") or "").strip()
                )
                start = sentence.get("start", sentence.get("start_ms"))
                end = sentence.get("end", sentence.get("end_ms"))
                if text and start is not None and end is not None and int(end) > int(start):
                    result.append({"text": text, "start": int(start), "end": int(end)})
            continue
        text = to_simplified(str(row.get("text") or "").strip())
        direct_start = row.get("start", row.get("start_ms"))
        direct_end = row.get("end", row.get("end_ms"))
        if (
            text and direct_start is not None and direct_end is not None
            and int(direct_end) > int(direct_start)
        ):
            result.append({"text": text, "start": int(direct_start), "end": int(direct_end)})
            continue
        timestamps = row.get("timestamp") or row.get("timestamps")
        if not text or not isinstance(timestamps, list) or not timestamps:
            continue
        valid_times = [
            item for item in timestamps
            if isinstance(item, (list, tuple)) and len(item) >= 2
        ]
        if not valid_times:
            continue
        start, end = int(valid_times[0][0]), int(valid_times[-1][1])
        clauses = [item for item in re.split(r"(?<=[，。！？；,.!?;])", text) if item]
        total_chars = max(1, sum(len(item) for item in clauses))
        cursor = 0
        for clause in clauses:
            clause_start = start + round((end - start) * cursor / total_chars)
            cursor += len(clause)
            clause_end = start + round((end - start) * cursor / total_chars)
            result.append({"text": clause, "start": clause_start, "end": max(clause_start + 1, clause_end)})
    return sorted(result, key=lambda item: (item["start"], item["end"]))


def run_secondary_asr(
    draft: Path, audio_path: Path, hotwords: dict[str, Any] | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run an independent Chinese ASR pass used for automatic disagreement review."""
    if ASR_SECONDARY_ENGINE in {"", "0", "off", "none", "disabled"}:
        return [], {"enabled": False, "status": "disabled"}
    cache_path = draft / "_step3_secondary_asr.json"
    fingerprint = {
        **_audio_fingerprint(audio_path),
        "secondary_engine": ASR_SECONDARY_ENGINE,
        "secondary_model": ASR_SECONDARY_MODEL,
    }
    try:
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("audio") == fingerprint and isinstance(cached.get("segments"), list):
                segments = _secondary_sentence_segments(cached["segments"])
                return segments, {
                    "enabled": True, "status": "cached", "engine": ASR_SECONDARY_ENGINE,
                    "model": ASR_SECONDARY_MODEL, "segment_count": len(segments),
                }
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError):
        pass
    if ASR_SECONDARY_ENGINE != "funasr":
        return [], {
            "enabled": True, "status": "unavailable",
            "engine": ASR_SECONDARY_ENGINE, "reason": "unsupported_secondary_engine",
        }
    try:
        from funasr import AutoModel
    except (ImportError, OSError) as exc:
        print(f"警告：FunASR 二次识别不可用，继续主 ASR：{exc}", flush=True)
        return [], {
            "enabled": True, "status": "unavailable", "engine": "funasr",
            "model": ASR_SECONDARY_MODEL, "reason": "funasr_not_installed",
        }
    global _SECONDARY_ASR_MODEL_INSTANCE
    try:
        if _SECONDARY_ASR_MODEL_INSTANCE is None:
            print(f"加载 FunASR 二次识别模型 {ASR_SECONDARY_MODEL}...", flush=True)
            _SECONDARY_ASR_MODEL_INSTANCE = AutoModel(
                model=ASR_SECONDARY_MODEL,
                vad_model="fsmn-vad",
                punc_model="ct-punc",
                device=ASR_SECONDARY_DEVICE,
            )
        prompt = _hotword_prompt(hotwords)
        raw = _SECONDARY_ASR_MODEL_INSTANCE.generate(
            input=str(audio_path),
            batch_size_s=300,
            hotword=(prompt.replace("服饰直播术语：", "") if prompt else ""),
        )
        segments = _secondary_sentence_segments(raw)
        cache_path.write_text(
            json.dumps({"audio": fingerprint, "segments": segments}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"FunASR 二次识别完成：{len(segments)} 个时间段", flush=True)
        return segments, {
            "enabled": True, "status": "completed", "engine": "funasr",
            "model": ASR_SECONDARY_MODEL, "segment_count": len(segments),
        }
    except Exception as exc:
        print(f"警告：FunASR 二次识别失败，继续主 ASR：{exc}", flush=True)
        return [], {
            "enabled": True, "status": "failed", "engine": "funasr",
            "model": ASR_SECONDARY_MODEL, "reason": f"{type(exc).__name__}: {exc}"[:500],
        }


def _whisperx_words(audio_path: Path) -> tuple[list[dict[str, Any]], str]:
    """WhisperX 3.8.x 正式路径：GPU 转写、VAD 与逐词强制对齐。"""
    from liveclip_gpu_path_fix import verify_gpu_runtime

    verify_gpu_runtime()
    import whisperx
    from whisperx.vads import Pyannote

    print(f"加载 WhisperX {MODEL_NAME}...")
    audio = whisperx.load_audio(str(audio_path))
    torch_device = _whisperx_torch_device()
    print(f"WhisperX Torch 设备：{torch_device}")
    vad_model = Pyannote(device=torch_device, vad_onset=0.5)
    model_reference = _local_model_snapshot() or MODEL_NAME
    print(f"模型来源：{model_reference}")
    model = whisperx.load_model(
        str(model_reference),
        device=torch_device,
        compute_type="float16" if torch_device == "cuda" else "int8",
        vad_model=vad_model,
        language="zh",
        local_files_only=bool(_local_model_snapshot()),
    )
    transcript = model.transcribe(audio, batch_size=4, language="zh")
    del model
    del vad_model
    gc.collect()
    if torch_device == "cuda":
        import torch
        torch.cuda.empty_cache()

    print("执行 WhisperX 逐词强制对齐...")
    align_model, metadata = whisperx.load_align_model(
        language_code="zh", device=torch_device
    )
    aligned = whisperx.align(
        transcript["segments"], align_model, metadata, audio, device=torch_device
    )
    words: list[dict[str, Any]] = []
    for segment in aligned.get("segments", []):
        for word in segment.get("words", []):
            text = str(word.get("word", "")).strip()
            start = word.get("start")
            end = word.get("end")
            if text and start is not None and end is not None:
                words.append(
                    {
                        "text": text,
                        "start": int(round(float(start) * 1000)),
                        "end": int(round(float(end) * 1000)),
                        "confidence": word.get("score"),
                    }
                )
    del align_model
    gc.collect()
    if torch_device == "cuda":
        import torch
        torch.cuda.empty_cache()
    return words, str(transcript.get("language", "zh") or "zh")


def transcribe_words(
    audio_path: Path,
    hotwords: dict[str, Any] | None = None,
    *,
    disable_vad: bool = False,
) -> tuple[list[dict[str, Any]], str, str]:
    # Pyannote VAD used by WhisperX can hang when TorchCodec cannot load the
    # system FFmpeg DLLs. Faster-Whisper provides the same word timestamp
    # contract without that runtime dependency and is the stable default.
    if ASR_ENGINE in {"whisperx", "whisper-x"}:
        words, language = _whisperx_words(audio_path)
        return words, language, "whisperx-3.8.6"
    words, language = _faster_whisper_words(audio_path, hotwords, disable_vad=disable_vad)
    return words, language, "faster-whisper-1.2.1"


def _merge_recovered_tail_words(
    words: list[dict[str, Any]],
    recovered: list[dict[str, Any]],
    offset_ms: int,
) -> list[dict[str, Any]]:
    """Append only genuinely new tail words and preserve source timestamps."""
    last_end = max((int(item.get("end", 0) or 0) for item in words), default=0)
    additions = []
    for item in recovered:
        start = int(item.get("start", 0) or 0) + offset_ms
        end = int(item.get("end", start) or start) + offset_ms
        if end <= start or end <= last_end + 100:
            continue
        additions.append({**item, "start": start, "end": end})
    return sorted([*words, *additions], key=lambda item: (int(item.get("start", 0)), int(item.get("end", 0))))


def _recover_uncovered_tail(
    audio_path: Path,
    words: list[dict[str, Any]],
    duration_ms: int | None,
    hotwords: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Re-transcribe low-coverage audio in bounded overlapping windows.

    Whisper can lock onto an intro hallucination and stop decoding even when
    later speech is clear. Independent windows reset the decoder. Rebuilding
    the whole transcript (instead of appending only the tail) also removes the
    hallucinated intro that caused the failure in the first place.
    """
    if not duration_ms or not _transcription_is_incomplete(words, duration_ms):
        return words, None, None
    window_ms = 18_000
    overlap_ms = 1_500
    windows: list[tuple[int, int]] = []
    start_ms = 0
    while start_ms < duration_ms:
        end_ms = min(duration_ms, start_ms + window_ms)
        windows.append((start_ms, end_ms))
        if end_ms >= duration_ms:
            break
        start_ms = end_ms - overlap_ms
    rebuilt: list[dict[str, Any]] = []
    best_language: str | None = None
    best_engine: str | None = None
    with tempfile.TemporaryDirectory(prefix="liveclip-asr-tail-") as temporary:
        for window_index, (window_start, window_end) in enumerate(windows):
            chunk_path = Path(temporary) / f"chunk_{window_index:03d}.wav"
            result = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-ss", f"{window_start / 1000:.3f}",
                    "-i", str(audio_path), "-t", f"{(window_end - window_start) / 1000:.3f}",
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(chunk_path),
                ],
                capture_output=True,
                check=False,
            )
            if result.returncode or not chunk_path.is_file():
                return words, None, None
            recovered, language, engine = transcribe_words(chunk_path, hotwords)
            chunk_duration = window_end - window_start
            local_coverage = _transcription_coverage(recovered, chunk_duration) or 0.0
            if not recovered or local_coverage < 0.6:
                retry, retry_language, retry_engine = transcribe_words(
                    chunk_path, hotwords, disable_vad=True
                )
                if (_transcription_coverage(retry, chunk_duration) or 0.0) > local_coverage:
                    recovered, language, engine = retry, retry_language, retry_engine
            absolute = [
                {
                    **item,
                    "start": int(item.get("start", 0) or 0) + window_start,
                    "end": int(item.get("end", 0) or 0) + window_start,
                }
                for item in recovered
                if int(item.get("end", 0) or 0) > int(item.get("start", 0) or 0)
            ]
            if window_index:
                midpoint = window_start + overlap_ms // 2
                rebuilt = [item for item in rebuilt if int(item.get("start", 0)) < midpoint]
                absolute = [item for item in absolute if int(item.get("start", 0)) >= midpoint]
            rebuilt.extend(absolute)
            best_language, best_engine = language, engine
    rebuilt.sort(key=lambda item: (int(item.get("start", 0)), int(item.get("end", 0))))
    if (_transcription_coverage(rebuilt, duration_ms) or 0.0) <= (
        _transcription_coverage(words, duration_ms) or 0.0
    ):
        return words, None, None
    return rebuilt, best_language, best_engine


def build_result(
    words: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
    language: str,
    engine: str,
    experience_policy: dict[str, Any] | None = None,
    lighthouse_windows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from live_clip_agent.reference_temporal_ranker import build_overlapping_candidates

    analysis, selection_sentences = analyze_sentences(
        sentences, experience_policy=experience_policy
    )
    temporal_candidates, temporal_training = build_overlapping_candidates(
        sentences,
        experience_policy,
        lighthouse_windows=lighthouse_windows,
    )
    return {
        "schema_version": 1,
        "language": language,
        "engine": engine,
        "words": words,
        "sentences": sentences,
        "selection_sentences": selection_sentences,
        "analysis": analysis,
        "temporal_candidates": temporal_candidates,
        "temporal_training": temporal_training,
        "lighthouse_shadow": {
            "status": "available" if lighthouse_windows else "unavailable",
            "window_count": len(lighthouse_windows or []),
            "purpose": "shadow_temporal_recall_only",
        },
    }


def _load_lighthouse_shadow_windows(draft: Path) -> list[dict[str, Any]]:
    """Load auditable Lighthouse output without making Step 3 depend on it."""
    path_value = os.environ.get("LIVE_CLIP_LIGHTHOUSE_SHADOW_JSON", "").strip()
    path = Path(path_value).expanduser() if path_value else draft / "lighthouse_shadow_scores.json"
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    values = payload.get("windows", payload.get("pred_relevant_windows", [])) if isinstance(payload, dict) else []
    result: list[dict[str, Any]] = []
    for item in values if isinstance(values, list) else []:
        if isinstance(item, dict):
            result.append(item)
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            result.append({"start": item[0], "end": item[1], "score": item[2]})
    return result[:500]


def _run_lighthouse_shadow_if_enabled(draft: Path) -> None:
    if not _env_flag("LIVE_CLIP_LIGHTHOUSE_SHADOW", default=False):
        return
    source = next(
        (
            path for path in draft.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".flv"}
            and path.name.lower() != "video_only.mp4"
        ),
        None,
    )
    if source is None:
        return
    from live_clip_agent.lighthouse_shadow import run_shadow

    result = run_shadow(source, draft / "lighthouse_shadow_scores.json")
    print(
        f"Lighthouse/Moment-DETR影子评分：{result.get('status')}"
        + (f"（{result.get('reason')}）" if result.get("reason") else ""),
        flush=True,
    )


def build_normalized_asr_source(result: dict[str, Any]) -> dict[str, Any]:
    """Keep every corrected sentence available to downstream planners.

    ``selection_sentences`` remains an advisory ranking signal for backwards
    compatibility. Step 3 must not permanently erase commercially useful
    speech merely because its conservative classifier did not assign a
    category; Step 4 owns the final editorial selection.
    """
    normalized_source = dict(result)
    normalized_source["sentences"] = list(result.get("sentences") or [])
    return normalized_source


def do_asr(draft_path: str) -> bool:
    global LAST_ASR_ERROR
    LAST_ASR_ERROR = ""
    draft = Path(draft_path).expanduser().resolve()
    if not draft.is_dir():
        print(f"草稿目录不存在：{draft}")
        return False
    audio_path = _find_audio(draft)
    if audio_path is None:
        print("未找到 audio.mp3 或其他受支持的 audio 音频文件")
        return False

    default_hf_home = Path.home() / ".cache" / "huggingface"
    os.environ.setdefault("HF_HOME", str(default_hf_home))
    try:
        hotwords_path = draft / "hotwords.json"
        hotwords = (
            json.loads(hotwords_path.read_text(encoding="utf-8"))
            if hotwords_path.is_file()
            else {}
        )
        audio_duration_ms = _probe_audio_duration_ms(audio_path)
        cached_words = _load_word_cache(draft, audio_path)
        if cached_words is not None and _transcription_is_incomplete(cached_words[0], audio_duration_ms):
            coverage = _transcription_coverage(cached_words[0], audio_duration_ms)
            print(
                f"ASR 缓存覆盖率不足 ({(coverage or 0.0):.1%} < {ASR_MIN_COVERAGE:.0%})，丢弃缓存并重新识别",
                flush=True,
            )
            cached_words = None
        if cached_words is not None:
            words, language, engine = cached_words
            print(f"复用 WhisperX 逐词缓存：{len(words)} 词，引擎 {engine}")
        else:
            words, language, engine = transcribe_words(audio_path, hotwords)
            if _transcription_is_incomplete(words, audio_duration_ms) and ASR_ENGINE not in {"whisperx", "whisper-x"}:
                initial_coverage = _transcription_coverage(words, audio_duration_ms)
                print(
                    f"ASR 覆盖率不足 ({(initial_coverage or 0.0):.1%} < {ASR_MIN_COVERAGE:.0%})，"
                    "启用无 VAD 兜底重识别",
                    flush=True,
                )
                retry_words, retry_language, retry_engine = transcribe_words(
                    audio_path, hotwords, disable_vad=True
                )
                retry_coverage = _transcription_coverage(retry_words, audio_duration_ms)
                if retry_words and (
                    not words
                    or (retry_coverage or 0.0) > (initial_coverage or 0.0)
                ):
                    words, language, engine = retry_words, retry_language, retry_engine
                    print(
                        f"无 VAD 兜底识别覆盖率: {(retry_coverage or 0.0):.1%}",
                        flush=True,
                    )
            if _transcription_is_incomplete(words, audio_duration_ms):
                recovered_words, recovered_language, recovered_engine = _recover_uncovered_tail(
                    audio_path, words, audio_duration_ms, hotwords
                )
                recovered_coverage = _transcription_coverage(recovered_words, audio_duration_ms)
                if (recovered_coverage or 0.0) > (
                    _transcription_coverage(words, audio_duration_ms) or 0.0
                ):
                    words = recovered_words
                    language = recovered_language or language
                    engine = f"{recovered_engine or engine}+tail-recovery"
                    print(
                        f"ASR 分窗独立重识别覆盖率: {(recovered_coverage or 0.0):.1%}",
                        flush=True,
                    )
            if words and not _transcription_is_incomplete(words, audio_duration_ms):
                _save_word_cache(draft, audio_path, words, language, engine)
        if not words:
            raise RuntimeError("ASR 没有生成逐词时间戳")
        if _transcription_is_incomplete(words, audio_duration_ms):
            coverage = _transcription_coverage(words, audio_duration_ms)
            raise RuntimeError(
                f"ASR 质量门禁失败：语音覆盖率 {(coverage or 0.0):.1%}，"
                f"低于 {ASR_MIN_COVERAGE:.0%}；禁止使用不完整转写生成画面、音频和字幕"
            )
        print(f"逐词识别完成：{len(words)} 词，引擎 {engine}")

        words, recovered_cta_count = recover_omitted_cta_words(audio_path, words)
        if recovered_cta_count:
            print(
                f"直播CTA局部复听：补回并重新对齐 {recovered_cta_count} 个链接口播",
                flush=True,
            )

        homophone_repairs = _repair_common_fashion_homophones(words)
        if homophone_repairs:
            print(f"服饰口播同音词复核：修正 {len(homophone_repairs)} 处高置信误识别", flush=True)

        secondary_segments, secondary_status = run_secondary_asr(
            draft, audio_path, hotwords
        )
        experience_policy = _load_experience_policy()
        sentences = qwen_semantic_segment(
            words, experience_policy, secondary_segments=secondary_segments
        )
        if sentences:
            print(f"Qwen语义断句完成：{len(sentences)}句", flush=True)
        else:
            sentences = build_sentences(words)
        asr_experience = experience_policy.get("asr", {}) if isinstance(experience_policy, dict) else {}
        subtitle_segmentation = (
            asr_experience.get("segmentation", {})
            if isinstance(asr_experience, dict)
            else {}
        )
        if not isinstance(subtitle_segmentation, dict):
            subtitle_segmentation = {}
        refined = refine_semantic_boundaries(
            sentences,
            words,
            break_before=[
                *ASR_BREAK_BEFORE_PHRASES,
                *(asr_experience.get("preferred_start_phrases") or []),
                *(subtitle_segmentation.get("break_before_phrases") or []),
            ],
            break_after=[
                *ASR_BREAK_AFTER_PHRASES,
                *(asr_experience.get("preferred_end_phrases") or []),
                *(subtitle_segmentation.get("break_after_phrases") or []),
            ],
            protected_phrases=[
                *ASR_PROTECTED_PHRASES,
                *(asr_experience.get("protected_facts") or []),
            ],
        )
        if len(refined) != len(sentences):
            print(f"人工反馈断点细化：{len(sentences)} -> {len(refined)}句", flush=True)
        sentences, topic_repairs = _repair_product_topic_transitions(words, refined)
        if topic_repairs:
            print(
                f"商品话题断点复核：调整 {len(topic_repairs)} 个材质/现场询问边界",
                flush=True,
            )
        if not sentences:
            raise RuntimeError("逐词结果无法生成句子")
        secondary_alignment = align_secondary_transcript(
            sentences,
            secondary_segments,
            disagreement_threshold=ASR_SECONDARY_DISAGREEMENT,
            engine=str(secondary_status.get("engine") or ASR_SECONDARY_ENGINE),
        )
        secondary_status.update(secondary_alignment)
        if secondary_alignment.get("disagreement_count"):
            print(
                f"双 ASR 分歧：{secondary_alignment['disagreement_count']} 句，自动进入音频复听",
                flush=True,
            )
        anomaly_count = annotate_automatic_review_signals(sentences)
        if anomaly_count:
            print(f"字幕文本异常：{anomaly_count} 句自动进入音频复听", flush=True)
        sentences, measurement_repairs = _repair_clothing_measurement_homophones(
            words, sentences
        )
        if measurement_repairs:
            print(
                f"服装量体词复核：修正 {len(measurement_repairs)} 个衣长/一场同音误识别",
                flush=True,
            )
        sentences, verified_count = qwen_verify_audio(
            audio_path, sentences, hotwords, experience_policy
        )
        sentences, corrected_count = qwen_correct(sentences, experience_policy)
        sentences = reconcile_corrected_boundaries(sentences)
        subtitle_qc = build_subtitle_qc_report(
            sentences,
            secondary_status=secondary_status,
            verify_threshold=ASR_VERIFY_THRESHOLD,
        )
        discarded_high_risk: list[dict[str, Any]] = []
        if (
            ASR_AUTO_DISCARD_HIGH_RISK
            and subtitle_qc.get("high_risk_count", 0)
        ):
            safe_sentences, discarded_high_risk, safe_duration_ms = (
                discard_unresolved_high_risk_sentences(
                    sentences,
                    subtitle_qc,
                    minimum_safe_duration_ms=ASR_AUTO_DISCARD_MIN_SAFE_MS,
                )
            )
            if discarded_high_risk:
                initial_report = subtitle_qc
                sentences = safe_sentences
                subtitle_qc = build_subtitle_qc_report(
                    sentences,
                    secondary_status=secondary_status,
                    verify_threshold=ASR_VERIFY_THRESHOLD,
                )
                subtitle_qc["automatic_resolution"] = {
                    "strategy": "discard_unresolved_high_risk_sentences",
                    "discarded_count": len(discarded_high_risk),
                    "discarded_duration_ms": sum(
                        max(0, int(item.get("end", 0)) - int(item.get("start", 0)))
                        for item in discarded_high_risk
                    ),
                    "remaining_safe_duration_ms": safe_duration_ms,
                    "initial_issue_count": initial_report.get("issue_count", 0),
                    "initial_high_risk_count": initial_report.get("high_risk_count", 0),
                    "discarded_sentences": [
                        {
                            "text": item.get("text", ""),
                            "start_ms": item.get("start", 0),
                            "end_ms": item.get("end", 0),
                        }
                        for item in discarded_high_risk
                    ],
                }
                print(
                    f"字幕自动质检：剔除 {len(discarded_high_risk)} 个无法确认的高风险片段，"
                    f"保留 {safe_duration_ms / 1000:.1f} 秒安全口播继续执行",
                    flush=True,
                )
        (draft / "subtitle_qc.json").write_text(
            json.dumps(subtitle_qc, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if ASR_SUBTITLE_QC_STRICT and subtitle_qc.get("high_risk_count", 0):
            preview = "；".join(
                f"{item.get('text', '')[:24]}({','.join(item.get('reasons') or [])})"
                for item in (subtitle_qc.get("issues") or [])[:3]
                if item.get("severity") == "high"
            )
            raise RuntimeError(
                f"字幕自动质检失败：仍有 {subtitle_qc['high_risk_count']} 个高风险识别片段；"
                f"{preview}。已写入 subtitle_qc.json，禁止生成可能错误的字幕。"
            )
        _run_lighthouse_shadow_if_enabled(draft)
        lighthouse_windows = _load_lighthouse_shadow_windows(draft)
        result = build_result(
            words, sentences, language, engine, experience_policy,
            lighthouse_windows=lighthouse_windows,
        )
        if discarded_high_risk:
            result["discarded_high_risk_sentences"] = discarded_high_risk
        result["subtitle_qc"] = {
            key: subtitle_qc.get(key)
            for key in (
                "schema_version", "passed", "issue_count", "high_risk_count",
                "verify_threshold", "secondary_asr",
            )
        }

        v2_source = build_normalized_asr_source(result)
        result_v2 = normalize_asr_result(v2_source, hotwords)
        for key in ("temporal_candidates", "temporal_training", "lighthouse_shadow"):
            result_v2[key] = result.get(key)

        (draft / "asr_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (draft / "asr_result_v2.json").write_text(
            json.dumps(result_v2, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (draft / "asr_result.txt").open("w", encoding="utf-8") as handle:
            for sentence in sentences:
                handle.write(f'{sentence["text"]} {sentence["start"]} {sentence["end"]}\n')

        kept = len(result["selection_sentences"])
        skipped = len(result["analysis"]) - kept
        short_soft_kept = sum(
            1 for item in result["analysis"]
            if item.get("short_sentence_soft_keep")
        )
        print(
            f"步骤3完成：{len(sentences)}句，Qwen校正{corrected_count}句，"
            f"音频复核{verified_count}句，步骤4保留{kept}句、过滤{skipped}句，"
            f"短句软保留{short_soft_kept}句"
        )
        print(
            f"时序候选：{len(result.get('temporal_candidates') or [])} 个；"
            f"对标轻量模型正/负样本 "
            f"{(result.get('temporal_training') or {}).get('positive_count', 0)}/"
            f"{(result.get('temporal_training') or {}).get('negative_count', 0)}；"
            f"Lighthouse影子评分 {result.get('lighthouse_shadow', {}).get('status')}",
            flush=True,
        )
        print(f"结果：{draft / 'asr_result.json'}")
        return True
    except Exception as exc:
        LAST_ASR_ERROR = str(exc)
        traceback.print_exc()
        print(f"步骤3失败：{exc}", file=sys.stderr)
        return False


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(0 if do_asr(sys.argv[1]) else 1)

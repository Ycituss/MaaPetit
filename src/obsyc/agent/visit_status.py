"""Shared visual signals for friend visits and Star Code visits."""
from __future__ import annotations

import re

from obsyc.agent.daily.runtime import OCRHit
from obsyc.agent.zh_text import normalize_zh_ocr

_VISIT_SKIP_ROI = (920, 0, 360, 180)
_VISIT_REJECTIONS = (
    (re.compile("该星球正在建设中暂时无法拜访"), "星球正在建设中"),
    (re.compile("目标星球主人.{0,40}?正忙没有回应拜访请求"), "目标星球主人正忙，没有回应拜访请求"),
    (re.compile("对方已关闭访问权限"), "对方已关闭访问权限"),
    (re.compile("联机玩家客户端版本不一致无法进行多人游戏"), "联机玩家客户端版本不一致"),
)

def visit_status_text(labels: list[tuple[str, OCRHit]]) -> str:
    # Ignore punctuation and OCR line splits in the displayed toast.
    return "".join(ch for label, _ in labels for ch in normalize_zh_ocr(label) if ch.isalnum())


def visit_rejection(text: str) -> str | None:
    normalized = normalize_zh_ocr(text)
    return next((reason for pattern, reason in _VISIT_REJECTIONS if pattern.search(normalized)), None)


def has_visit_skip_prompt(labels: list[tuple[str, OCRHit]]) -> bool:
    x, y, w, h = _VISIT_SKIP_ROI
    escape_keys = []
    skip_labels = []
    for label, hit in labels:
        cx, cy = hit.center
        if not (x <= cx < x + w and y <= cy < y + h):
            continue
        token = "".join(ch for ch in normalize_zh_ocr(label).casefold() if ch.isalnum())
        if token in {"esc跳过", "escskip"}:
            return True
        if token == "esc":
            escape_keys.append((cx, cy))
        elif token in {"跳过", "skip"}:
            skip_labels.append((cx, cy))
    return any(
        0 < sx - ex <= 140 and abs(sy - ey) <= 24
        for ex, ey in escape_keys for sx, sy in skip_labels
    )


# Additional Star Code variants are intentionally scoped to this flow. Never
# switch the recovery task to a different friend based on speculative wording.
_CODE_REJECTIONS = (
    (re.compile(r"invalidstarcoderegion", re.I), "星空码区服不匹配"),
    (re.compile(r"invalidstarcode|incorrectstarcode|starcode(?:is)?(?:invalid|expired)", re.I), "星空码无效或已过期"),
    (re.compile(r"星[空旅]码错误"), "当前星空码错误，请重新输入"),
    (re.compile(r"星[空旅]码(?:(?:已)?(?:无效|失效|过期|不存在)|不正确|不可用)|无效的星[空旅]码"), "星空码无效或已过期"),
    (re.compile(r"星球(?:正在|还在|仍在)?建设中"), "星球正在建设中"),
    (re.compile(r"(?:已关闭|未开启|未开放|关闭了)(?:外来)?(?:访问|拜访)(?:权限)?|(?:不允许|禁止)(?:他人)?(?:访问|拜访)"), "目标未开放访问"),
    (re.compile(r"(?:未|没有|未能)(?:及时)?(?:回应|响应|回复)(?:你的|您的)?(?:访问|拜访)请求|(?:访问|拜访)请求(?:已)?超时"), "拜访请求未获回应"),
    (re.compile(r"拒绝(?:了)?(?:你的|您的)?(?:拜访|访问)|(?:拜访|访问)请求(?:已)?被拒绝"), "拜访请求被拒绝"),
    (re.compile(r"(?:星球|访客|拜访|访问|联机)人数(?:已满|已达上限)|星球(?:已)?满员"), "目标星球人数已满"),
    (re.compile(r"(?:对方|星球主人|主人|玩家|好友)(?:当前|正在|正)?(?:忙碌|忙|不在线|已离线)"), "对方正忙或不在线"),
    (re.compile(r"(?:暂时|当前)?无法(?:访问|拜访)|(?:访问|拜访)失败"), "当前无法拜访"),
)


def star_visit_rejection(text: str) -> str | None:
    normalized = normalize_zh_ocr(text)
    return visit_rejection(normalized) or next(
        (reason for pattern, reason in _CODE_REJECTIONS if pattern.search(normalized)),
        None,
    )

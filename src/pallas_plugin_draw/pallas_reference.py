"""帕拉斯角色参考图与命中规则。"""

from __future__ import annotations

import base64
import re
from functools import lru_cache
from pathlib import Path

PALLAS_REFERENCE_PATH = Path(__file__).with_name("assets") / "pallas_reference.png"
PALLAS_PROMPT_PREFIX = (
    "以《明日方舟》的帕拉斯为角色主体进行二次创作，保留她的灰褐色长发、牛角、"
    "独眼遮挡发束、蓝色上衣与米诺斯祭司/战士风格服饰，不要画成真实奶牛。"
)

# 只把明确把「牛牛」或「帕拉斯」当作画面主体的请求转成角色参考，避免「画一头牛」误触发。
_PALLAS_REQUEST = re.compile(
    r"(?:画|绘制|生图|创作|生成|画出|画个|画一(?:只|个|张|幅))[^。！？!?\n]{0,24}?(?:牛牛|帕拉斯)"
)
_PALLAS_AVATAR_REQUEST = re.compile(r"(?:给|把|用|拿|将|帮)?\s*(?:牛牛|你|你自己)(?:的)?头像")


def is_pallas_character_request(text: str) -> bool:
    cleaned = str(text or "").strip()
    return bool(_PALLAS_REQUEST.search(cleaned)) and not bool(_PALLAS_AVATAR_REQUEST.search(cleaned))


@lru_cache(maxsize=1)
def pallas_reference_data_url() -> str:
    data = PALLAS_REFERENCE_PATH.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def pallas_prompt(text: str) -> str:
    if not is_pallas_character_request(text):
        return text.strip()
    body = text.strip()
    return f"{PALLAS_PROMPT_PREFIX} 用户场景要求：{body}"

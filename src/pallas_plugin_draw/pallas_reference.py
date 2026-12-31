"""帕拉斯角色参考图与命中规则。"""

from __future__ import annotations

import base64
import json
import re
from functools import lru_cache
from pathlib import Path

try:
    from pallas.api.data_packs import character_catalog, character_reference
except ImportError:
    character_catalog = tuple
    character_reference = None

PALLAS_REFERENCE_PATH = Path(__file__).with_name("assets") / "pallas_reference.png"
CHARACTER_CATALOG_PATH = Path(__file__).with_name("assets") / "character_catalog.json"
PALLAS_PROMPT_PREFIX = (
    "以《明日方舟》的帕拉斯为角色主体进行二次创作，保留她的灰褐色长发、牛角、"
    "独眼遮挡发束、蓝色上衣与米诺斯祭司/战士风格服饰，不要画成真实奶牛。"
)

# 命令前缀已经表明这是画画请求，参数中出现角色名即可使用角色参考。
# 「牛」不包含在内，避免「画一头牛」误触发。
_PALLAS_REQUEST = re.compile(r"(?:牛牛|帕拉斯)")
_PALLAS_AVATAR_REQUEST = re.compile(r"(?:给|把|用|拿|将|帮)?\s*(?:牛牛|你|你自己)(?:的)?头像")


@lru_cache(maxsize=1)
def _character_catalog() -> tuple[dict[str, str], ...]:
    try:
        rows = json.loads(CHARACTER_CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    return tuple(row for row in rows if isinstance(row, dict) and str(row.get("name") or "").strip())


def find_character(text: str) -> dict[str, str] | None:
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    rows = {row["id"]: row for row in _character_catalog()}
    rows.update((row["id"], row) for row in character_catalog())
    candidates = [row for row in rows.values() if row["name"] in cleaned]
    for row in sorted(candidates, key=lambda r: len(r["name"]), reverse=True):
        name = row["name"]
        if "终末地" in cleaned and row["game"] != "endfield":
            continue
        if len(name) == 1 or name in {
            "红云",
            "清流",
            "真理",
            "深海色",
            "香草",
            "白雪",
            "白金",
            "星源",
            "夜莺",
            "极光",
            "海沫",
            "远山",
            "初雪",
            "雪雉",
            "空爆",
            "流星",
            "可颂",
            "桃金娘",
            "豆苗",
        }:
            if (
                cleaned != name
                and not re.search(r"(?:明日方舟|终末地|干员|角色)[的：: ]*" + re.escape(name), cleaned)
                and name not in cleaned.split()
            ):
                continue
        return row
    return None


def draw_reference(text: str) -> str | None:
    if character_reference is None or is_pallas_character_request(text):
        return None
    row = find_character(text)
    if row is None:
        return None
    try:
        data = character_reference(row["id"])
    except Exception:
        # 可选数据源不可用时仍允许文字生图。
        return None
    if data:
        return "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    return None


def character_prompt(text: str) -> str:
    body = str(text or "").strip()
    if not body or _PALLAS_AVATAR_REQUEST.search(body):
        return body
    if is_pallas_character_request(body):
        return f"{PALLAS_PROMPT_PREFIX} 用户场景要求：{body}"
    character = find_character(body)
    if character is None:
        return body
    game = "《明日方舟》" if character.get("game") == "arknights" else "《明日方舟：终末地》"
    details = [game + "角色：" + str(character["name"])]
    for label, key in (("阵营", "nation"), ("职业", "profession"), ("武器", "weapon"), ("属性", "element")):
        value = str(character.get(key) or "").strip()
        if value:
            details.append(f"{label}{value}")
    return f"以{game}角色设定为基础进行二次创作（{'，'.join(details)}）。用户场景要求：{body}"


def is_pallas_character_request(text: str) -> bool:
    cleaned = str(text or "").strip()
    return bool(_PALLAS_REQUEST.search(cleaned)) and not bool(_PALLAS_AVATAR_REQUEST.search(cleaned))


@lru_cache(maxsize=1)
def pallas_reference_data_url() -> str:
    data = PALLAS_REFERENCE_PATH.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def pallas_prompt(text: str) -> str:
    return character_prompt(text)

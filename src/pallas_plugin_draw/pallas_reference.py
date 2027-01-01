"""帕拉斯角色参考图与命中规则。"""

from __future__ import annotations

import base64
import json
import operator
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from .draw_progress import progress

if TYPE_CHECKING:
    from collections.abc import Callable

try:
    from pallas.api.data_packs import character_catalog, character_reference
except ImportError:
    character_catalog = tuple
    character_reference = None

PALLAS_REFERENCE_PATH = Path(__file__).with_name("assets") / "pallas_reference.png"
CHARACTER_CATALOG_PATH = Path(__file__).with_name("assets") / "character_catalog.json"
PALLAS_PROMPT_PREFIX = (
    "《明日方舟》的帕拉斯，保留她的灰褐色长发、牛角、独眼遮挡发束、蓝色上衣与米诺斯祭司/战士风格服饰，不要画成真实奶牛"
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


MAX_PORTRAITS = 4
AMBIGUOUS_NAMES = {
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
}


def find_characters(text: str) -> list[dict]:
    cleaned = text.strip()
    if not cleaned or _PALLAS_AVATAR_REQUEST.search(cleaned):
        return []
    rows = {row["id"]: row for row in _character_catalog()}
    rows.update((row["id"], row) for row in character_catalog())
    names = {row["name"]: row for row in rows.values()}
    if is_pallas_character_request(cleaned):
        names["牛牛"] = names["帕拉斯"] = {"id": "pallas", "name": "帕拉斯", "game": "arknights"}
    matches = []
    for name, row in names.items():
        if name not in cleaned:
            continue
        for match in re.finditer(re.escape(name), cleaned):
            before = cleaned[: match.start()]
            after = cleaned[match.end() :]
            if len(name) == 1 or name in AMBIGUOUS_NAMES:
                if not re.search(
                    r"(?:明日方舟|终末地|干员|角色|旗袍|汉服|礼服|婚纱|女仆装|泳装|冬装|和服|新春|圣诞装)[的：: ]*$",
                    before,
                ) and not ((not before or before[-1] in " 、,，和与跟") and (not after or after[0] in " 、,，和与跟")):
                    continue
            matches.append((match.start(), -len(name), row))
    selected = {}
    end = 0
    for start, negative_length, row in sorted(matches, key=operator.itemgetter(slice(2))):
        if start >= end:
            selected.setdefault(row["id"], row)
            end = start - negative_length
    return list(selected.values())


def find_character(text: str) -> dict | None:
    return next(iter(find_characters(text)), None)


def portrait_for(row: dict) -> str | None:
    if row["id"] == "pallas":
        return pallas_reference_data_url()
    if character_reference is None:
        return None
    try:
        data = character_reference(row["id"])
    except Exception:
        return None
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii") if data else None


def role_description(row: dict) -> str:
    if row["id"] == "pallas":
        return PALLAS_PROMPT_PREFIX
    game = "明日方舟" if row["game"] == "arknights" else "明日方舟：终末地"
    details = [f"《{game}》角色{row['name']}"]
    for label, key in (("阵营", "nation"), ("职业", "profession"), ("武器", "weapon"), ("属性", "element")):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            details.append(f"{label}{value}")
    return "，".join(details)


def character_inputs(
    text: str, *, portraits: bool = True, expired: Callable[[], bool] | None = None
) -> tuple[str, list[str]]:
    roles = find_characters(text)
    if not roles:
        return text.strip(), []
    images = []
    descriptions = []
    for index, row in enumerate(roles):
        if expired and expired():
            raise TimeoutError
        image = portrait_for(row) if portraits and index < MAX_PORTRAITS else None
        if image:
            images.append(image)
            if (ctx := progress.get()) is not None:
                ctx.portraits[image] = row["name"]
        label = f"参考图{len(images)}对应" if image else ""
        descriptions.append(label + role_description(row))
    instruction = "所有角色分别出镜，保持各自的外貌和服装，不要融合或遗漏人物。" if len(roles) > 1 else ""
    subjects = "；".join(descriptions)
    return f"请按角色设定二次创作。{subjects}。{instruction}用户场景要求：{text.strip()}", images


def character_prompt(text: str) -> str:
    return character_inputs(text, portraits=False)[0]


def is_pallas_character_request(text: str) -> bool:
    cleaned = str(text or "").strip()
    return bool(_PALLAS_REQUEST.search(cleaned)) and not bool(_PALLAS_AVATAR_REQUEST.search(cleaned))


@lru_cache(maxsize=1)
def pallas_reference_data_url() -> str:
    data = PALLAS_REFERENCE_PATH.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def pallas_prompt(text: str) -> str:
    return character_prompt(text)

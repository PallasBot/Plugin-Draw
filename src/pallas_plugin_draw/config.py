from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Self

from nonebot import logger
from pallas.api.config import config_from_env, field_help, install_hot_reload_config
from pallas.api.llm import (
    find_provider,
    resolve_provider_api_key,
    resolve_provider_base_url,
)
from pydantic import BaseModel, ConfigDict, Field

try:
    from pallas.api.config import ui_provider_gateway
except ImportError:  # 旧版 Bot 尚无该 helper 时仍可加载插件

    def ui_provider_gateway(**_kwargs: Any) -> dict[str, Any]:
        return {}


class ImageBackendEntry(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    name: str = Field(
        default="",
        description=field_help(
            "这条备用线路在检测和命令里显示的名字",
            "可自拟，例如「备线1」；留空则自动显示为备线序号",
        ),
    )
    provider_id: str = Field(
        default="",
        description=field_help(
            "沿用已配置的 LLM Provider（可选）",
            "填写 Provider id 后，本条 base_url / api_key 以 Provider 为准；须支持 images API",
        ),
    )
    base_url: str = Field(
        default="",
        description=field_help(
            "备用画图服务的根网址",
            "建议以 / 结尾；不要重复写 /v1，程序会自动拼接画图接口路径",
        ),
    )
    api_key: str = Field(
        default="",
        description=field_help("访问该备用服务用的密钥", "按服务商要求填写；无密钥可留空"),
    )
    model: str = Field(
        default="",
        description=field_help(
            "该备用线路使用的模型名",
            "留空则使用主配置里的默认模型",
        ),
    )
    omit_response_format: bool = Field(
        default=False,
        description=(
            "仅作用于本条备选：为 true 时请求体不含 OpenAI 的 response_format；"
            "由上游按自家文档返回图片（常见为 JSON 内 b64_json）。"
            "与全局 pallas_image_response_format 及厂商文档中的 output_format 不是同一参数。"
        ),
    )
    cost_per_image: float = Field(
        default=0.0,
        ge=0.0,
        description=field_help(
            "本条网关单张成功费用（可选）",
            "用于 AI 统计页按网关累计费用；0 表示不计费。币种见全局「画画用量统计币种」",
        ),
    )


def _ui(group: str, order: int, **extra: object) -> dict[str, object]:
    return {"ui_group": group, "ui_order": order, **extra}


class Config(BaseModel, extra="ignore"):
    pallas_image_min_priority: int = Field(
        default=5,
        description="「牛牛画画」等指令的插件优先级下限；数值越大越晚处理，便于被其他插件拦截。",
        json_schema_extra=_ui("限流与权限", 10),
    )
    pallas_image_provider_id: str = Field(
        default="",
        description=field_help(
            "主线路沿用的 LLM Provider（可选）",
            "填写后主线路 base_url / api_key 从 AI · Provider 读取，无需再抄密钥；须支持 images API",
        ),
        json_schema_extra=_ui("网关", 10),
    )
    pallas_image_base_url: str = Field(
        default="",
        description=field_help(
            "主画图服务的根网址",
            "须带 http:// 或 https://，建议以 / 结尾；不要写成已含 /v1 的地址以免路径重复",
            "通用配置「服务网关」页可一键检测是否连通",
        ),
        json_schema_extra=_ui("网关", 30),
    )
    pallas_image_api_key: str = Field(
        default="",
        description=field_help(
            "主画图服务的访问密钥",
            "按服务商（如 OpenAI 兼容网关）要求填写",
        ),
        json_schema_extra=_ui("网关", 40),
    )
    pallas_image_primary_name: str = Field(
        default="",
        description=field_help(
            "主线路在界面里显示的名称",
            "留空显示为「主网关」",
        ),
        json_schema_extra=_ui("网关", 20),
    )
    pallas_image_cost_per_image: float = Field(
        default=0.0,
        ge=0.0,
        description=field_help(
            "主线路单张成功费用（可选）",
            "用于 AI 统计页累计；0 表示不计费。备线在各自网关条目里单独填写",
        ),
        json_schema_extra=_ui("网关", 50),
    )
    pallas_image_input_text_cost_per_million: float = Field(
        default=0.0,
        ge=0.0,
        description=field_help(
            "主线路文本输入 token 每百万单价",
            "填写与画画费用统计币种一致的价格",
            "响应含 usage 拆分时按 token 计费；0 表示不计此项",
        ),
        json_schema_extra=_ui("费用统计", 10),
    )
    pallas_image_input_image_cost_per_million: float = Field(
        default=0.0,
        ge=0.0,
        description=field_help(
            "主线路图像输入 token 每百万单价",
            "填写与画画费用统计币种一致的价格",
            "响应含 usage 拆分时按 token 计费；0 表示不计此项",
        ),
        json_schema_extra=_ui("费用统计", 20),
    )
    pallas_image_output_image_cost_per_million: float = Field(
        default=0.0,
        ge=0.0,
        description=field_help(
            "主线路图像输出 token 每百万单价",
            "填写与画画费用统计币种一致的价格",
            "响应含 usage 拆分时按 token 计费；0 表示不计此项",
        ),
        json_schema_extra=_ui("费用统计", 30),
    )
    pallas_image_api_backends: list[ImageBackendEntry] = Field(
        default_factory=list,
        description=field_help(
            "主线路不可用时的备用画图服务列表",
            "JSON 数组，每项可含 provider_id，或至少含 base_url 与 api_key；主配置失败时按顺序尝试",
            "详细列表可在「插件 → 牛牛画画」页编辑",
        ),
        json_schema_extra=ui_provider_gateway(
            mode="split",
            allow_manual=True,
            capability="image",
            backends="pallas_image_api_backends",
            primary={
                "provider_id": "pallas_image_provider_id",
                "name": "pallas_image_primary_name",
                "base_url": "pallas_image_base_url",
                "api_key": "pallas_image_api_key",
                "model": "pallas_image_model",
                "cost_per_image": "pallas_image_cost_per_image",
            },
            currency_field="pallas_image_stats_cost_currency",
            title="画图网关",
            label="画图网关（主线/备线）",
            group="网关",
        ),
    )
    pallas_image_model: str = Field(
        default="gpt-image-2",
        description=field_help(
            "默认使用的画图模型名称",
            "须与服务商支持的模型名一致，例如 gpt-image-2",
        ),
        json_schema_extra=_ui("生成参数", 10),
    )
    pallas_image_aspect_ratio: str = Field(
        default="",
        description="画幅比例，如 21:9、16:9、1:1；与 size 二选一填写，皆空则由接口默认。",
        json_schema_extra=_ui("生成参数", 20),
    )
    pallas_image_size: str = Field(
        default="",
        description="像素尺寸规格（如 1024x1024）；与 aspect_ratio 二选一，皆空则由接口默认。",
        json_schema_extra=_ui("生成参数", 30),
    )
    pallas_image_quality: str = Field(
        default="auto", description="生成质量档位，取值依上游 API 文档。", json_schema_extra=_ui("生成参数", 40)
    )
    pallas_image_response_format: str = Field(
        default="b64_json",
        description=(
            "主网关及未设 omit_response_format 的备选所请求的返回格式（如 b64_json、url）。"
            "若某备选上游无 response_format 字段，请在该备选网关条目勾选 omit_response_format。"
        ),
        json_schema_extra=_ui("生成参数", 50),
    )
    pallas_image_use_edits_for_reference_images: bool = Field(
        default=True,
        description="带参考图时是否走 edits 接口而非纯文生图。",
        json_schema_extra=_ui("生成参数", 60),
    )
    pallas_image_merge_reference_urls_into_prompt: bool = Field(
        default=False,
        description="是否把参考图 URL 合并写进提示词（部分网关需要）。",
        json_schema_extra=_ui("生成参数", 70),
    )
    pallas_image_default_edit_prompt: str = Field(
        default="按参考图调整",
        description="编辑/参考图模式未给出文案时使用的默认提示词。",
        json_schema_extra=_ui("生成参数", 80),
    )
    pallas_image_request_timeout: float = Field(
        default=180.0,
        ge=10.0,
        le=600.0,
        description="单次图像请求超时时间（秒）。",
        json_schema_extra=_ui("超时与重试", 10),
    )
    pallas_image_max_concurrency: int = Field(
        default=2,
        ge=1,
        le=32,
        description="全局并发生成请求上限，防止打爆上游或本机。",
        json_schema_extra=_ui("限流与权限", 70),
    )
    pallas_image_http_transport: str = Field(
        default="auto",
        description="HTTP 客户端实现：auto / httpx / curl 等，参见插件实现说明。",
        json_schema_extra=_ui("HTTP 传输", 10),
    )
    pallas_image_tls_impersonate: str = Field(
        default="chrome124",
        description="使用 curl 模拟 TLS 指纹时的浏览器标识（如 chrome124）。",
        json_schema_extra=_ui("HTTP 传输", 20),
    )
    pallas_image_http_user_agent: str = Field(
        default="curl/8.5.0",
        description="出站请求 User-Agent，部分 CDN 会校验。",
        json_schema_extra=_ui("HTTP 传输", 30),
    )
    pallas_image_draw_group_whitelist: list[int] = Field(
        default_factory=list,
        description="非空时仅允许这些群号使用画画指令；空表示不按群白名单限制。",
        json_schema_extra=_ui("限流与权限", 20),
    )
    pallas_image_draw_unlimited: bool = Field(
        default=False,
        description=(
            "开启后全实例不限制每日免费次数与额度扣次（等同旧版「每日上限填 0 即无限」）；"
            "关闭时按下方免费次数与爱发电额度计费。"
        ),
        json_schema_extra=_ui("限流与权限", 25),
    )
    pallas_image_draw_per_user_limit: int = Field(
        default=0,
        ge=0,
        le=1_000_000,
        description=(
            "每人每日免费画画次数，所有群共享；0=不提供免费（有爱发电则只扣额度，未接入则拒画）；"
            ">0 为每日免费上限。全实例无限请开「不限制每日次数」；部分无限用下方名单。"
        ),
        json_schema_extra=_ui("限流与权限", 30),
    )
    pallas_image_draw_unlimited_group_ids: list[int] = Field(
        default_factory=list,
        description="不受每人每日次数限制的群号列表。",
        json_schema_extra=_ui("限流与权限", 40),
    )
    pallas_image_draw_unlimited_user_ids: list[int] = Field(
        default_factory=list,
        description="不受每人每日次数限制的 QQ 号列表。",
        json_schema_extra=_ui("限流与权限", 50),
    )
    pallas_image_draw_command_cooldown: int = Field(
        default=3,
        ge=0,
        le=3600,
        description="同一群两次「牛牛画画」的最短间隔（秒）；在真正开始调用上游时扣减，非发「欢呼吧」时。",
        json_schema_extra=_ui("限流与权限", 60),
    )
    # 画画重试与耗时：快档优先，慢档可关见下项
    pallas_image_max_param_attempts: int = Field(
        default=6,
        ge=0,
        le=32,
        description="每个 API backend 内最多尝试的参数组合数（快档+慢档合计）；0 不限制。",
        json_schema_extra=_ui("超时与重试", 20),
    )
    pallas_image_slow_param_fallback: bool = Field(
        default=True,
        description="快档失败后是否继续慢档（遍历常见 size/quality 等）；关闭可显著减少失败耗时。",
        json_schema_extra=_ui("超时与重试", 30),
    )
    pallas_image_draw_total_timeout: float = Field(
        default=480.0,
        gt=30.0,
        le=1800.0,
        description="单次画画从进入队列到结束的上限（秒），含排队、下载参考图与多轮重试；偏慢上游宜加大。",
        json_schema_extra=_ui("超时与重试", 40),
    )
    pallas_image_backend_attempt_timeout: float = Field(
        default=90.0,
        ge=0.0,
        le=600.0,
        description="备用网关单次 POST 硬上限（秒）；主网关不受此项限制。0 表示备用仅用均分不设硬顶。",
        json_schema_extra=_ui("超时与重试", 50),
    )
    pallas_image_ref_download_timeout: float = Field(
        default=30.0,
        gt=1.0,
        le=120.0,
        description="并行下载每张参考图的单张超时（秒）。",
        json_schema_extra=_ui("超时与重试", 60),
    )
    pallas_image_draw_max_pending: int = Field(
        default=8,
        ge=0,
        le=64,
        description="进程内同时进行中的画画任务上限（含已回复「欢呼吧」尚未结束的）；0 不限制。",
        json_schema_extra=_ui("限流与权限", 80),
    )
    pallas_image_stats_cost_currency: str = Field(
        default="",
        description=field_help(
            "画画用量统计的费用币种（可选）",
            "如 CNY、USD；各网关单价共用此币种。留空则有费用时也不强制标注币种",
        ),
        json_schema_extra=_ui("网关", 70),
    )

    @classmethod
    def from_env(cls) -> Self:
        return migrate_legacy_gateway_config(config_from_env(cls, parse_env_value=parse_draw_env_value))


def normalize_image_base_url(url: str) -> str:
    """画画侧会再拼 /v1/images/...；去掉末尾 / 与尾部 /v1，避免路径重复。"""
    text = (url or "").strip()
    if not text:
        return ""
    while text.endswith("/"):
        text = text[:-1]
    if text.lower().endswith("/v1"):
        text = text[:-3]
        while text.endswith("/"):
            text = text[:-1]
    return text


def resolve_gateway_credentials(
    *,
    provider_id: str,
    base_url: str,
    api_key: str,
    model: str,
    default_model: str,
    label: str,
) -> tuple[str, str, str] | None:
    """解析单条网关凭证。有 provider_id 时以 Provider 为准；否则要求显式 url+key。"""
    pid = (provider_id or "").strip()
    if pid:
        row = find_provider(pid)
        if row is None:
            logger.warning("draw 网关 {} 引用的 Provider 不存在或未启用: {}", label, pid)
            return None
        url = normalize_image_base_url(resolve_provider_base_url(row))
        key = resolve_provider_api_key(row).strip()
        if not url or not key:
            logger.warning(
                "draw 网关 {} 沿用 Provider {} 后缺少 base_url 或 api_key",
                label,
                pid,
            )
            return None
        provider_model = str(row.get("default_model") or "").strip()
        resolved_model = (model or "").strip() or default_model or provider_model
        return url, key, resolved_model

    url = normalize_image_base_url(base_url)
    key = (api_key or "").strip()
    if not url or not key:
        return None
    resolved_model = (model or "").strip() or default_model
    return url, key, resolved_model


def migrate_legacy_gateway_config(c: Config) -> Config:
    """旧部署仅写 api_backends、主站 base_url/api_key 为空时，将首条有效备选提升为主网关。"""
    if (c.pallas_image_provider_id or "").strip():
        return c
    if (c.pallas_image_base_url or "").strip() and (c.pallas_image_api_key or "").strip():
        return c
    backends = list(c.pallas_image_api_backends)
    if not backends:
        return c
    first = backends[0]
    if (first.provider_id or "").strip():
        return c
    first_url = (first.base_url or "").strip()
    first_key = (first.api_key or "").strip()
    if not first_url or not first_key:
        return c
    first_name = (first.name or "").strip()
    first_model = (first.model or "").strip()
    global_model = (c.pallas_image_model or "").strip()
    updates: dict[str, Any] = {
        "pallas_image_base_url": first_url,
        "pallas_image_api_key": first_key,
        "pallas_image_api_backends": backends[1:],
        "pallas_image_model": first_model or global_model,
    }
    if not (c.pallas_image_primary_name or "").strip() and first_name:
        updates["pallas_image_primary_name"] = first_name
    if float(first.cost_per_image or 0) > 0 and float(c.pallas_image_cost_per_image or 0) <= 0:
        updates["pallas_image_cost_per_image"] = float(first.cost_per_image)
    return c.model_copy(update=updates)


def parse_draw_env_value(name: str, raw: str, ann: Any) -> Any:
    text = raw.strip()
    ann_text = str(ann).lower()
    if "bool" in ann_text:
        return text.lower() in ("1", "true", "yes", "on")
    if "list" in ann_text or "dict" in ann_text:
        if not text:
            return [] if "list" in ann_text else {}
        parsed = json.loads(text)
        if name == "pallas_image_api_backends" and isinstance(parsed, list):
            return [ImageBackendEntry.model_validate(x) for x in parsed if isinstance(x, dict)]
        return parsed
    if "float" in ann_text and "list" not in ann_text:
        return float(text)
    if "int" in ann_text and "list" not in ann_text:
        return int(text)
    return text


@dataclass(frozen=True)
class ImageApiBackend:
    base_url: str
    api_key: str
    model: str
    label: str
    name: str = ""
    omit_response_format: bool = False
    provider_id: str = ""
    cost_per_image: float = 0.0
    input_text_cost_per_million: float = 0.0
    input_image_cost_per_million: float = 0.0
    output_image_cost_per_million: float = 0.0


class ImageGenSettings:
    __slots__ = ("_c", "_draw_unlimited_groups", "_draw_unlimited_users")

    def __init__(self, c: Config) -> None:
        object.__setattr__(self, "_c", migrate_legacy_gateway_config(c))
        object.__setattr__(
            self,
            "_draw_unlimited_groups",
            frozenset(c.pallas_image_draw_unlimited_group_ids),
        )
        object.__setattr__(
            self,
            "_draw_unlimited_users",
            frozenset(c.pallas_image_draw_unlimited_user_ids),
        )

    def reload(self, c: Config) -> None:
        object.__setattr__(self, "_c", migrate_legacy_gateway_config(c))
        object.__setattr__(
            self,
            "_draw_unlimited_groups",
            frozenset(c.pallas_image_draw_unlimited_group_ids),
        )
        object.__setattr__(
            self,
            "_draw_unlimited_users",
            frozenset(c.pallas_image_draw_unlimited_user_ids),
        )

    def api_backends(self) -> list[ImageApiBackend]:
        default_model = (self._c.pallas_image_model or "").strip()
        out: list[ImageApiBackend] = []
        seen: set[tuple[str, str, str]] = set()

        def append(
            url: str,
            key: str,
            model: str,
            label: str,
            *,
            name: str = "",
            omit_response_format: bool = False,
            provider_id: str = "",
            cost_per_image: float = 0.0,
            input_text_cost_per_million: float = 0.0,
            input_image_cost_per_million: float = 0.0,
            output_image_cost_per_million: float = 0.0,
        ) -> None:
            sig = (url, key, model)
            if sig in seen:
                return
            seen.add(sig)
            try:
                unit = max(0.0, float(cost_per_image or 0))
            except (TypeError, ValueError):
                unit = 0.0
            out.append(
                ImageApiBackend(
                    base_url=url,
                    api_key=key,
                    model=model,
                    label=label,
                    name=(name or "").strip(),
                    omit_response_format=omit_response_format,
                    provider_id=(provider_id or "").strip(),
                    cost_per_image=unit,
                    input_text_cost_per_million=input_text_cost_per_million,
                    input_image_cost_per_million=input_image_cost_per_million,
                    output_image_cost_per_million=output_image_cost_per_million,
                )
            )

        primary_name = (self._c.pallas_image_primary_name or "").strip()
        primary_provider_id = (self._c.pallas_image_provider_id or "").strip()
        primary = resolve_gateway_credentials(
            provider_id=self._c.pallas_image_provider_id,
            base_url=self._c.pallas_image_base_url,
            api_key=self._c.pallas_image_api_key,
            model=default_model,
            default_model=default_model,
            label="primary",
        )
        if primary is not None:
            url, key, model = primary
            append(
                url,
                key,
                model,
                "primary",
                name=primary_name,
                provider_id=primary_provider_id,
                cost_per_image=self._c.pallas_image_cost_per_image,
                input_text_cost_per_million=self._c.pallas_image_input_text_cost_per_million,
                input_image_cost_per_million=self._c.pallas_image_input_image_cost_per_million,
                output_image_cost_per_million=self._c.pallas_image_output_image_cost_per_million,
            )
        for i, entry in enumerate(self._c.pallas_image_api_backends):
            resolved = resolve_gateway_credentials(
                provider_id=entry.provider_id,
                base_url=entry.base_url,
                api_key=entry.api_key,
                model=(entry.model or "").strip(),
                default_model=default_model,
                label=f"fallback-{i}",
            )
            if resolved is None:
                continue
            url, key, model = resolved
            append(
                url,
                key,
                model,
                f"fallback-{i}",
                name=(entry.name or "").strip(),
                omit_response_format=entry.omit_response_format,
                provider_id=(entry.provider_id or "").strip(),
                cost_per_image=entry.cost_per_image,
            )
        return out

    @property
    def min_priority(self) -> int:
        return self._c.pallas_image_min_priority

    @property
    def base_url(self) -> str:
        return self._c.pallas_image_base_url

    @property
    def api_key(self) -> str:
        return self._c.pallas_image_api_key

    @property
    def model(self) -> str:
        return self._c.pallas_image_model

    @property
    def aspect_ratio(self) -> str:
        return self._c.pallas_image_aspect_ratio

    @property
    def size(self) -> str:
        return self._c.pallas_image_size

    @property
    def quality(self) -> str:
        return self._c.pallas_image_quality

    @property
    def response_format(self) -> str:
        return self._c.pallas_image_response_format

    @property
    def use_edits_for_reference_images(self) -> bool:
        return self._c.pallas_image_use_edits_for_reference_images

    @property
    def merge_reference_urls_into_prompt(self) -> bool:
        return self._c.pallas_image_merge_reference_urls_into_prompt

    @property
    def default_edit_prompt(self) -> str:
        return self._c.pallas_image_default_edit_prompt

    @property
    def request_timeout(self) -> float:
        return self._c.pallas_image_request_timeout

    @property
    def max_concurrency(self) -> int:
        return self._c.pallas_image_max_concurrency

    @property
    def http_transport(self) -> str:
        return self._c.pallas_image_http_transport

    @property
    def tls_impersonate(self) -> str:
        return self._c.pallas_image_tls_impersonate

    @property
    def http_user_agent(self) -> str:
        return self._c.pallas_image_http_user_agent

    @property
    def draw_group_whitelist(self) -> list[int]:
        return self._c.pallas_image_draw_group_whitelist

    @property
    def draw_unlimited(self) -> bool:
        return bool(self._c.pallas_image_draw_unlimited)

    @property
    def draw_per_user_limit(self) -> int:
        return self._c.pallas_image_draw_per_user_limit

    @property
    def draw_unlimited_group_ids(self) -> list[int]:
        return self._c.pallas_image_draw_unlimited_group_ids

    @property
    def draw_unlimited_user_ids(self) -> list[int]:
        return self._c.pallas_image_draw_unlimited_user_ids

    @property
    def draw_unlimited_group_ids_set(self) -> frozenset[int]:
        return self._draw_unlimited_groups

    @property
    def draw_unlimited_user_ids_set(self) -> frozenset[int]:
        return self._draw_unlimited_users

    @property
    def draw_command_cooldown(self) -> int:
        return self._c.pallas_image_draw_command_cooldown

    @property
    def max_param_attempts(self) -> int:
        return self._c.pallas_image_max_param_attempts

    @property
    def slow_param_fallback(self) -> bool:
        return self._c.pallas_image_slow_param_fallback

    @property
    def draw_total_timeout(self) -> float:
        return self._c.pallas_image_draw_total_timeout

    @property
    def backend_attempt_timeout(self) -> float:
        return self._c.pallas_image_backend_attempt_timeout

    @property
    def ref_download_timeout(self) -> float:
        return self._c.pallas_image_ref_download_timeout

    @property
    def draw_max_pending(self) -> int:
        return self._c.pallas_image_draw_max_pending

    @property
    def stats_cost_currency(self) -> str:
        return (self._c.pallas_image_stats_cost_currency or "").strip()


def on_draw_config_reload(cfg: Config) -> None:
    image_gen_config.reload(cfg)
    from .runtime_state import sync_image_gen_semaphore

    sync_image_gen_semaphore(cfg.pallas_image_max_concurrency)


plugin_webui = install_hot_reload_config(
    Config,
    config_module=__name__,
    parse_env_value=parse_draw_env_value,
    on_reload=on_draw_config_reload,
)
get_draw_config = plugin_webui.get
reload_image_gen_config = plugin_webui.reload
clear_draw_config_cache = plugin_webui.clear_cache


def active_image_gen_settings() -> ImageGenSettings:
    """刷新磁盘/环境配置并返回进程内 image_gen_config。"""
    reload_image_gen_config()
    return image_gen_config


image_gen_config = ImageGenSettings(get_draw_config())

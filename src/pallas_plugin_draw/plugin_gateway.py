"""插件直连图像网关（默认 plugin_runtime）。"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from nonebot import logger

if TYPE_CHECKING:
    import httpx

    from .config import ImageApiBackend, ImageGenSettings
    from .draw_attempts import DrawDeadline
    from .image_request_options import ImageGenRequestOptions

from .draw_attempts import (
    finish_draw_failure,
    http_status_edits_unsupported,
    run_backend_param_attempts,
)
from .draw_progress import mark_sent
from .draw_route_observation import current_draw_failure, record_draw_attempt, record_draw_failure
from .image_api import (
    download_reference_images,
    generations_payload,
    image_edits_endpoint,
    image_gen_auth_headers_json,
    image_gen_endpoint,
    post_edits_with_transport,
    post_generations_with_transport,
    resolve_reference_urls_for_upstream,
)


def reference_prompt(prompt: str, original: list[str], retained: list[str]) -> str:
    prefix, separator, scene = prompt.partition("用户场景要求：")
    if not separator or original == retained:
        return prompt
    positions = {url: i for i, url in enumerate(retained, 1)}

    def label(match: re.Match) -> str:
        index = int(match[1]) - 1
        number = positions.get(original[index]) if 0 <= index < len(original) else None
        return f"参考图{number}对应" if number else ""

    return re.sub(r"参考图([1-4])对应", label, prefix) + separator + scene


def image_backends_with_endpoint(
    backends: list[ImageApiBackend],
    endpoint_fn,
) -> list[ImageApiBackend]:
    return [b for b in backends if endpoint_fn(b)]


async def run_plugin_gateway_draw(
    matcher,
    http_client: httpx.AsyncClient,
    *,
    cfg: ImageGenSettings,
    bot_id: int,
    group_id: int,
    user_id: int,
    usage_key: tuple[int, int],
    count_usage: bool,
    paid_credit: bool = False,
    text: str,
    ref_urls: list[str],
    gen_prompt: str,
    deadline: DrawDeadline,
) -> bool:
    backends = cfg.api_backends()
    default_prompt = (cfg.default_edit_prompt or "生成图像").strip()
    last_body: list[str] = [""]
    last_status: list[int] = [0]
    eof_retry_holder = [False]

    ref_dl_timeout = min(
        cfg.ref_download_timeout,
        max(1.0, deadline.remaining_seconds()),
    )
    original_refs = ref_urls
    ref_result = await resolve_reference_urls_for_upstream(
        http_client,
        ref_urls,
        download_timeout=ref_dl_timeout,
    )
    ref_urls = ref_result.inline_urls
    if ref_result.failed_tokens:
        logger.warning(
            "Bot [{}] partially failed to resolve reference URLs for drawing in group [{}], "
            "[{}] references could not be resolved",
            bot_id,
            group_id,
            len(ref_result.failed_tokens),
        )

    if ref_urls and cfg.use_edits_for_reference_images:
        ref_dl_timeout = min(
            cfg.ref_download_timeout,
            max(1.0, deadline.remaining_seconds()),
        )
        downloaded = await download_reference_images(
            http_client,
            ref_urls,
            download_timeout=ref_dl_timeout,
        )
        if downloaded:
            edit_refs = [url for url, _ in downloaded]
            blobs = [blob for _, blob in downloaded]
            if len(ref_urls) > len(blobs):
                logger.warning(
                    f"bot [{bot_id}] draw ref download partial in group [{group_id}]: "
                    f"requested {len(ref_urls)} refs, got {len(blobs)} blobs",
                )
            # 帕拉斯内置参考图需要把角色约束同时传给 edits 网关，避免仅凭立绘被
            # 模型理解成真实奶牛。普通参考图继续沿用用户原始编辑文案。
            edit_prompt = (
                reference_prompt(gen_prompt, original_refs, edit_refs)
                if all(u.startswith("data:") for u in original_refs)
                else (text.strip() or default_prompt)
            )
            edit_backends = image_backends_with_endpoint(backends, image_edits_endpoint)
            edits_abort = [False]

            async def post_edits(
                backend: ImageApiBackend,
                req_opts: ImageGenRequestOptions,
                req_timeout_cap: float,
                *,
                eof_retry: bool = False,
            ) -> tuple[int, str]:
                record_draw_attempt(backend, backend.model)
                mark_sent(edit_refs)
                return await post_edits_with_transport(
                    http_client,
                    blobs,
                    edit_prompt,
                    backend,
                    options=req_opts,
                    req_timeout_cap=req_timeout_cap,
                    eof_retry=eof_retry,
                )

            async def retry_edits(
                backend: ImageApiBackend,
                req_opts: ImageGenRequestOptions,
                req_timeout_cap: float,
            ) -> tuple[int, str]:
                return await post_edits(backend, req_opts, req_timeout_cap, eof_retry=True)

            if await run_backend_param_attempts(
                matcher,
                http_client,
                bot_id,
                group_id,
                user_id,
                usage_key,
                count_usage,
                deadline,
                "edits",
                edit_backends,
                with_ref_urls=False,
                post_request=post_edits,
                last_body_holder=last_body,
                last_status_holder=last_status,
                edits_abort_holder=edits_abort,
                eof_retry_holder=eof_retry_holder,
                post_retry_request=retry_edits,
                paid_afdian=paid_credit,
            ):
                return True
            if edits_abort[0] or http_status_edits_unsupported(last_status[0]):
                logger.info(
                    "Bot [{}] edits are not supported by the backend in group [{}] (status [{}]), "
                    "falling back to generations",
                    bot_id,
                    group_id,
                    last_status[0],
                )
            else:
                logger.warning(
                    f"bot [{bot_id}] draw edits exhausted in group [{group_id}], fallback to generations",
                )

    payload_model = backends[0].model if backends else cfg.model
    gen_backends = image_backends_with_endpoint(backends, image_gen_endpoint)

    async def post_generations(
        backend: ImageApiBackend,
        req_opts: ImageGenRequestOptions,
        req_timeout_cap: float,
        *,
        eof_retry: bool = False,
    ) -> tuple[int, str]:
        gen_ep = image_gen_endpoint(backend)
        headers = image_gen_auth_headers_json(backend)
        payload = generations_payload(
            gen_prompt,
            ref_urls,
            model=backend.model or payload_model,
            backend=backend,
            options=req_opts,
        )
        record_draw_attempt(backend, backend.model or payload_model)
        sent_refs = payload.get("image", [])
        payload["prompt"] = reference_prompt(gen_prompt, original_refs, sent_refs)
        mark_sent(sent_refs)
        return await post_generations_with_transport(
            http_client,
            gen_ep,
            headers,
            payload,
            req_timeout_cap=req_timeout_cap,
            eof_retry=eof_retry,
        )

    async def retry_generations(
        backend: ImageApiBackend,
        req_opts: ImageGenRequestOptions,
        req_timeout_cap: float,
    ) -> tuple[int, str]:
        return await post_generations(backend, req_opts, req_timeout_cap, eof_retry=True)

    if await run_backend_param_attempts(
        matcher,
        http_client,
        bot_id,
        group_id,
        user_id,
        usage_key,
        count_usage,
        deadline,
        "generations",
        gen_backends,
        with_ref_urls=bool(ref_urls),
        post_request=post_generations,
        last_body_holder=last_body,
        last_status_holder=last_status,
        eof_retry_holder=eof_retry_holder,
        post_retry_request=retry_generations,
        paid_afdian=paid_credit,
    ):
        return True

    record_draw_failure(current_draw_failure("provider_unavailable"))
    logger.warning(
        "Bot [{}] exhausted draw backends in group [{}], reason [{}]", bot_id, group_id, current_draw_failure()
    )
    await finish_draw_failure(matcher, user_id, last_body[0])
    return False

"""牛牛画画上游请求重试与超时控制。"""

from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from nonebot import logger
from nonebot.exception import FinishedException
from pallas.api.logging import format_plugin_event
from pallas.api.messages import (
    extract_upstream_error_fields,
    http_body_rejects_response_format,
    http_status_should_skip_backend,
    http_status_should_try_next_param,
    upstream_error_should_skip_backend,
    upstream_error_visible_to_user,
    user_failure_reply,
)
from pallas.core.foundation.logging import log_rate_limited

from .afdian_bridge import apply_usage_after_success
from .config import ImageApiBackend
from .draw_progress import Stage, emit
from .draw_route_observation import record_draw_failure, record_draw_http_status
from .draw_stats_store import (
    record_draw_stats,
    record_draw_stats_for_backend,
    resolve_draw_stats_cost,
)
from .draw_usage_store import bump_pallas_draw_usage
from .image_api import (
    CffiRequestsError,
    cffi_error_is_timeout,
    image_api_body_issue_label,
    is_eof_failure,
    optional_message_at_user,
    reply_from_image_api_json,
    request_timeout_for_backend_attempt,
)
from .image_request_options import ImageGenRequestOptions, capped_param_attempts
from .replies import DRAW_VAGUE_REPLY
from .runtime_state import image_gen_semaphore

_AT_USER_UNSET: Any = object()
_SAFETY_ERROR_CODES = frozenset({
    "content_policy_violation",
    "content_filter",
    "content_policy",
    "moderation_blocked",
    "safety_system",
    "prompt_blocked",
})
_SAFETY_REJECTION_RE = re.compile(
    r"内容(?:违规|审核)|安全审核|审核(?:拒绝|未通过|不通过)|"
    r"(?:content\s*policy|moderation|safety(?:\s*(?:system|policy|filter|review))?).{0,40}"
    r"(?:violation|blocked|rejected|denied|failed)",
    re.IGNORECASE,
)


class DrawDeadline:
    def __init__(self, total_seconds: float) -> None:
        self.end = time.monotonic() + max(1.0, total_seconds)

    def expired(self) -> bool:
        return time.monotonic() >= self.end

    def remaining_seconds(self) -> float:
        return max(0.0, self.end - time.monotonic())


class DrawTotalTimeoutError(Exception):
    pass


def log_image_backend_unusable(
    bot_id: int,
    op: str,
    backend_label: str,
    group_id: int,
    body_text: str,
    *,
    has_more: bool,
) -> None:
    issue = image_api_body_issue_label(body_text) or "image_send_failed"
    if has_more:
        log_rate_limited(
            logger,
            "info",
            "draw.backend_unusable_retry",
            "Bot [{}] got an unusable [{}] response from backend [{}] in group [{}] "
            "(issue [{}]), trying the next route",
            bot_id,
            op,
            backend_label,
            group_id,
            issue,
        )
    else:
        log_rate_limited(
            logger,
            "warning",
            "draw.backend_unusable",
            "Bot [{}] got an unusable [{}] response from backend [{}] in group [{}] (issue [{}])",
            bot_id,
            op,
            backend_label,
            group_id,
            issue,
        )


def http_status_edits_unsupported(status: int) -> bool:
    return status in (404, 405, 501)


def classify_transport_failure(exc: BaseException) -> str:
    if isinstance(exc, httpx.TimeoutException) or cffi_error_is_timeout(exc):
        return "upstream_timeout"
    if isinstance(exc, (httpx.ConnectError, CffiRequestsError, OSError)):
        return "connect_error"
    if isinstance(exc, httpx.HTTPError):
        return "invalid_upstream_response"
    return "internal_error"


def classify_http_failure(status: int, body: str) -> str:
    # Some gateways wrap HTTP-like failures in a 200 response. Match exact
    # known codes only; never expose raw upstream fields.
    _, code, error_type = extract_upstream_error_fields(body)
    fields = {code, error_type}
    if fields & {"invalid_api_key", "authentication_error", "unauthorized"}:
        return "auth_failed"
    if fields & {
        "rate_limit_exceeded",
        "rate_limited",
        "rate_limit_error",
        "insufficient_quota",
        "insufficient_user_quota",
    }:
        return "rate_limited"
    if fields & {"model_not_found", "model_unavailable", "provider_unavailable"}:
        return "provider_unavailable"
    if is_explicit_safety_rejection(body):
        return "content_rejected"
    if status in (401, 403):
        return "auth_failed"
    if status == 429:
        return "rate_limited"
    if status in (408, 504):
        return "upstream_timeout"
    if status in (404, 405, 501):
        return "unsupported_operation"
    if status >= 500:
        return "provider_unavailable"
    if status >= 400:
        return "upstream_rejected"
    return "invalid_upstream_response"


def eof_retry_timeout_cap(
    deadline: DrawDeadline,
    *,
    backends_remaining: int,
    param_attempts_remaining: int,
    primary_backend: bool,
) -> float | None:
    remaining = deadline.remaining_seconds()
    if remaining < 1.0:
        return None
    return min(
        remaining,
        request_timeout_for_backend_attempt(
            remaining,
            backends_remaining=backends_remaining,
            param_attempts_remaining=param_attempts_remaining,
            primary_backend=primary_backend,
        ),
    )


def log_eof_retry(bot_id: int, op: str, backend_label: str, group_id: int) -> None:
    logger.warning(
        "Bot [{}] is retrying drawing [{}] once after an EOF failure via backend [{}] "
        "in group [{}]; the upstream may already have processed it, so duplicate charging is possible",
        bot_id,
        op,
        backend_label,
        group_id,
    )


def is_explicit_safety_rejection(body_text: str) -> bool:
    message, code, err_type = extract_upstream_error_fields(body_text)
    return bool(
        code in _SAFETY_ERROR_CODES
        or err_type in _SAFETY_ERROR_CODES
        or (message and _SAFETY_REJECTION_RE.search(message))
    )


def resolve_reply_at_user_id(user_id: int, at_user_id: Any) -> int | None:
    """未显式传入时默认 @ user_id；显式 None 表示不 @（如私聊）。"""
    if at_user_id is _AT_USER_UNSET:
        return user_id
    return at_user_id


PostRequestFn = Callable[
    [ImageApiBackend, ImageGenRequestOptions, float],
    Awaitable[tuple[int, str]],
]


async def run_backend_param_attempts(
    matcher,
    http_client: httpx.AsyncClient,
    bot_id: int,
    group_id: int,
    user_id: int,
    usage_key: tuple[int, int],
    count_usage: bool,
    deadline: DrawDeadline,
    op: str,
    backends: list[ImageApiBackend],
    *,
    with_ref_urls: bool,
    post_request: PostRequestFn,
    last_body_holder: list[str],
    last_status_holder: list[int],
    edits_abort_holder: list[bool] | None = None,
    eof_retry_holder: list[bool] | None = None,
    post_retry_request: PostRequestFn | None = None,
    paid_afdian: bool = False,
    at_user_id: int | None = _AT_USER_UNSET,
) -> bool:
    """按 backend × 参数组合请求；成功发图返回 True。"""
    reply_at = resolve_reply_at_user_id(user_id, at_user_id)
    if eof_retry_holder is None:
        eof_retry_holder = [False]
    attempt_number = 0
    for idx, backend in enumerate(backends):
        if deadline.expired():
            raise DrawTotalTimeoutError
        has_more_backend = idx < len(backends) - 1
        skip_backend = False
        param_attempts = capped_param_attempts(
            with_ref_urls=with_ref_urls,
            omit_response_format=backend.omit_response_format,
        )
        for opt_idx, req_opts in enumerate(param_attempts):
            if deadline.expired():
                raise DrawTotalTimeoutError
            has_more_opts = opt_idx < len(param_attempts) - 1
            still_retrying = has_more_backend or has_more_opts
            if opt_idx > 0:
                log_rate_limited(
                    logger,
                    "info",
                    "draw.retry_params",
                    "Bot [{}] retrying [{}] with different params [{}] on backend [{}] in group [{}]",
                    bot_id,
                    op,
                    req_opts.log_label(),
                    backend.label,
                    group_id,
                )
            req_timeout_cap = request_timeout_for_backend_attempt(
                deadline.remaining_seconds(),
                backends_remaining=len(backends) - idx,
                param_attempts_remaining=len(param_attempts) - opt_idx,
                primary_backend=(idx == 0),
            )
            log_rate_limited(
                logger,
                "info",
                "draw.request",
                "Bot [{}] sent a [{}] request to backend [{}] in group [{}] with params [{}] "
                "and a timeout cap of [{}] seconds",
                bot_id,
                op,
                backend.label,
                group_id,
                req_opts.log_label(),
                f"{req_timeout_cap:.0f}",
            )
            req_started = time.perf_counter()
            request_error: BaseException | None = None
            status, body_text = 0, ""
            for request_attempt in range(2):
                try:
                    async with image_gen_semaphore:
                        request_fn = post_retry_request if request_attempt and post_retry_request else post_request
                        attempt_number += 1
                        stage_name = "draw_edit" if op == "edits" else "draw_generation"
                        stage = Stage(stage_name, attempt_number)
                        await emit(stage_name, "started", attempt_number)
                        try:
                            status, body_text = await request_fn(backend, req_opts, req_timeout_cap)
                        except BaseException:
                            await stage.finish(failed=True)
                            raise
                        if status != 200:
                            await stage.finish(failed=True)
                except DrawTotalTimeoutError:
                    raise
                except (
                    FinishedException,
                    httpx.TimeoutException,
                    httpx.ConnectError,
                    httpx.HTTPError,
                    CffiRequestsError,
                    OSError,
                    RuntimeError,
                ) as e:
                    retry_timeout = (
                        eof_retry_timeout_cap(
                            deadline,
                            backends_remaining=len(backends) - idx,
                            param_attempts_remaining=len(param_attempts) - opt_idx,
                            primary_backend=(idx == 0),
                        )
                        if request_attempt == 0 and not eof_retry_holder[0] and is_eof_failure(e)
                        else None
                    )
                    if retry_timeout is not None:
                        eof_retry_holder[0] = True
                        log_eof_retry(bot_id, op, backend.label, group_id)
                        req_timeout_cap = retry_timeout
                        continue
                    request_error = e
                    break

                retry_timeout = (
                    eof_retry_timeout_cap(
                        deadline,
                        backends_remaining=len(backends) - idx,
                        param_attempts_remaining=len(param_attempts) - opt_idx,
                        primary_backend=(idx == 0),
                    )
                    if request_attempt == 0 and status == 500 and not eof_retry_holder[0] and is_eof_failure(body_text)
                    else None
                )
                if retry_timeout is not None:
                    eof_retry_holder[0] = True
                    log_eof_retry(bot_id, op, backend.label, group_id)
                    req_timeout_cap = retry_timeout
                    continue
                break

            if request_error is not None:
                e = request_error
                err_text = classify_transport_failure(e)
                record_draw_failure(err_text)
                # 传输层失败（超时/断连等）优先切备线，避免主网关参数重试耗尽总超时。
                if has_more_backend:
                    log_rate_limited(
                        logger,
                        "info",
                        "draw.transport",
                        "Bot [{}] hit a transport error while drawing [{}] via backend [{}] in group [{}] ({}), "
                        "switching to the next backend",
                        bot_id,
                        op,
                        backend.label,
                        group_id,
                        err_text,
                    )
                    break
                if is_eof_failure(e) and eof_retry_holder[0]:
                    logger.warning(
                        "Bot [{}] exhausted its only EOF retry for drawing [{}] in group [{}]",
                        bot_id,
                        op,
                        group_id,
                    )
                    break
                if has_more_opts:
                    log_rate_limited(
                        logger,
                        "info",
                        "draw.transport",
                        "Bot [{}] hit a transport error while drawing [{}] via backend [{}] in group [{}] ({}), "
                        "trying the next params",
                        bot_id,
                        op,
                        backend.label,
                        group_id,
                        err_text,
                    )
                    continue
                log_rate_limited(
                    logger,
                    "warning",
                    "draw.transport_failed",
                    "Bot [{}] hit a transport error while drawing [{}] via backend [{}] in group [{}] ({})",
                    bot_id,
                    op,
                    backend.label,
                    group_id,
                    err_text,
                )
                break
            last_body_holder[:] = [body_text]
            last_status_holder[:] = [status]
            record_draw_http_status(status)
            log_rate_limited(
                logger,
                "info",
                "draw.response",
                "Bot [{}] received a [{}] response from backend [{}] in group [{}] with status [{}], "
                "elapsed [{}] ms, body length [{}]",
                bot_id,
                op,
                backend.label,
                group_id,
                status,
                f"{(time.perf_counter() - req_started) * 1000:.0f}",
                len(body_text),
            )
            if status == 200:
                try:
                    sent = await reply_from_image_api_json(
                        matcher,
                        http_client,
                        body_text,
                        at_user_id=reply_at,
                        persist_draw=(usage_key[0], usage_key[1]),
                        finish_on_error=not still_retrying,
                        route_backend=backend,
                        generation_stage=stage,
                    )
                finally:
                    await stage.finish(failed=True)
                if sent:
                    logger.info(
                        format_plugin_event(
                            "draw",
                            f"Bot [{bot_id}] generated an image for user [{user_id}] "
                            f"in group [{group_id}] via backend [{backend.label}]",
                        )
                    )
                    await apply_usage_after_success(
                        usage_key=usage_key,
                        user_id=user_id,
                        count_usage=count_usage,
                        paid_credit=paid_afdian,
                        bump_free=bump_pallas_draw_usage,
                    )
                    cost_amount, cost_currency = resolve_draw_stats_cost(
                        backend=backend,
                        images=1,
                        response_body=body_text,
                    )
                    record_draw_stats_for_backend(
                        backend,
                        ok=True,
                        source="plugin",
                        cost_amount=cost_amount,
                        cost_currency=cost_currency or None,
                    )
                    return True
                issue = image_api_body_issue_label(body_text) or "image_send_failed"
                log_image_backend_unusable(
                    bot_id,
                    op,
                    backend.label,
                    group_id,
                    body_text,
                    has_more=still_retrying,
                )
                if issue == "upstream_error":
                    if upstream_error_visible_to_user(body_text):
                        await matcher.finish(
                            optional_message_at_user(
                                reply_at,
                                user_failure_reply(body_text, vague_reply=DRAW_VAGUE_REPLY),
                            )
                        )
                        return True
                    if upstream_error_should_skip_backend(body_text):
                        skip_backend = True
                        break
                    if has_more_opts:
                        continue
                    break
                if has_more_opts:
                    continue
                break
            record_draw_failure(classify_http_failure(status, body_text))
            if http_status_should_skip_backend(status) or upstream_error_should_skip_backend(body_text):
                skip_backend = True
                if op == "edits" and http_status_edits_unsupported(status) and edits_abort_holder is not None:
                    edits_abort_holder[0] = True
                if still_retrying:
                    log_rate_limited(
                        logger,
                        "info",
                        "draw.fallback",
                        "Bot [{}] got status [{}] from backend [{}] while drawing [{}] in group [{}], "
                        "trying the next backend",
                        bot_id,
                        status,
                        backend.label,
                        op,
                        group_id,
                    )
                else:
                    log_rate_limited(
                        logger,
                        "warning",
                        "draw.attempt_failed",
                        "Bot [{}] failed to [{}] in group [{}] via backend [{}] with status [{}]",
                        bot_id,
                        op,
                        group_id,
                        backend.label,
                        status,
                    )
                break
            if status == 400 and is_explicit_safety_rejection(body_text):
                await matcher.finish(
                    optional_message_at_user(
                        reply_at,
                        user_failure_reply(body_text, vague_reply=DRAW_VAGUE_REPLY),
                    )
                )
                return True
            if status == 400 and http_body_rejects_response_format(body_text):
                skip_backend = True
                if still_retrying:
                    log_rate_limited(
                        logger,
                        "info",
                        "draw.fallback",
                        "Bot [{}] backend [{}] rejected the response format while drawing [{}] in group [{}], "
                        "trying the next backend",
                        bot_id,
                        backend.label,
                        op,
                        group_id,
                    )
                break
            if http_status_should_try_next_param(status) and has_more_opts:
                log_rate_limited(
                    logger,
                    "info",
                    "draw.fallback",
                    "Bot [{}] got status [{}] from backend [{}] while drawing [{}] in group [{}], "
                    "trying the next params",
                    bot_id,
                    status,
                    backend.label,
                    op,
                    group_id,
                )
                continue
            if still_retrying:
                log_rate_limited(
                    logger,
                    "info",
                    "draw.fallback",
                    "Bot [{}] got status [{}] from backend [{}] while drawing [{}] in group [{}], "
                    "trying the next route",
                    bot_id,
                    status,
                    backend.label,
                    op,
                    group_id,
                )
            else:
                log_rate_limited(
                    logger,
                    "warning",
                    "draw.attempt_failed",
                    "Bot [{}] failed to [{}] in group [{}] via backend [{}] with status [{}]",
                    bot_id,
                    op,
                    group_id,
                    backend.label,
                    status,
                )
            break
        if skip_backend:
            continue
        if edits_abort_holder is not None and edits_abort_holder[0]:
            break
    return False


async def finish_draw_failure(
    matcher,
    user_id: int,
    last_body: str,
    *,
    at_user_id: int | None = _AT_USER_UNSET,
    last_status: int | None = None,
) -> None:
    # 线路用尽：失败计入总量/网关，不写伪提供方名
    record_draw_stats(ok=False, gateway="manual", source="plugin")
    reply_at = resolve_reply_at_user_id(user_id, at_user_id)
    # last_status：与本地扩展签名对齐；社区版失败文案不暴露 HTTP 细节。
    if last_status not in (None, 0, 200):
        logger.info("Draw attempts exhausted for the request, last upstream status [{}]", last_status)
    await matcher.finish(
        optional_message_at_user(
            reply_at,
            user_failure_reply(last_body, vague_reply=DRAW_VAGUE_REPLY),
        )
    )

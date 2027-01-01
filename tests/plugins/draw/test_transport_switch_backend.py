"""传输错误应优先切备线，而不是先耗尽主网关参数重试。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from pallas_plugin_draw.config import ImageApiBackend
from pallas_plugin_draw.draw_attempts import DrawDeadline, run_backend_param_attempts
from pallas_plugin_draw.image_request_options import ImageGenRequestOptions


def _backend(label: str) -> ImageApiBackend:
    return ImageApiBackend(
        base_url=f"https://{label}.example/",
        api_key="k",
        model="m",
        label=label,
    )


async def _run_attempts(
    monkeypatch: pytest.MonkeyPatch,
    backends: list[ImageApiBackend],
    post_request,
    *,
    deadline: DrawDeadline | None = None,
    eof_retry_holder: list[bool] | None = None,
    post_retry_request=None,
):
    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.capped_param_attempts",
        lambda **_kwargs: [
            ImageGenRequestOptions(response_format="b64_json"),
            ImageGenRequestOptions(response_format="url"),
            ImageGenRequestOptions(quality="auto", response_format="b64_json"),
        ],
    )
    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.request_timeout_for_backend_attempt",
        lambda *_a, **_k: 30.0,
    )
    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.reply_from_image_api_json",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.bump_pallas_draw_usage",
        MagicMock(),
    )

    class _Sem:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setattr("pallas_plugin_draw.draw_attempts.image_gen_semaphore", _Sem())
    matcher = MagicMock()
    matcher.finish = AsyncMock()
    ok = await run_backend_param_attempts(
        matcher,
        MagicMock(),
        bot_id=1,
        group_id=2,
        user_id=3,
        usage_key=(2, 3),
        count_usage=False,
        deadline=deadline or DrawDeadline(120.0),
        op="generations",
        backends=backends,
        with_ref_urls=False,
        post_request=post_request,
        last_body_holder=[],
        last_status_holder=[],
        eof_retry_holder=eof_retry_holder,
        post_retry_request=post_retry_request,
    )
    return ok, matcher


@pytest.mark.asyncio
async def test_transport_error_switches_to_next_backend_before_param_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.capped_param_attempts",
        lambda **_kwargs: [
            ImageGenRequestOptions(response_format="b64_json"),
            ImageGenRequestOptions(response_format="url"),
            ImageGenRequestOptions(quality="auto", response_format="b64_json"),
        ],
    )
    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.request_timeout_for_backend_attempt",
        lambda *_a, **_k: 30.0,
    )

    calls: list[str] = []

    async def post_request(
        backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        _timeout: float,
    ) -> tuple[int, str]:
        calls.append(backend.label)
        if backend.label == "primary":
            raise httpx.ReadTimeout("")
        return 200, '{"data":[{"b64_json":"YQ=="}]}'

    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.reply_from_image_api_json",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "pallas_plugin_draw.draw_attempts.bump_pallas_draw_usage",
        MagicMock(),
    )

    class _Sem:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setattr("pallas_plugin_draw.draw_attempts.image_gen_semaphore", _Sem())

    ok = await run_backend_param_attempts(
        MagicMock(),
        MagicMock(),
        bot_id=1,
        group_id=2,
        user_id=3,
        usage_key=(2, 3),
        count_usage=False,
        deadline=DrawDeadline(120.0),
        op="generations",
        backends=[_backend("primary"), _backend("fallback-0")],
        with_ref_urls=False,
        post_request=post_request,
        last_body_holder=[],
        last_status_holder=[],
    )
    assert ok is True
    assert calls == ["primary", "fallback-0"]


@pytest.mark.asyncio
async def test_http_500_eof_retries_once_within_remaining_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    deadline = DrawDeadline(120.0)
    timeouts: list[float] = []

    async def post_request(
        _backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        timeout_cap: float,
    ) -> tuple[int, str]:
        timeouts.append(timeout_cap)
        if len(timeouts) == 1:
            deadline.end = time.monotonic() + 2.0
            return 500, "EOF"
        return 200, '{"data":[{"b64_json":"image"}]}'

    ok, _ = await _run_attempts(
        monkeypatch,
        [_backend("primary")],
        post_request,
        deadline=deadline,
    )

    assert ok is True
    assert len(timeouts) == 2
    assert timeouts[1] <= 2.0


@pytest.mark.asyncio
async def test_transport_eof_retry_is_global_and_backup_quota_skips_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def post_request(
        backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        _timeout: float,
    ) -> tuple[int, str]:
        calls.append(backend.label)
        if backend.label == "primary" and calls.count("primary") == 1:
            raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
        if backend.label == "primary":
            return 500, "EOF"
        if backend.label == "fallback-0":
            return 400, (
                '{"error":{"message":"moderation check failed: insufficient quota","code":"insufficient_quota"}}'
            )
        return 200, '{"data":[{"b64_json":"image"}]}'

    ok, _ = await _run_attempts(
        monkeypatch,
        [_backend("primary"), _backend("fallback-0"), _backend("fallback-1")],
        post_request,
    )

    assert ok is True
    assert calls == ["primary", "primary", "fallback-0", "fallback-1"]


@pytest.mark.asyncio
async def test_explicit_safety_400_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def post_request(
        _backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        _timeout: float,
    ) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        return 400, '{"error":{"message":"内容违规，请修改提示词","code":"content_policy_violation"}}'

    ok, matcher = await _run_attempts(monkeypatch, [_backend("primary")], post_request)

    assert ok is True
    assert calls == 1
    matcher.finish.assert_awaited_once()


@pytest.mark.asyncio
async def test_response_format_400_falls_back_without_safety_finish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    async def post_request(
        backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        _timeout: float,
    ) -> tuple[int, str]:
        calls.append(backend.label)
        if backend.label == "primary":
            return (
                400,
                '{"error":{"message":"response_format is not allowed for this model","param":"response_format"}}',
            )
        return 200, '{"data":[{"b64_json":"image"}]}'

    ok, matcher = await _run_attempts(
        monkeypatch,
        [_backend("primary"), _backend("fallback")],
        post_request,
    )

    assert ok is True
    assert calls == ["primary", "fallback"]
    matcher.finish.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_moderation_visible_400_uses_next_param(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    async def post_request(
        _backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        _timeout: float,
    ) -> tuple[int, str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return 400, '{"error":{"message":"This request is not allowed for this model","code":"invalid_prompt"}}'
        return 200, '{"data":[{"b64_json":"image"}]}'

    ok, matcher = await _run_attempts(monkeypatch, [_backend("primary")], post_request)

    assert ok is True
    assert calls == 2
    matcher.finish.assert_not_awaited()


@pytest.mark.asyncio
async def test_auto_cffi_eof_retries_once_via_httpx_with_draw_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from pallas_plugin_draw.image_api import post_generations_with_transport

    cffi_post = AsyncMock(side_effect=OSError("curl: (18) end of response with bytes missing"))
    httpx_post = AsyncMock(return_value=(200, '{"data":[{"b64_json":"image"}]}'))
    retry_calls: list[str] = []
    monkeypatch.setattr("pallas_plugin_draw.image_api.effective_http_transport", lambda: "auto")
    monkeypatch.setattr(
        "pallas_plugin_draw.image_api.image_gen_config",
        SimpleNamespace(tls_impersonate="chrome", request_timeout=180.0),
    )
    monkeypatch.setattr("pallas_plugin_draw.image_api.curl_cffi_post_generations", cffi_post)
    monkeypatch.setattr("pallas_plugin_draw.image_api.httpx_post_generations", httpx_post)

    async def post_request(
        _backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        timeout_cap: float,
    ) -> tuple[int, str]:
        return await post_generations_with_transport(
            MagicMock(), "https://example.test", {}, {}, req_timeout_cap=timeout_cap
        )

    async def post_retry_request(
        _backend: ImageApiBackend,
        _opts: ImageGenRequestOptions,
        timeout_cap: float,
    ) -> tuple[int, str]:
        retry_calls.append("httpx")
        return await post_generations_with_transport(
            MagicMock(),
            "https://example.test",
            {},
            {},
            req_timeout_cap=timeout_cap,
            eof_retry=True,
        )

    ok, _ = await _run_attempts(
        monkeypatch,
        [_backend("primary")],
        post_request,
        post_retry_request=post_retry_request,
    )

    assert ok is True
    assert retry_calls == ["httpx"]
    cffi_post.assert_awaited_once()
    httpx_post.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("status,expected", [(401, "auth_failed"), (429, "rate_limited"), (503, "provider_unavailable")])
async def test_terminal_http_failure_retains_safe_reason(monkeypatch, status, expected):
    from pallas_plugin_draw.draw_route_observation import current_draw_failure, draw_route_observation

    async def post_request(*_args):
        return status, '{"error":{"message":"SECRET private body"}}'

    metadata = {}
    token = draw_route_observation.set(metadata)
    try:
        ok, _ = await _run_attempts(monkeypatch, [_backend("primary")], post_request)
        assert not ok
        assert current_draw_failure() == expected
        assert metadata["last_http_status"] == str(status)
        assert "SECRET" not in str(metadata)
    finally:
        draw_route_observation.reset(token)


async def test_invalid_success_response_fails_generation_stage(monkeypatch):
    from pallas_plugin_draw import draw_progress as dp
    from pallas_plugin_draw import image_api

    notify = AsyncMock()
    monkeypatch.setattr(dp.platform, "progress_local_draw_observation", notify, raising=False)
    token = dp.archive_identity.set((1, "test", 1.0))

    async def post(*args):
        monkeypatch.setattr(
            "pallas_plugin_draw.draw_attempts.reply_from_image_api_json", image_api.reply_from_image_api_json
        )
        return 200, '{"data":[{"b64_json":"YQ=="}]}'

    try:
        ok, _ = await _run_attempts(monkeypatch, [_backend("primary")], post)
        assert not ok
        statuses = [c.kwargs["status"] for c in notify.await_args_list if c.kwargs["stage"] == "draw_generation"]
        assert statuses and "failed" in statuses and "completed" not in statuses
    finally:
        dp.archive_identity.reset(token)

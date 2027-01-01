from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from nonebot.adapters.onebot.v11 import GroupMessageEvent, Message
from nonebot.exception import FinishedException


def _make_event(
    *,
    body: str = "牛牛画画",
    self_id: int = 123,
    time: int = 1,
    group_id: int = 1,
    user_id: int = 2,
    message_id: int = 3,
) -> GroupMessageEvent:
    return GroupMessageEvent.model_construct(
        time=time,
        self_id=self_id,
        post_type="message",
        message_type="group",
        sub_type="normal",
        user_id=user_id,
        group_id=group_id,
        message_id=message_id,
        message=Message(body),
        raw_message=body,
        reply=None,
    )


@pytest.mark.asyncio
async def test_draw_handle_skips_claim_when_backend_missing(monkeypatch):
    from pallas_plugin_draw import draw as mod

    called = False

    async def fake_claim(*_args, **_kwargs) -> bool:
        nonlocal called
        called = True
        return True

    async def fake_finish(*_args, **_kwargs):
        raise FinishedException

    monkeypatch.setattr(mod, "draw_group_allowed", lambda _gid: True)
    monkeypatch.setattr(mod, "draw_group_cooldown_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(
        mod, "active_image_gen_settings", lambda: SimpleNamespace(api_backends=list)
    )
    monkeypatch.setattr(mod, "try_claim_group_message_once", fake_claim)
    monkeypatch.setattr(mod.pallas_draw, "finish", fake_finish)

    with pytest.raises(FinishedException):
        await mod.pallas_draw_handle(
            SimpleNamespace(self_id="123"), _make_event(), Message("")
        )

    assert called is False


@pytest.mark.asyncio
async def test_draw_handle_skips_claim_when_prompt_and_refs_empty(monkeypatch):
    from pallas_plugin_draw import draw as mod
    from pallas_plugin_draw.config import ImageApiBackend

    called = False

    async def fake_claim(*_args, **_kwargs) -> bool:
        nonlocal called
        called = True
        return True

    async def fake_finish(*_args, **_kwargs):
        raise FinishedException

    backend = ImageApiBackend(
        base_url="https://api.example.com/",
        api_key="sk-test",
        model="m",
        label="primary",
    )

    monkeypatch.setattr(mod, "draw_group_allowed", lambda _gid: True)
    monkeypatch.setattr(mod, "draw_group_cooldown_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(
        mod,
        "active_image_gen_settings",
        lambda: SimpleNamespace(api_backends=lambda: [backend]),
    )
    monkeypatch.setattr(mod, "draw_should_count_usage", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod, "SUPERUSER", AsyncMock(return_value=False))
    monkeypatch.setattr(mod, "try_claim_group_message_once", fake_claim)
    monkeypatch.setattr(mod.pallas_draw, "finish", fake_finish)

    with pytest.raises(FinishedException):
        await mod.pallas_draw_handle(
            SimpleNamespace(self_id="123"), _make_event(), Message("")
        )

    assert called is False


@pytest.mark.asyncio
async def test_draw_handle_skips_entire_command_when_message_scrub_blocked(monkeypatch):
    from pallas_plugin_draw import draw as mod
    from pallas_plugin_draw.config import ImageApiBackend

    called = False
    sent = False

    async def fake_claim(*_args, **_kwargs) -> bool:
        nonlocal called
        called = True
        return True

    async def fake_send(*_args, **_kwargs):
        nonlocal sent
        sent = True

    backend = ImageApiBackend(
        base_url="https://api.example.com/",
        api_key="sk-test",
        model="m",
        label="primary",
    )

    monkeypatch.setattr(mod, "draw_group_allowed", lambda _gid: True)
    monkeypatch.setattr(mod, "draw_group_cooldown_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(
        mod,
        "active_image_gen_settings",
        lambda: SimpleNamespace(api_backends=lambda: [backend]),
    )
    monkeypatch.setattr(mod, "draw_should_count_usage", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod, "SUPERUSER", AsyncMock(return_value=False))
    monkeypatch.setattr(
        mod, "is_message_scrub_blocked_async", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(mod, "try_claim_group_message_once", fake_claim)
    monkeypatch.setattr(mod.pallas_draw, "send", fake_send)

    monkeypatch.setattr(mod, "observe_local_draw", AsyncMock())
    await mod.pallas_draw_handle(
        SimpleNamespace(self_id="123"),
        _make_event(body="牛牛画画 badword"),
        Message("badword"),
    )

    assert called is False
    assert sent is False
    begin, finish = mod.observe_local_draw.await_args_list
    assert begin.kwargs["user_request"] == "badword"
    assert begin.args[1] == finish.args[1]
    assert finish.kwargs["failure_class"] == "local_content_rejected"


@pytest.mark.asyncio
async def test_draw_handle_same_bot_duplicate_event_only_cheers_once(monkeypatch):
    from collections import deque
    from pallas.core.platform.multi_bot import dedup
    from pallas.core.platform.shard.registry import config as shard_cfg
    from pallas_plugin_draw import draw as mod
    from pallas_plugin_draw.config import ImageApiBackend

    backend = ImageApiBackend(
        base_url="https://api.example.com/",
        api_key="sk-test",
        model="m",
        label="primary",
    )
    event = _make_event(
        body="牛牛画画 小羊",
        self_id=2927116873,
        time=1780560720,
        group_id=934988865,
        user_id=1581408000,
        message_id=1001,
    )
    sent: list[str] = []
    queued: list[str] = []

    async def fake_send(message):
        sent.append(str(message))

    async def fake_run_queued(*_args, reservation, **_kwargs):
        reservation.started = True
        await reservation.cleanup(image_sent=True)

    import asyncio
    create_task = asyncio.create_task
    tasks = []

    def fake_create_task(coro, *, name=None):
        queued.append(name or "task")
        task = create_task(coro, name=name)
        tasks.append(task)
        return task

    monkeypatch.setattr(dedup, "_group_message_once_keys", set())
    monkeypatch.setattr(dedup, "_group_message_once_order", deque())
    monkeypatch.setattr(shard_cfg, "is_sharding_active", lambda: False)
    monkeypatch.setattr(mod, "draw_group_allowed", lambda _gid: True)
    monkeypatch.setattr(mod, "draw_group_cooldown_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(
        mod,
        "active_image_gen_settings",
        lambda: SimpleNamespace(api_backends=lambda: [backend]),
    )
    monkeypatch.setattr(mod, "draw_should_count_usage", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod, "SUPERUSER", AsyncMock(return_value=False))
    monkeypatch.setattr(mod, "acquire_draw_pending_slot", AsyncMock(return_value=mod.DrawPendingSlot(False)))
    monkeypatch.setattr(mod, "consume_draw_group_cooldown", AsyncMock())
    monkeypatch.setattr(mod, "run_pallas_draw_queued", fake_run_queued)
    monkeypatch.setattr(mod.asyncio, "create_task", fake_create_task)
    monkeypatch.setattr(mod.pallas_draw, "send", fake_send)

    await mod.pallas_draw_handle(
        SimpleNamespace(self_id="2927116873"), event, Message("小羊")
    )
    await mod.pallas_draw_handle(
        SimpleNamespace(self_id="2927116873"), event, Message("小羊")
    )

    await asyncio.gather(*tasks)
    assert sent == ["欢呼吧！"]
    assert queued == ["pallas_draw:934988865:1581408000"]


@pytest.mark.asyncio
async def test_draw_handle_same_body_different_time_cheers_twice(monkeypatch):
    from collections import deque
    from pallas.core.platform.multi_bot import dedup
    from pallas.core.platform.shard.registry import config as shard_cfg
    from pallas_plugin_draw import draw as mod
    from pallas_plugin_draw.config import ImageApiBackend

    backend = ImageApiBackend(
        base_url="https://api.example.com/",
        api_key="sk-test",
        model="m",
        label="primary",
    )
    sent: list[str] = []
    queued: list[str] = []

    async def fake_send(message):
        sent.append(str(message))

    async def fake_run_queued(*_args, reservation, **_kwargs):
        reservation.started = True
        await reservation.cleanup(image_sent=True)

    import asyncio
    create_task = asyncio.create_task
    tasks = []

    def fake_create_task(coro, *, name=None):
        queued.append(name or "task")
        task = create_task(coro, name=name)
        tasks.append(task)
        return task

    monkeypatch.setattr(dedup, "_group_message_once_keys", set())
    monkeypatch.setattr(dedup, "_group_message_once_order", deque())
    monkeypatch.setattr(shard_cfg, "is_sharding_active", lambda: False)
    monkeypatch.setattr(mod, "draw_group_allowed", lambda _gid: True)
    monkeypatch.setattr(mod, "draw_group_cooldown_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(
        mod,
        "active_image_gen_settings",
        lambda: SimpleNamespace(api_backends=lambda: [backend]),
    )
    monkeypatch.setattr(mod, "draw_should_count_usage", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(mod, "SUPERUSER", AsyncMock(return_value=False))
    monkeypatch.setattr(mod, "acquire_draw_pending_slot", AsyncMock(return_value=mod.DrawPendingSlot(False)))
    monkeypatch.setattr(mod, "consume_draw_group_cooldown", AsyncMock())
    monkeypatch.setattr(mod, "run_pallas_draw_queued", fake_run_queued)
    monkeypatch.setattr(mod.asyncio, "create_task", fake_create_task)
    monkeypatch.setattr(mod.pallas_draw, "send", fake_send)

    event_a = _make_event(
        body="牛牛画画 小羊",
        self_id=2927116873,
        time=1780560720,
        group_id=934988865,
        user_id=1581408000,
        message_id=1001,
    )
    event_b = _make_event(
        body="牛牛画画 小羊",
        self_id=2927116873,
        time=1780560780,
        group_id=934988865,
        user_id=1581408000,
        message_id=1002,
    )

    await mod.pallas_draw_handle(
        SimpleNamespace(self_id="2927116873"), event_a, Message("小羊")
    )
    await mod.pallas_draw_handle(
        SimpleNamespace(self_id="2927116873"), event_b, Message("小羊")
    )

    await asyncio.gather(*tasks)
    assert sent == ["欢呼吧！", "欢呼吧！"]
    assert len(queued) == 2

@pytest.fixture
def observed_draw(monkeypatch):
    from weakref import WeakValueDictionary

    from pallas.api import platform
    from pallas_plugin_draw import draw as mod

    events = []

    async def begin(request_id, **identity):
        events.append(("begin", request_id, identity))

    async def finish(request_id, **identity):
        events.append(("finish", request_id, identity))

    monkeypatch.setattr(platform, "begin_local_draw_observation", begin, raising=False)
    monkeypatch.setattr(platform, "finish_local_draw_observation", finish, raising=False)
    monkeypatch.setattr(
        mod,
        "resolve_draw_quota",
        lambda **_: SimpleNamespace(
            block_message=None,
            count_usage=True,
            paid_credit=False,
        ),
    )
    monkeypatch.setattr(mod, "pallas_draw_usage_today", lambda _: 0)
    monkeypatch.setattr(mod, "refund_draw_group_cooldown", AsyncMock())
    monkeypatch.setattr(mod, "release_draw_pending_slot", AsyncMock())
    monkeypatch.setattr(mod, "pallas_draw_user_locks", WeakValueDictionary())
    matcher = SimpleNamespace(send=AsyncMock(), finish=AsyncMock(side_effect=FinishedException))
    return mod, matcher, events


async def _run_observed(mod, matcher):
    await mod.run_pallas_draw_queued(
        matcher, 123, (456, 789), True, False, 789, "private prompt", ["https://example.test/private-image"],
        reservation=mod.DrawQueueReservation(mod.DrawPendingSlot(False), 456, object()),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [True, False])
async def test_direct_draw_observation_terminal_result(observed_draw, monkeypatch, result):
    mod, matcher, events = observed_draw

    async def gateway(*args):
        assert len(events) == 1  # first display row exists before actual gateway work
        if result:
            await matcher.send("image")
        return result

    monkeypatch.setattr(mod, "pallas_draw_execute", gateway)
    await _run_observed(mod, matcher)
    assert [event[0] for event in events] == ["begin", "finish"]
    begin, finish = events
    assert begin[1] == finish[1]
    assert begin[2]["bot_id"] == "123"
    assert begin[2]["group_id"] == 456 and begin[2]["user_id"] == 789
    assert finish[2]["start_time"] == begin[2]["start_time"]
    assert finish[2]["succeeded"] is result
    assert finish[2]["failure_class"] == (None if result else "task_failed")
    assert "private" not in str(events)
    assert mod.refund_draw_group_cooldown.await_count == (0 if result else 1)
    mod.release_draw_pending_slot.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_draw_observer_receives_only_original_user_words(observed_draw, monkeypatch):
    from pallas.api import platform

    mod, matcher, events = observed_draw

    async def begin(request_id, *, user_request=None, **identity):
        events.append(("begin", request_id, identity))
        assert user_request == "private prompt"

    monkeypatch.setattr(platform, "begin_local_draw_observation", begin)
    monkeypatch.setattr(mod, "pallas_draw_execute", AsyncMock(return_value=True))
    await _run_observed(mod, matcher)
    assert [event[0] for event in events] == ["begin", "finish"]
    assert "private" not in str(events)
    assert events[1][2]["succeeded"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "exception", "finished", "cancelled"])
async def test_draw_observation_preserves_exception_and_cleanup(observed_draw, monkeypatch, failure):
    import asyncio

    mod, matcher, events = observed_draw
    err = {
        "timeout": mod.DrawTotalTimeoutError(),
        "exception": RuntimeError("private upstream detail"),
        "finished": FinishedException(),
        "cancelled": asyncio.CancelledError(),
    }[failure]
    monkeypatch.setattr(mod, "pallas_draw_execute", AsyncMock(side_effect=err))
    if failure in {"timeout", "finished", "cancelled"}:
        with pytest.raises(type(err) if failure != "timeout" else FinishedException):
            await _run_observed(mod, matcher)
    else:
        await _run_observed(mod, matcher)
    assert [event[0] for event in events] == ["begin", "finish"]
    assert events[-1][2]["succeeded"] is False
    assert events[-1][2]["failure_class"] == ({"exception": "internal_error", "finished": "task_failed"}.get(failure, failure))
    assert "private" not in str(events[-1])
    assert matcher.finish.await_count == (1 if failure == "timeout" else 0)
    assert matcher.send.await_count == (1 if failure == "exception" else 0)
    mod.refund_draw_group_cooldown.assert_awaited_once()
    mod.release_draw_pending_slot.assert_awaited_once()


@pytest.mark.asyncio
async def test_draw_observation_quota_rejection_and_older_bot(observed_draw, monkeypatch):
    from pallas.api import platform

    mod, matcher, events = observed_draw
    execute = AsyncMock(return_value=True)
    monkeypatch.setattr(mod, "pallas_draw_execute", execute)
    monkeypatch.setattr(mod, "resolve_draw_quota", lambda **_: SimpleNamespace(block_message="quota"))
    await _run_observed(mod, matcher)
    assert not events
    execute.assert_not_awaited()
    monkeypatch.delattr(platform, "begin_local_draw_observation")
    monkeypatch.delattr(platform, "finish_local_draw_observation")
    monkeypatch.setattr(
        mod,
        "resolve_draw_quota",
        lambda **_: SimpleNamespace(
            block_message=None,
            count_usage=False,
            paid_credit=False,
        ),
    )
    await _run_observed(mod, matcher)
    execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_draw_observation_storage_failure_does_not_change_delivery(observed_draw, monkeypatch):
    from pallas.api import platform

    mod, matcher, events = observed_draw
    begin = AsyncMock(side_effect=OSError("private storage path"))
    finish = AsyncMock(side_effect=OSError("private storage path"))
    monkeypatch.setattr(platform, "begin_local_draw_observation", begin)
    monkeypatch.setattr(platform, "finish_local_draw_observation", finish)
    execute = AsyncMock(return_value=True)
    monkeypatch.setattr(mod, "pallas_draw_execute", execute)
    await _run_observed(mod, matcher)
    execute.assert_awaited_once()
    begin.assert_awaited_once()
    finish.assert_awaited_once()  # can reconstruct terminal with original identity
    assert begin.await_args.args == finish.await_args.args
    assert begin.await_args.kwargs["start_time"] == finish.await_args.kwargs["start_time"]
    mod.refund_draw_group_cooldown.assert_not_awaited()
    mod.release_draw_pending_slot.assert_awaited_once()


@pytest.mark.asyncio
async def test_draw_observation_stall_does_not_block_delivery(observed_draw, monkeypatch):
    import asyncio

    from pallas.api import platform

    mod, matcher, events = observed_draw

    async def stall(request_id, **identity):
        events.append((request_id, identity))
        await asyncio.Event().wait()

    begin = AsyncMock(side_effect=stall)
    finish = AsyncMock(side_effect=stall)
    monkeypatch.setattr(platform, "begin_local_draw_observation", begin)
    monkeypatch.setattr(platform, "finish_local_draw_observation", finish)

    async def send(*args):
        await matcher.send("image")
        return True

    execute = AsyncMock(side_effect=send)
    monkeypatch.setattr(mod, "pallas_draw_execute", execute)
    await asyncio.wait_for(_run_observed(mod, matcher), timeout=3)
    execute.assert_awaited_once()
    matcher.send.assert_awaited_once_with("image")
    begin.assert_awaited_once()
    finish.assert_awaited_once()
    assert begin.await_args.args == finish.await_args.args
    assert finish.await_args.kwargs["succeeded"] is True
    mod.refund_draw_group_cooldown.assert_not_awaited()
    mod.release_draw_pending_slot.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["begin", "finish"])
async def test_draw_observation_external_cancellation_propagates(observed_draw, monkeypatch, operation):
    import asyncio

    from pallas.api import platform

    mod, matcher, events = observed_draw
    entered = asyncio.Event()

    async def stall(request_id, **identity):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(platform, f"{operation}_local_draw_observation", stall)

    async def send(*args):
        await matcher.send("image")
        return True

    execute = AsyncMock(side_effect=send)
    monkeypatch.setattr(mod, "pallas_draw_execute", execute)
    task = asyncio.create_task(_run_observed(mod, matcher))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert execute.await_count == (1 if operation == "finish" else 0)
    assert matcher.send.await_count == (1 if operation == "finish" else 0)
    assert mod.refund_draw_group_cooldown.await_count == (0 if operation == "finish" else 1)
    mod.release_draw_pending_slot.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("send_ok", [True, False])
async def test_draw_gateway_fallback_real_ledger_and_send(observed_draw, monkeypatch, tmp_path, send_ok):
    import base64
    import json

    import httpx
    from pallas.api import platform

    observation = pytest.importorskip("pallas.core.platform.ai_callback.local_draw_observation")
    from pallas.core.platform.ai_callback import media_task_ledger as ledger
    from pallas_plugin_draw import draw_attempts, image_api, plugin_gateway
    from pallas_plugin_draw.config import ImageApiBackend

    mod, matcher, _events = observed_draw
    monkeypatch.setattr(platform, "begin_local_draw_observation", observation.begin_local_draw_observation)
    monkeypatch.setattr(platform, "finish_local_draw_observation", observation.finish_local_draw_observation)
    storage = tmp_path / "media.json"
    monkeypatch.setattr(ledger, "media_task_store_path", lambda: storage)
    monkeypatch.setattr(ledger, "_is_work_process", lambda: False)
    monkeypatch.setattr(
        type(mod.image_gen_config),
        "api_backends",
        lambda _self: [
            ImageApiBackend(base_url=f"https://{name}.example/", api_key="private-key", model=f"model-{name}", label=name, provider_id=f"provider-{name}")
            for name in ("primary", "fallback")
        ],
    )
    monkeypatch.setattr(
        plugin_gateway,
        "resolve_reference_urls_for_upstream",
        AsyncMock(
            return_value=SimpleNamespace(inline_urls=[], failed_tokens=[]),
        ),
    )
    monkeypatch.setattr(image_api, "schedule_persist_generated_draw", lambda *_: None)
    monkeypatch.setattr(draw_attempts, "apply_usage_after_success", AsyncMock())
    monkeypatch.setattr(draw_attempts, "record_draw_stats_for_backend", lambda *_a, **_kw: None)
    monkeypatch.setattr(draw_attempts, "record_draw_stats", lambda *_a, **_kw: None)
    calls = []
    request_id = None
    generated = b"\x89PNG\r\n\x1a\n" + bytes(2048)

    async def post(_client, url, *_args, **_kwargs):
        nonlocal request_id
        calls.append(url)
        row = ledger.list_media_tasks(bot_id=123, group_id=456, capability="draw", state="active")
        assert row["count"] == 1
        if request_id is None:
            request_id = row["items"][0]["request_id"]
        else:
            assert row["items"][0]["request_id"] == request_id
        if len(calls) == 1:
            raise httpx.ReadTimeout("private upstream")
        return 200, json.dumps({"model": "model-reported", "data": [{"b64_json": base64.b64encode(generated).decode()}]})

    monkeypatch.setattr(plugin_gateway, "post_generations_with_transport", post)
    if send_ok:
        await _run_observed(mod, matcher)
    else:
        matcher.send.side_effect = RuntimeError("private adapter exception")
        with pytest.raises(FinishedException):
            await _run_observed(mod, matcher)
    assert len(calls) == 2  # gateway fallback, one observation per actual request
    matcher.send.assert_awaited_once()
    assert any(seg.type == "image" for seg in matcher.send.await_args.args[0])
    expected_state = "succeeded" if send_ok else "failed"
    row = ledger.list_media_tasks(bot_id=123, group_id=456, capability="draw", state=expected_state)
    assert row["count"] == 1 and row["items"][0]["request_id"] == request_id
    detail = ledger.get_media_task(request_id, bot_id=123, group_id=456)
    assert detail["user_id"] == 789 and detail["state"] == expected_state
    assert "private" not in storage.read_text()
    assert not detail.get("callback_received_at")
    # New Bot records first/last attempt and confirmed returned image independently of delivery.
    import inspect
    if "routing" in inspect.signature(observation.finish_local_draw_observation).parameters:
        info = detail["details"]
        assert info["requested_model"] == "model-primary"
        assert info["requested_gateway"] == "primary"
        assert info["last_model"] == "model-fallback"
        assert info["last_provider"] == "provider-fallback"
        assert info["processed_gateway"] == "fallback"
        assert info["response_model"] == "model-reported"
        assert info["route_fallback"] is True
        assert info.get("delivered_gateway") == ("fallback" if send_ok else None)
    assert ledger.list_media_tasks(bot_id=124, capability="draw")["count"] == 0

@pytest.fixture
def queued_handler(monkeypatch):
    import asyncio
    from pallas_plugin_draw import draw as mod, runtime_state
    from pallas_plugin_draw.config import get_draw_config, ImageApiBackend

    old_config = get_draw_config()
    mod.image_gen_config.reload(old_config.model_copy(update={"pallas_image_draw_max_pending": 1}))
    monkeypatch.setattr(runtime_state, "_draw_pending", 0)
    monkeypatch.setattr(mod, "draw_group_allowed", lambda _: True)
    monkeypatch.setattr(mod, "draw_group_cooldown_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(mod, "is_message_scrub_blocked_async", AsyncMock(return_value=False))
    monkeypatch.setattr(mod, "active_image_gen_settings", lambda: SimpleNamespace(api_backends=lambda: [
        ImageApiBackend(base_url="https://example.test/", api_key="private-key", model="m", label="m")
    ]))
    monkeypatch.setattr(mod, "draw_should_count_usage", lambda *_: False)
    monkeypatch.setattr(mod, "SUPERUSER", AsyncMock(return_value=False))
    monkeypatch.setattr(mod, "pallas_draw_usage_today", lambda _: 0)
    monkeypatch.setattr(mod, "resolve_draw_quota", lambda **_: SimpleNamespace(
        block_message=None, count_usage=False, paid_credit=False
    ))
    monkeypatch.setattr(mod, "try_claim_group_message_once", AsyncMock(return_value=True))
    monkeypatch.setattr(mod, "try_begin_group_owned_gate", AsyncMock(return_value=True))
    monkeypatch.setattr(mod, "consume_draw_group_cooldown", AsyncMock(return_value=object()))
    monkeypatch.setattr(mod, "refund_draw_group_cooldown", AsyncMock())
    monkeypatch.setattr(mod.pallas_draw, "send", AsyncMock())
    monkeypatch.setattr(mod.pallas_draw, "finish", AsyncMock(side_effect=FinishedException))
    monkeypatch.setattr(mod, "observe_local_draw", AsyncMock())
    monkeypatch.setattr(mod, "pallas_draw_user_locks", {})
    monkeypatch.setattr(mod, "pallas_draw_execute", AsyncMock(return_value=True))
    tasks = []
    create_task = asyncio.create_task
    def spawn(coro, *, name=None):
        task = create_task(coro, name=name)
        tasks.append(task)
        return task
    monkeypatch.setattr(mod.asyncio, "create_task", spawn)

    async def handle():
        await mod.pallas_draw_handle(SimpleNamespace(self_id="123"), _make_event(), Message("小羊"))

    yield mod, runtime_state, handle, tasks
    mod.image_gen_config.reload(old_config)


@pytest.mark.asyncio
async def test_pending_owner_rejection_releases_slot(queued_handler):
    mod, runtime, handle, tasks = queued_handler
    mod.try_begin_group_owned_gate.return_value = False
    await handle()
    assert runtime._draw_pending == 0
    mod.consume_draw_group_cooldown.assert_not_awaited()
    mod.try_begin_group_owned_gate.return_value = True
    await handle()
    await tasks[0]
    assert runtime._draw_pending == 0
    mod.pallas_draw_execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["full", "consume", "confirm", "create", "prestart_cancel", "running_cancel", "quota", "execute", "refund"])
async def test_pending_faults_release_slot(queued_handler, monkeypatch, stage):
    import asyncio

    mod, runtime, handle, tasks = queued_handler
    original_send = mod.pallas_draw.send
    original_create = asyncio.create_task
    consumed = mod.consume_draw_group_cooldown
    preexisting = None
    if stage == "full":
        preexisting = await runtime.acquire_draw_pending_slot()
        with pytest.raises(FinishedException):
            await handle()
        original_send.assert_not_awaited()
        assert runtime._draw_pending == 1
        await runtime.release_draw_pending_slot(preexisting)
    elif stage in {"consume", "confirm", "create"}:
        if stage == "consume":
            consumed.side_effect = RuntimeError("private")
        elif stage == "confirm":
            original_send.side_effect = RuntimeError("private")
        else:
            def refuse(*args, **kwargs):
                raise RuntimeError("private")
            monkeypatch.setattr(asyncio, "create_task", refuse)
        with pytest.raises(RuntimeError):
            await handle()
        assert mod.refund_draw_group_cooldown.await_count == (stage != "consume")
        consumed.side_effect = None
        original_send.side_effect = None
        monkeypatch.setattr(asyncio, "create_task", original_create)
    else:
        entered = asyncio.Event()
        if stage == "running_cancel":
            async def execute(*args):
                entered.set()
                await asyncio.Event().wait()
            mod.pallas_draw_execute.side_effect = execute
        elif stage == "quota":
            prior = mod.resolve_draw_quota
            count = 0
            def quota(**kwargs):
                nonlocal count
                count += 1
                return SimpleNamespace(block_message="quota") if count == 2 else prior(**kwargs)
            monkeypatch.setattr(mod, "resolve_draw_quota", quota)
        elif stage == "execute":
            mod.pallas_draw_execute.side_effect = RuntimeError("private")
        elif stage == "refund":
            async def cancel(*args):
                raise asyncio.CancelledError
            mod.pallas_draw_execute.side_effect = cancel
            mod.refund_draw_group_cooldown.side_effect = OSError("private")
        await handle()
        task = tasks[0]
        if stage == "running_cancel":
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
        elif stage == "prestart_cancel":
            task.cancel()
        if stage in {"running_cancel", "prestart_cancel", "refund"}:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
        # Done callback owns cleanup if coroutine never started.
        for _ in range(5):
            await asyncio.sleep(0)
        assert mod.refund_draw_group_cooldown.await_count == 1
        if stage == "prestart_cancel":
            mod.observe_local_draw.assert_not_awaited()
        mod.pallas_draw_execute.side_effect = None
        mod.refund_draw_group_cooldown.side_effect = None
    assert runtime._draw_pending == 0
    next_slot = await runtime.acquire_draw_pending_slot()
    assert next_slot is not None
    assert runtime._draw_pending == 1
    await runtime.release_draw_pending_slot(next_slot)


@pytest.mark.asyncio
async def test_cooldown_owner_prevents_old_refund_after_new_request(monkeypatch):
    from pallas_plugin_draw import draw as mod

    refresh = AsyncMock()
    reset = AsyncMock()
    monkeypatch.setattr(mod, "_draw_cooldown_owners", {})
    monkeypatch.setattr(mod, "GroupConfig", lambda *a, **kw: SimpleNamespace(
        refresh_cooldown=refresh, reset_cooldown=reset,
    ))
    monkeypatch.setattr(mod, "get_command_cooldown_sec", lambda *a: 2)
    older = await mod.consume_draw_group_cooldown(1)
    newer = await mod.consume_draw_group_cooldown(1)
    assert older is not None and newer is not None and older is not newer
    await mod.refund_draw_group_cooldown(1, older)
    reset.assert_not_awaited()
    monkeypatch.setattr(mod, "get_command_cooldown_sec", lambda *a: 0)
    await mod.refund_draw_group_cooldown(1, newer)
    await mod.refund_draw_group_cooldown(1, newer)
    reset.assert_awaited_once()


@pytest.mark.asyncio
async def test_observation_request_logs_correlate_consecutive_tasks(observed_draw, monkeypatch):
    mod, matcher, events = observed_draw
    monkeypatch.setattr(mod, "pallas_draw_execute", AsyncMock(side_effect=[True, False]))
    captured = []
    sink = mod.logger.add(captured.append, format="{message}")
    try:
        await _run_observed(mod, matcher)
        await _run_observed(mod, matcher)
    finally:
        mod.logger.remove(sink)
    first, second = events[0][1], events[2][1]
    assert first != second
    logs = "".join(captured)
    for request_id, result in [(first, "succeeded"), (second, "failed")]:
        assert f"Draw request [{request_id}] started" in logs
        assert f"Draw request [{request_id}] ended result={result}" in logs
    assert "private prompt" not in logs and "private-image" not in logs


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["consume", "confirm"])
async def test_handler_cancelled_during_admission(queued_handler, stage):
    import asyncio

    mod, runtime, handle, tasks = queued_handler
    entered = asyncio.Event()

    async def pause(*args):
        entered.set()
        await asyncio.Event().wait()

    if stage == "consume":
        mod.consume_draw_group_cooldown.side_effect = pause
    else:
        mod.pallas_draw.send.side_effect = pause

    command = asyncio.create_task(handle())
    await asyncio.wait_for(entered.wait(), timeout=1)
    command.cancel()
    with pytest.raises(asyncio.CancelledError):
        await command
    assert runtime._draw_pending == 0
    assert mod.refund_draw_group_cooldown.await_count == (stage == "confirm")
    mod.observe_local_draw.assert_not_awaited()
    mod.pallas_draw_execute.assert_not_awaited()
    next_slot = await runtime.acquire_draw_pending_slot()
    assert next_slot is not None
    await runtime.release_draw_pending_slot(next_slot)


@pytest.mark.asyncio
@pytest.mark.parametrize("exception,result", [("timeout", "timeout"), ("cancelled", "cancelled"), ("failed", "failed")])
async def test_draw_exception_logs_safe_result_before_reply(observed_draw, monkeypatch, exception, result):
    import asyncio

    mod, matcher, events = observed_draw
    error = {
        "timeout": mod.DrawTotalTimeoutError(),
        "cancelled": asyncio.CancelledError(),
        "failed": RuntimeError("private response body"),
    }[exception]
    monkeypatch.setattr(mod, "pallas_draw_execute", AsyncMock(side_effect=error))
    captured = []
    sink = mod.logger.add(captured.append, format="{message}")

    async def reply(*args):
        assert f"Draw request [{events[0][1]}] ended result={result}" in "".join(captured)

    async def finish(*args):
        await reply()
        raise FinishedException

    matcher.send.side_effect = reply
    matcher.finish.side_effect = finish
    try:
        if exception == "cancelled":
            with pytest.raises(asyncio.CancelledError):
                await _run_observed(mod, matcher)
        elif exception == "timeout":
            with pytest.raises(FinishedException):
                await _run_observed(mod, matcher)
        else:
            await _run_observed(mod, matcher)
    finally:
        mod.logger.remove(sink)

    logs = "".join(captured)
    assert f"Draw request [{events[0][1]}] ended result={result}" in logs
    assert "private response body" not in logs and "private-image" not in logs


@pytest.mark.asyncio
async def test_concurrent_draws_across_groups_share_daily_quota(observed_draw, monkeypatch):
    import asyncio

    from pallas_plugin_draw import draw_usage_store

    mod, matcher, _ = observed_draw
    started = asyncio.Event()
    release = asyncio.Event()
    monkeypatch.setattr(draw_usage_store, "_pallas_draw_usage", {})
    monkeypatch.setattr(draw_usage_store, "_loaded", True)
    monkeypatch.setattr(draw_usage_store, "_start_flush_timer", lambda: None)
    monkeypatch.setattr(draw_usage_store, "_usage_dirty", False)
    monkeypatch.setattr(mod, "pallas_draw_usage_today", draw_usage_store.pallas_draw_usage_today)
    monkeypatch.setattr(
        mod,
        "resolve_draw_quota",
        lambda **kw: SimpleNamespace(
            block_message="quota" if kw["usage_today"] >= 2 else None,
            count_usage=True,
            paid_credit=False,
        ),
    )
    draw_usage_store.bump_pallas_draw_usage((1, 789), True)
    calls = []

    async def execute(_matcher, _bot, usage_key, *_args):
        calls.append(usage_key)
        started.set()
        await release.wait()
        draw_usage_store.bump_pallas_draw_usage(usage_key, True)
        return True

    monkeypatch.setattr(mod, "pallas_draw_execute", execute)

    def queue(group):
        return mod.run_pallas_draw_queued(
            matcher,
            123,
            (group, 789),
            True,
            False,
            789,
            "test",
            [],
            reservation=mod.DrawQueueReservation(mod.DrawPendingSlot(False), group),
        )

    first = asyncio.create_task(queue(1))
    await started.wait()
    second = asyncio.create_task(queue(2))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)

    assert calls == [(1, 789)]
    assert draw_usage_store.pallas_draw_usage_today((2, 789)) == 2
    matcher.send.assert_awaited_once()
    assert "quota" in str(matcher.send.await_args)


@pytest.mark.asyncio
async def test_draw_observation_preserves_gateway_terminal_reason(observed_draw, monkeypatch):
    from pallas_plugin_draw.draw_route_observation import record_draw_failure

    mod, matcher, events = observed_draw

    async def gateway(*args):
        record_draw_failure("rate_limited")
        await matcher.finish("failure")

    monkeypatch.setattr(mod, "pallas_draw_execute", gateway)
    with pytest.raises(FinishedException):
        await _run_observed(mod, matcher)
    assert events[-1][2]["failure_class"] == "rate_limited"
    assert events[-1][2]["succeeded"] is False
    assert mod.current_draw_failure() == "task_failed"  # no leak to next request

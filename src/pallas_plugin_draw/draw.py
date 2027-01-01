import asyncio
import inspect
import re
import time
from dataclasses import dataclass
from uuid import uuid4
from weakref import WeakValueDictionary

import httpx
from nonebot import logger, on_command
from nonebot.adapters import Bot
from nonebot.adapters.onebot.v11 import (
    GroupMessageEvent,
    Message,
)
from nonebot.exception import FinishedException
from nonebot.params import CommandArg
from nonebot.permission import SUPERUSER
from pallas.api import platform
from pallas.api.config import GroupConfig
from pallas.api.limits import get_command_cooldown_sec
from pallas.api.perm import group_message_permission_for_command
from pallas.api.platform import (
    try_begin_group_owned_gate,
    try_claim_group_message_once,
)
from pallas.api.safety import (
    is_message_scrub_blocked_async,
)
from pallas.core.foundation.logging import log_rate_limited

from .afdian_bridge import resolve_draw_quota
from .config import active_image_gen_settings, image_gen_config
from .draw_archive import archive_identity
from .draw_attempts import DrawDeadline, DrawTotalTimeoutError
from .draw_progress import Progress, draw_stage, progress
from .draw_route_observation import current_draw_failure, draw_route_observation, record_draw_failure
from .draw_usage_store import pallas_draw_usage_today
from .image_api import CffiRequestsError, message_at_user
from .pallas_reference import character_inputs, is_pallas_character_request, pallas_prompt, pallas_reference_data_url
from .plugin_gateway import run_plugin_gateway_draw
from .replies import DRAW_VAGUE_REPLY
from .runtime_state import DrawPendingSlot, acquire_draw_pending_slot, release_draw_pending_slot

PALLAS_DRAW_COOLDOWN_KEY = "pallas_draw_command"


def extract_image_urls_from_message(msg: Message) -> list[str]:
    urls: list[str] = []
    for seg in msg:
        if seg.type == "image":
            u = seg.data.get("url") or seg.data.get("file") or ""
            if isinstance(u, str) and u.strip():
                urls.append(u.strip())
    return urls


def extract_image_urls_from_messages(*msgs: Message | None) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for msg in msgs:
        if not msg:
            continue
        for url in extract_image_urls_from_message(msg):
            if url in seen:
                continue
            seen.add(url)
            urls.append(url)
    return urls


def dedupe_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def extract_at_user_ids(msg: Message) -> list[int]:
    """从消息中提取所有 at 段的用户 ID。"""
    ids: list[int] = []
    for seg in msg:
        if seg.type == "at":
            uid = seg.data.get("qq")
            if uid is not None:
                try:
                    ids.append(int(uid))
                except (TypeError, ValueError):
                    pass
    return ids


def extract_at_user_ids_from_messages(*msgs: Message | None) -> list[int]:
    ids: list[int] = []
    for msg in msgs:
        if not msg:
            continue
        ids.extend(extract_at_user_ids(msg))
    return ids


_AT_QQ_RE = re.compile(r"@(\d{5,12})")


def extract_at_qq_from_text(text: str) -> tuple[list[int], str]:
    """从纯文本中提取 @QQ号，返回 (QQ号列表, 去除 @QQ 后的文本)。
    为避免直接删除 @QQ 导致相邻词语黏连，
    这里先用空格替换 @QQ，再对连续空白做一次折叠。
    """
    ids = [int(m.group(1)) for m in _AT_QQ_RE.finditer(text)]
    # 先用空格替换所有 @QQ，再将多余空白折叠为单个空格
    cleaned = _AT_QQ_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return ids, cleaned


def qq_avatar_url(user_id: int) -> str:
    """构造 QQ 头像 URL。"""
    return f"https://q.qlogo.cn/g?b=qq&nk={user_id}&s=0"


# 指明头像或佩戴/修改动作才使用头像；「给我画一只猫」仍是纯文字生图。
_AVATAR_OWNER = r"(?P<owner>我自己|你自己|自己|牛牛|我|你)"
_AVATAR_EXPLICIT_RE = re.compile(
    rf"^(?:请|麻烦)?\s*(?:画(?:一下)?\s*)?(?:给|把|用|拿|将|帮)?\s*{_AVATAR_OWNER}(?:的)?头像"
)
_AVATAR_REQUEST_RE = re.compile(
    rf"^(?:请|麻烦)?\s*给\s*{_AVATAR_OWNER}\s*(?:"
    r"戴|加上|添加|换上|换个|换成|改成|改个|贴上|装上|穿上|P上|p上|"
    r"画(?:上|个|一个|一顶|顶|一副|副|一条|条|一对|对)?\s*"
    r"(?:圣诞帽|帽子|帽|眼镜|墨镜|围巾|口罩|耳环|头饰|发饰|皇冠|王冠|蝴蝶结|"
    r"发型|胡子|领结|领带|衣服|外套)"
    r"(?=\s*(?:吧|呀|啊|嘛|啦|呗|哦|好吗|可以吗)?\s*(?:$|[，,。！？!?；;~～])))"
)


def draw_avatar_from_text(text: str, *, user_id: int, bot_id: int) -> int | None:
    match = _AVATAR_EXPLICIT_RE.match(text) or _AVATAR_REQUEST_RE.match(text)
    if match is None:
        return None
    return bot_id if match.group("owner") in {"你", "你自己", "牛牛"} else user_id


def draw_command_at_ids(args: Message, event: GroupMessageEvent) -> list[int]:
    """命令后的 @ 可作头像目标，包括被协议适配器移除的末尾 @bot。"""
    # 原消息可能包含唤醒 @bot；只能读取命令前缀之后的 at，不能把唤醒当作素材。
    original = getattr(event, "original_message", None) or event.get_message()
    found_prefix = False
    ids: list[int] = []
    for seg in original:
        if not found_prefix:
            if seg.type == "text" and re.match(r"^\s*牛牛画画(?:\s|$)", str(seg.data.get("text") or "")):
                found_prefix = True
            continue
        if seg.type == "at":
            ids.extend(extract_at_user_ids(Message(seg)))
    return ids if found_prefix else extract_at_user_ids(args)


def resolve_draw_input(args: Message, event: GroupMessageEvent) -> tuple[str, list[str]]:
    text = args.extract_plain_text().strip()
    ref_urls = extract_image_urls_from_messages(args, event.reply.message if event.reply else None)
    if ref_urls:
        return text, ref_urls

    # 附图 > 显式 @（含文本 QQ） > 明确本人/牛牛头像请求 > 回复者头像。
    # @all/零值无头像；实际用户 ID 来自事件，不根据昵称猜测。
    at_ids = draw_command_at_ids(args, event)
    text_qq_ids, cleaned_text = extract_at_qq_from_text(text)
    if text_qq_ids:
        text = cleaned_text
    bot_id = int(event.self_id)
    targets = at_ids + text_qq_ids
    # 前缀唤醒已排除；末尾 @牛牛 与明确的「给我」并存时，以本人为准。
    avatar_user_id = next((uid for uid in targets if uid > 0 and uid != bot_id), None)
    if avatar_user_id is None:
        avatar_user_id = draw_avatar_from_text(text, user_id=int(event.user_id), bot_id=bot_id)
    if avatar_user_id is None and bot_id in targets:
        avatar_user_id = bot_id
    if avatar_user_id is None and event.reply and event.reply.sender:
        reply_uid = event.reply.sender.user_id
        if reply_uid is not None and int(reply_uid) > 0:
            avatar_user_id = int(reply_uid)
    if avatar_user_id is not None:
        ref_urls.append(qq_avatar_url(avatar_user_id))
    elif is_pallas_character_request(text):
        ref_urls.append(pallas_reference_data_url())
    return text, ref_urls


def build_draw_gen_prompt(text: str, ref_urls: list[str]) -> str:
    cfg = image_gen_config
    default_prompt = (cfg.default_edit_prompt or "生成图像").strip()
    if any(u.startswith("https://q.qlogo.cn/g?") for u in ref_urls):
        return text.strip() or default_prompt
    if cfg.merge_reference_urls_into_prompt:
        # 内置参考图已经以内联数据传输，不能把整张图片的 base64 塞进提示词。
        prompt_refs = [u for u in ref_urls if not u.startswith(("data:", "base64://"))]
        return " ".join([p for p in [pallas_prompt(text), *prompt_refs] if p])
    if text.strip():
        return pallas_prompt(text)
    if ref_urls:
        return default_prompt
    return default_prompt


pallas_draw_user_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()


def get_pallas_draw_user_lock(user_id: int) -> asyncio.Lock:
    lock = pallas_draw_user_locks.get(user_id)
    if lock is None:
        lock = asyncio.Lock()
        pallas_draw_user_locks[user_id] = lock
    return lock


def draw_group_allowed(group_id: int) -> bool:
    wl = image_gen_config.draw_group_whitelist
    return not wl or group_id in wl


def draw_should_count_usage(group_id: int, user_id: int) -> bool:
    """是否走免费日限 / 额度扣次。

    - 全实例「不限制每日次数」或无限次群/用户：不计次
    - 否则计次；每日免费次数=0 表示无免费、走额度或拒画
    """
    cfg = image_gen_config
    if cfg.draw_unlimited:
        return False
    if group_id in cfg.draw_unlimited_group_ids_set:
        return False
    if user_id in cfg.draw_unlimited_user_ids_set:
        return False
    return True


async def draw_group_cooldown_ready(group_id: int) -> bool:
    """仅检查群冷却是否已过，不扣减。"""
    seconds = get_command_cooldown_sec("draw.draw", image_gen_config.draw_command_cooldown) or 0
    if seconds <= 0:
        return True
    gconf = GroupConfig(group_id, cooldown=seconds)
    return await gconf.is_cooldown(PALLAS_DRAW_COOLDOWN_KEY)


# GroupConfig cooldown is process-local. Serialize ownership and its writes together.
_draw_cooldown_lock = asyncio.Lock()
_draw_cooldown_owners: dict[int, object] = {}


async def consume_draw_group_cooldown(group_id: int) -> object | None:
    """Return ownership only after confirming a cooldown write."""
    seconds = get_command_cooldown_sec("draw.draw", image_gen_config.draw_command_cooldown) or 0
    if seconds <= 0:
        return None
    async with _draw_cooldown_lock:
        # A failed or cancelled new write may be ambiguous; an older task cannot refund it.
        _draw_cooldown_owners.pop(group_id, None)
        await GroupConfig(group_id, cooldown=seconds).refresh_cooldown(PALLAS_DRAW_COOLDOWN_KEY)
        owner = object()
        _draw_cooldown_owners[group_id] = owner
        return owner


async def refund_draw_group_cooldown(group_id: int, owner: object) -> None:
    """Refund only the confirmed write still owned by this request."""
    async with _draw_cooldown_lock:
        if _draw_cooldown_owners.get(group_id) is not owner:
            return
        _draw_cooldown_owners.pop(group_id)
        # Use the original write ownership, not the hot-reloaded cooldown duration.
        await GroupConfig(group_id, cooldown=0).reset_cooldown(PALLAS_DRAW_COOLDOWN_KEY)
        logger.info("Draw cooldown refunded for group [{}]", group_id)


@dataclass(slots=True)
class DrawQueueReservation:
    slot: DrawPendingSlot
    group_id: int
    cooldown_owner: object | None = None
    started: bool = False
    cleaned: bool = False

    async def cleanup(self, *, image_sent: bool = False) -> None:
        if self.cleaned:
            return
        self.cleaned = True
        try:
            if self.cooldown_owner is not None:
                if image_sent:
                    async with _draw_cooldown_lock:
                        if _draw_cooldown_owners.get(self.group_id) is self.cooldown_owner:
                            _draw_cooldown_owners.pop(self.group_id)
                else:
                    await refund_draw_group_cooldown(self.group_id, self.cooldown_owner)
        except Exception:
            log_rate_limited(logger, "warning", "draw.cleanup_failed", "Draw cooldown cleanup failed")
        finally:
            await release_draw_pending_slot(self.slot)


_draw_background_tasks: set[asyncio.Task] = set()


def _track_draw_task(task: asyncio.Task, reservation: DrawQueueReservation | None = None) -> None:
    _draw_background_tasks.add(task)

    def completed(done: asyncio.Task) -> None:
        _draw_background_tasks.discard(done)
        if not done.cancelled():
            err = done.exception()
            if err is not None and not isinstance(err, FinishedException):
                log_rate_limited(logger, "warning", "draw.background_failed", "Draw background task failed")
        if reservation is not None and not reservation.started:
            # A Task cancelled before its first step never runs the coroutine finally.
            cleanup = asyncio.create_task(reservation.cleanup(), name="pallas_draw:cleanup")
            _track_draw_task(cleanup)

    task.add_done_callback(completed)


pallas_draw = on_command(
    "牛牛画画",
    priority=image_gen_config.min_priority,
    block=True,
    permission=group_message_permission_for_command("draw.draw"),
)


@pallas_draw.handle()
async def pallas_draw_handle(bot: Bot, event: GroupMessageEvent, args: Message = CommandArg()):
    group_id = event.group_id
    user_id = event.user_id

    if not draw_group_allowed(group_id):
        return

    bot_id = int(event.self_id)
    if not await draw_group_cooldown_ready(group_id):
        return

    scrub_plain = args.extract_plain_text().strip() or event.get_plaintext()
    if await is_message_scrub_blocked_async(
        plain_text=scrub_plain,
        raw_message=scrub_plain,
    ):
        request_id = uuid4().hex
        identity = {"bot_id": str(bot_id), "group_id": group_id, "user_id": user_id, "start_time": time.time()}
        await observe_local_draw("begin_local_draw_observation", request_id, user_request=scrub_plain, **identity)
        await observe_local_draw(
            "finish_local_draw_observation",
            request_id,
            **identity,
            succeeded=False,
            failure_class="local_content_rejected",
        )
        logger.info("Draw request [{}] was blocked by the local content filter", request_id)
        return

    backends = active_image_gen_settings().api_backends()
    if not backends or not any((b.model or "").strip() for b in backends):
        await pallas_draw.finish(
            message_at_user(
                user_id,
                "画画功能还没配置好，请联系管理员。",
            )
        )

    usage_key = (group_id, user_id)
    count_usage = draw_should_count_usage(group_id, user_id)
    if await SUPERUSER(bot, event):
        count_usage = False
    limit_n = image_gen_config.draw_per_user_limit
    decision = resolve_draw_quota(
        count_usage=count_usage,
        limit_n=limit_n,
        usage_today=pallas_draw_usage_today(usage_key),
        group_id=group_id,
        user_id=user_id,
    )
    if decision.block_message:
        await pallas_draw.finish(message_at_user(user_id, decision.block_message))
    count_usage = decision.count_usage
    paid_credit = decision.paid_credit

    text, ref_urls = resolve_draw_input(args, event)

    if not text and not ref_urls:
        await pallas_draw.finish(
            message_at_user(
                user_id,
                "想画什么？例如：牛牛画画 一只小羊。\n也可附图、回复图片，或指定本人、牛牛和 @ 群友的头像。",
            )
        )

    if not await try_claim_group_message_once(
        "draw",
        event.group_id,
        event.user_id,
        event.get_plaintext(),
        event.time,
        include_message_time=True,
    ):
        return

    slot = await acquire_draw_pending_slot()
    if slot is None:
        await pallas_draw.finish(
            message_at_user(user_id, "牛牛正在给其他小伙伴画画，请稍后再试。"),
        )
        return

    reservation = DrawQueueReservation(slot, group_id)
    transferred = False
    try:
        cheer_gate = get_command_cooldown_sec("draw.draw", image_gen_config.draw_command_cooldown) or 0
        if not await try_begin_group_owned_gate("draw", group_id, bot_id, gate_sec=cheer_gate):
            return
        reservation.cooldown_owner = await consume_draw_group_cooldown(group_id)
        await pallas_draw.send("欢呼吧！")
        coro = run_pallas_draw_queued(
            pallas_draw,
            int(event.self_id),
            usage_key,
            count_usage,
            paid_credit,
            user_id,
            text,
            ref_urls,
            reservation=reservation,
        )
        try:
            task = asyncio.create_task(coro, name=f"pallas_draw:{group_id}:{user_id}")
        except BaseException:
            coro.close()
            raise
        _track_draw_task(task, reservation)
        transferred = True
    finally:
        if not transferred:
            await reservation.cleanup()


async def observe_local_draw(operation: str, request_id: str, **fields) -> None:
    """Optional Bot observation API; never make drawing dependent on the ledger."""
    try:
        observe = getattr(platform, operation, None)
        if callable(observe):
            # Older Bot versions accept only metadata; feature-detect before passing text.
            supported = inspect.signature(observe).parameters
            if (
                operation == "finish_local_draw_observation"
                and "references" in supported
                and (ctx := progress.get())
                and ctx.sent
            ):
                fields["references"] = ctx.sent
            for key in ("user_request", "routing"):
                if key in fields and key not in supported:
                    fields.pop(key)
            # Bound ledger overhead independently of the gateway timeout.
            # External cancellation still propagates; a running file write may finish later.
            async with asyncio.timeout(1):
                await observe(request_id, **fields)
    except Exception:
        # Don't propagate storage errors or log possibly sensitive exception details.
        log_rate_limited(logger, "warning", "draw.observation_failed", "Draw task observation unavailable")


async def run_pallas_draw_queued(
    matcher,
    bot_id: int,
    usage_key: tuple[int, int],
    count_usage: bool,
    paid_credit: bool,
    user_id: int,
    text: str,
    ref_urls: list[str],
    *,
    reservation: DrawQueueReservation,
) -> None:
    reservation.started = True
    group_id, _ = usage_key
    image_sent = False
    result = "failed"
    try:
        log_rate_limited(
            logger,
            "info",
            "draw.request_received",
            "Bot [{}] received a draw request from user [{}] in group [{}]: prompt [{}] chars, [{}] initial references",
            bot_id,
            user_id,
            group_id,
            len(text),
            len(ref_urls),
        )
        async with get_pallas_draw_user_lock(user_id):
            limit_n = image_gen_config.draw_per_user_limit
            decision = resolve_draw_quota(
                count_usage=count_usage or paid_credit,
                limit_n=limit_n,
                usage_today=pallas_draw_usage_today(usage_key),
                group_id=group_id,
                user_id=user_id,
            )
            if decision.block_message:
                await matcher.send(message_at_user(user_id, decision.block_message))
                return
            request_id = uuid4().hex
            logger.info("Draw request [{}] started", request_id)
            identity = {
                "bot_id": str(bot_id),
                "group_id": group_id,
                "user_id": user_id,
                "start_time": time.time(),
                "timeout_sec": image_gen_config.draw_total_timeout,
            }
            routing: dict[str, str | bool] = {}
            tracking = Progress()
            progress_token = progress.set(tracking)
            route_token = draw_route_observation.set(routing)
            archive_token = archive_identity.set((int(bot_id), request_id, identity["start_time"]))
            try:
                await observe_local_draw("begin_local_draw_observation", request_id, user_request=text, **identity)
                try:
                    image_sent = await pallas_draw_execute(
                        matcher,
                        bot_id,
                        usage_key,
                        decision.count_usage,
                        decision.paid_credit,
                        user_id,
                        text,
                        ref_urls,
                    )
                except DrawTotalTimeoutError:
                    result = "timeout"
                    await observe_local_draw(
                        "finish_local_draw_observation",
                        request_id,
                        **identity,
                        routing=dict(routing),
                        succeeded=False,
                        failure_class="timeout",
                    )
                    raise
                except Exception as exc:
                    reason = current_draw_failure(
                        "task_failed" if isinstance(exc, FinishedException) else "internal_error"
                    )
                    record_draw_failure(reason)
                    await observe_local_draw(
                        "finish_local_draw_observation",
                        request_id,
                        **identity,
                        routing=dict(routing),
                        succeeded=False,
                        failure_class=reason,
                    )
                    raise
                else:
                    result = "succeeded" if image_sent else "failed"
                    await observe_local_draw(
                        "finish_local_draw_observation",
                        request_id,
                        **identity,
                        routing=dict(routing),
                        succeeded=image_sent is True,
                        failure_class=None if image_sent is True else current_draw_failure(),
                    )
            except asyncio.CancelledError:
                if not image_sent:
                    result = "cancelled"
                    await observe_local_draw(
                        "finish_local_draw_observation",
                        request_id,
                        **identity,
                        routing=dict(routing),
                        succeeded=False,
                        failure_class="cancelled",
                    )
                raise
            finally:
                reason = current_draw_failure() if result == "failed" else "-"
                progress.reset(progress_token)
                archive_identity.reset(archive_token)
                draw_route_observation.reset(route_token)
                logger.info("Draw request [{}] ended result={}, reason [{}]", request_id, result, reason)
    except FinishedException:
        raise
    except DrawTotalTimeoutError:
        logger.warning(f"bot [{bot_id}] draw draw total timeout in group [{group_id}]")
        try:
            await matcher.finish(message_at_user(user_id, DRAW_VAGUE_REPLY))
        except FinishedException:
            raise
        except Exception:
            logger.warning("Draw timeout reply failed for bot [{}] group [{}]", bot_id, group_id)
    except Exception:
        logger.warning("Draw queued execution failed for bot [{}] group [{}]", bot_id, group_id)
        try:
            await matcher.send(message_at_user(user_id, DRAW_VAGUE_REPLY))
        except FinishedException:
            raise
        except Exception:
            logger.warning("Draw failure reply failed for bot [{}] group [{}]", bot_id, group_id)
    finally:
        await reservation.cleanup(image_sent=image_sent)


async def prepare_character_inputs(text: str, deadline: DrawDeadline) -> tuple[str, list[str]]:
    try:
        async with asyncio.timeout(deadline.remaining_seconds()):
            return await asyncio.to_thread(character_inputs, text, expired=deadline.expired)
    except TimeoutError as exc:
        raise DrawTotalTimeoutError from exc


async def pallas_draw_execute(
    matcher,
    bot_id: int,
    usage_key: tuple[int, int],
    count_usage: bool,
    paid_credit: bool,
    user_id: int,
    text: str,
    ref_urls: list[str],
) -> bool:
    cfg = image_gen_config
    group_id = usage_key[0]
    deadline = DrawDeadline(cfg.draw_total_timeout)
    async with draw_stage("draw_references"):
        if not ref_urls or (
            len(ref_urls) == 1 and is_pallas_character_request(text) and ref_urls[0] == pallas_reference_data_url()
        ):
            gen_prompt, ref_urls = await prepare_character_inputs(text, deadline)
        else:
            gen_prompt = build_draw_gen_prompt(text, ref_urls)
        if not gen_prompt:
            gen_prompt = cfg.default_edit_prompt or "生成图像"
    req_timeout = cfg.request_timeout
    client_timeout = httpx.Timeout(connect=30.0, read=req_timeout, write=req_timeout, pool=req_timeout)
    limits = httpx.Limits(max_connections=max(4, cfg.max_concurrency * 2))

    try:
        async with httpx.AsyncClient(timeout=client_timeout, trust_env=True, limits=limits) as http_client:
            return await run_plugin_gateway_draw(
                matcher,
                http_client,
                cfg=cfg,
                bot_id=bot_id,
                group_id=group_id,
                user_id=user_id,
                usage_key=usage_key,
                count_usage=count_usage,
                paid_credit=paid_credit,
                text=text,
                ref_urls=ref_urls,
                gen_prompt=gen_prompt,
                deadline=deadline,
            )
    except FinishedException:
        raise
    except DrawTotalTimeoutError:
        raise
    except httpx.TimeoutException:
        record_draw_failure(current_draw_failure("upstream_timeout"))
        logger.warning(f"bot [{bot_id}] draw api timeout in group [{group_id}] after {req_timeout}s")
        await matcher.finish(DRAW_VAGUE_REPLY)
    except httpx.ConnectError:
        record_draw_failure(current_draw_failure("connect_error"))
        logger.warning("Draw api connect error for bot [{}] group [{}]", bot_id, group_id)
        await matcher.finish(DRAW_VAGUE_REPLY)
    except CffiRequestsError:
        record_draw_failure(current_draw_failure("connect_error"))
        logger.warning("Draw curl_cffi error for bot [{}] group [{}]", bot_id, group_id)
        await matcher.finish(DRAW_VAGUE_REPLY)
    except RuntimeError:
        record_draw_failure(current_draw_failure("internal_error"))
        logger.warning("Draw transport runtime error for bot [{}] group [{}]", bot_id, group_id)
        await matcher.finish(DRAW_VAGUE_REPLY)
    except httpx.HTTPError:
        record_draw_failure(current_draw_failure("invalid_upstream_response"))
        logger.warning("Draw httpx error for bot [{}] group [{}]", bot_id, group_id)
        await matcher.finish(DRAW_VAGUE_REPLY)
    except Exception:
        record_draw_failure(current_draw_failure("internal_error"))
        logger.warning("Draw api exception for bot [{}] group [{}]", bot_id, group_id)
        await matcher.finish(DRAW_VAGUE_REPLY)
    return False

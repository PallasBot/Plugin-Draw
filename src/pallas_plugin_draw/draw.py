import asyncio
import re
import time
from uuid import uuid4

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
    scrub_intercept_log_preview,
)
from pallas.core.foundation.logging import log_rate_limited

from .afdian_bridge import resolve_draw_quota
from .config import active_image_gen_settings, image_gen_config
from .draw_attempts import DrawDeadline, DrawTotalTimeoutError
from .draw_usage_store import pallas_draw_usage_today
from .image_api import CffiRequestsError, message_at_user
from .plugin_gateway import run_plugin_gateway_draw
from .replies import DRAW_VAGUE_REPLY
from .runtime_state import acquire_draw_pending_slot, release_draw_pending_slot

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


def build_draw_gen_prompt(text: str, ref_urls: list[str]) -> str:
    cfg = image_gen_config
    default_prompt = (cfg.default_edit_prompt or "生成图像").strip()
    if cfg.merge_reference_urls_into_prompt:
        return " ".join([p for p in [text, *ref_urls] if p])
    if text.strip():
        return text.strip()
    if ref_urls:
        return default_prompt
    return default_prompt


_MAX_PALLAS_DRAW_USER_LOCKS = 8192
pallas_draw_user_locks: dict[tuple[int, int], asyncio.Lock] = {}


def get_pallas_draw_user_lock(group_id: int, user_id: int) -> asyncio.Lock:
    key = (group_id, user_id)
    if len(pallas_draw_user_locks) > _MAX_PALLAS_DRAW_USER_LOCKS:
        for k in list(pallas_draw_user_locks.keys()):
            if len(pallas_draw_user_locks) <= _MAX_PALLAS_DRAW_USER_LOCKS:
                break
            lock = pallas_draw_user_locks.get(k)
            if lock is not None and not lock.locked():
                del pallas_draw_user_locks[k]
    if key not in pallas_draw_user_locks:
        pallas_draw_user_locks[key] = asyncio.Lock()
    return pallas_draw_user_locks[key]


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


async def consume_draw_group_cooldown(group_id: int) -> None:
    """真正开始画画时扣减群冷却。"""
    seconds = get_command_cooldown_sec("draw.draw", image_gen_config.draw_command_cooldown) or 0
    if seconds <= 0:
        return
    gconf = GroupConfig(group_id, cooldown=seconds)
    await gconf.refresh_cooldown(PALLAS_DRAW_COOLDOWN_KEY)


async def refund_draw_group_cooldown(group_id: int) -> None:
    """画画未成功出图时退还群冷却。"""
    seconds = get_command_cooldown_sec("draw.draw", image_gen_config.draw_command_cooldown) or 0
    if seconds <= 0:
        return
    gconf = GroupConfig(group_id, cooldown=seconds)
    await gconf.reset_cooldown(PALLAS_DRAW_COOLDOWN_KEY)
    logger.info("Draw cooldown refunded for group [{}]", group_id)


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
        pv = scrub_intercept_log_preview(scrub_plain, scrub_plain)
        logger.info(
            f"bot [{event.self_id}] draw command skipped (message_scrub) in group [{event.group_id}] "
            f"user [{event.user_id}] msg_id [{event.message_id}] preview [{pv}]"
        )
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

    text = args.extract_plain_text().strip()
    ref_urls = extract_image_urls_from_messages(args, event.reply.message if event.reply else None)

    # 如果没有图片参考，尝试用 @ 或回复对象的头像作为参考图
    if not ref_urls:
        # 合并 at 段和纯文本 @QQ 号
        at_ids = extract_at_user_ids_from_messages(args)
        text_qq_ids: list[int] = []
        cleaned_text = text
        if "@" in text:
            text_qq_ids, cleaned_text = extract_at_qq_from_text(text)
        all_at_ids = at_ids + text_qq_ids
        if text_qq_ids:
            text = cleaned_text  # 从提示词中去掉 @QQ 号

        avatar_user_id: int | None = None
        if all_at_ids:
            # 取第一个不是 bot 自己的 @ 用户
            bot_self = int(event.self_id)
            for aid in all_at_ids:
                if aid != bot_self:
                    avatar_user_id = aid
                    break
        if avatar_user_id is None and event.reply and event.reply.sender:
            reply_uid = event.reply.sender.user_id
            if reply_uid != int(event.self_id):
                avatar_user_id = reply_uid
        if avatar_user_id is not None:
            ref_urls.append(qq_avatar_url(avatar_user_id))

    if not text and not ref_urls:
        await pallas_draw.finish(
            message_at_user(
                user_id,
                "想画什么？例如：牛牛画画 一只小羊。\n也可以附上参考图，或回复带图消息再发「牛牛画画」。",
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

    if not await acquire_draw_pending_slot():
        await pallas_draw.finish(
            message_at_user(user_id, "牛牛正在给其他小伙伴画画，请稍后再试。"),
        )

    cheer_gate = get_command_cooldown_sec("draw.draw", image_gen_config.draw_command_cooldown) or 0
    if not await try_begin_group_owned_gate("draw", group_id, bot_id, gate_sec=cheer_gate):
        return
    await consume_draw_group_cooldown(group_id)

    await pallas_draw.send("欢呼吧！")
    asyncio.create_task(
        run_pallas_draw_queued(
            pallas_draw,
            int(event.self_id),
            usage_key,
            count_usage,
            paid_credit,
            user_id,
            text,
            ref_urls,
        ),
        name=f"pallas_draw:{group_id}:{user_id}",
    )


async def observe_local_draw(operation: str, request_id: str, **fields) -> None:
    """Optional Bot observation API; never make drawing dependent on the ledger."""
    try:
        observe = getattr(platform, operation, None)
        if callable(observe):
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
) -> None:
    group_id, _ = usage_key
    image_sent = False
    log_rate_limited(
        logger,
        "info",
        "draw.request_received",
        "Bot [{}] received a draw request from user [{}] in group [{}]: prompt [{}] chars, [{}] reference images",
        bot_id,
        user_id,
        group_id,
        len(text),
        len(ref_urls),
    )
    try:
        async with get_pallas_draw_user_lock(group_id, user_id):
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
            identity = {
                "bot_id": str(bot_id),
                "group_id": group_id,
                "user_id": user_id,
                "start_time": time.time(),
                "timeout_sec": image_gen_config.draw_total_timeout,
            }
            await observe_local_draw("begin_local_draw_observation", request_id, **identity)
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
                await observe_local_draw(
                    "finish_local_draw_observation", request_id, **identity, succeeded=False, failure_class="timeout"
                )
                raise
            except Exception:
                await observe_local_draw(
                    "finish_local_draw_observation",
                    request_id,
                    **identity,
                    succeeded=False,
                    failure_class="task_failed",
                )
                raise
            else:
                await observe_local_draw(
                    "finish_local_draw_observation",
                    request_id,
                    **identity,
                    succeeded=image_sent is True,
                    failure_class=None if image_sent is True else "task_failed",
                )
    except FinishedException:
        raise
    except DrawTotalTimeoutError:
        logger.warning(f"bot [{bot_id}] draw draw total timeout in group [{group_id}]")
        try:
            await matcher.finish(message_at_user(user_id, DRAW_VAGUE_REPLY))
        except FinishedException:
            raise
        except Exception as send_err:
            logger.warning(f"bot [{bot_id}] draw draw timeout reply failed: {send_err}")
    except Exception as e:
        logger.exception(f"bot [{bot_id}] draw queued draw failed in group [{group_id}]: {e}")
        try:
            await matcher.send(message_at_user(user_id, DRAW_VAGUE_REPLY))
        except FinishedException:
            raise
        except Exception as send_err:
            logger.warning(f"bot [{bot_id}] draw draw failure reply failed: {send_err}")
    finally:
        if not image_sent:
            await refund_draw_group_cooldown(group_id)
        await release_draw_pending_slot()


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
    gen_prompt = build_draw_gen_prompt(text, ref_urls)
    deadline = DrawDeadline(cfg.draw_total_timeout)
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
        logger.error(f"bot [{bot_id}] draw api timeout in group [{group_id}] after {req_timeout}s")
        await matcher.finish(DRAW_VAGUE_REPLY)
    except httpx.ConnectError as e:
        logger.error(f"bot [{bot_id}] draw api connect error in group [{group_id}]: {e}")
        await matcher.finish(DRAW_VAGUE_REPLY)
    except CffiRequestsError as e:
        logger.error(f"bot [{bot_id}] draw curl_cffi error in group [{group_id}]: {e}")
        await matcher.finish(DRAW_VAGUE_REPLY)
    except RuntimeError as e:
        logger.error(f"bot [{bot_id}] draw transport runtime error in group [{group_id}]: {e}")
        await matcher.finish(DRAW_VAGUE_REPLY)
    except httpx.HTTPError as e:
        logger.error(f"bot [{bot_id}] draw httpx error in group [{group_id}]: {e}")
        await matcher.finish(DRAW_VAGUE_REPLY)
    except Exception as e:
        logger.exception(f"bot [{bot_id}] draw api exception in group [{group_id}]: {e}")
        await matcher.finish(DRAW_VAGUE_REPLY)
    return False

"""请求级画画阶段与自动角色参考图，用户上传图片不进入诊断。"""

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import pallas.api.platform as platform

from .draw_archive import archive_identity
from .draw_route_observation import draw_route_observation


@dataclass
class Progress:
    portraits: dict[str, str] = field(default_factory=dict)
    sent: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Stage:
    name: str
    attempt: int | None
    finished: bool = False
    failed: bool = False

    async def finish(self, *, failed: bool = False) -> None:
        if not self.finished:
            self.finished = True
            await emit(self.name, "failed" if failed else "completed", self.attempt)


progress: ContextVar[Progress | None] = ContextVar("draw_progress", default=None)


def mark_sent(images: list[str]) -> None:
    if (route := draw_route_observation.get()) is not None:
        route["reference_count"] = str(len(images))
    ctx = progress.get()
    if ctx is not None:
        ctx.sent = [(ctx.portraits[url], url) for url in images if url in ctx.portraits]


async def emit(stage: str, status: str, attempt: int | None) -> None:
    identity = archive_identity.get()
    notify = getattr(platform, "progress_local_draw_observation", None)
    if identity and notify:
        try:
            async with asyncio.timeout(1):
                await notify(identity[1], stage=stage, status=status, attempt=attempt)
        except Exception:
            pass


@asynccontextmanager
async def draw_stage(name: str, attempt: int | None = None):
    await emit(name, "started", attempt)
    state = Stage(name, attempt)
    try:
        yield state
    except BaseException:
        state.failed = True
        raise
    finally:
        await state.finish(failed=state.failed)

import pytest

from pallas_plugin_draw import config as cfg_mod
from pallas_plugin_draw.runtime_state import acquire_draw_pending_slot, release_draw_pending_slot


@pytest.mark.asyncio
async def test_draw_pending_slot_limit() -> None:
    cfg = cfg_mod.get_draw_config()
    cfg_mod.image_gen_config.reload(cfg.model_copy(update={"pallas_image_draw_max_pending": 1}))
    try:
        first = await acquire_draw_pending_slot()
        assert first is not None
        assert await acquire_draw_pending_slot() is None
        await release_draw_pending_slot(first)
        second = await acquire_draw_pending_slot()
        assert second is not None
        await release_draw_pending_slot(first)
        assert await acquire_draw_pending_slot() is None
        await release_draw_pending_slot(second)
    finally:
        cfg_mod.image_gen_config.reload(cfg)


@pytest.mark.asyncio
async def test_draw_pending_hot_reload() -> None:
    cfg = cfg_mod.get_draw_config()

    def limit(n):
        cfg_mod.image_gen_config.reload(cfg.model_copy(update={"pallas_image_draw_max_pending": n}))

    try:
        limit(1)
        counted = await acquire_draw_pending_slot()
        assert counted is not None
        limit(0)
        unlimited = await acquire_draw_pending_slot()
        assert unlimited is not None
        await release_draw_pending_slot(counted)
        limit(1)
        second = await acquire_draw_pending_slot()
        assert second is not None
        await release_draw_pending_slot(unlimited)
        assert await acquire_draw_pending_slot() is None
        await release_draw_pending_slot(second)
        limit(0)
        unlimited = await acquire_draw_pending_slot()
        limit(1)
        third = await acquire_draw_pending_slot()
        assert unlimited is not None and third is not None
        await release_draw_pending_slot(unlimited)
        assert await acquire_draw_pending_slot() is None
        await release_draw_pending_slot(third)
    finally:
        cfg_mod.image_gen_config.reload(cfg)

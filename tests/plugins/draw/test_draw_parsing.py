from __future__ import annotations

from nonebot.adapters.onebot.v11 import Message, MessageSegment

from pallas_plugin_draw.draw import (
    extract_at_user_ids_from_messages,
    extract_image_urls_from_messages,
)


def test_extract_image_urls_from_messages_dedupes_and_keeps_order() -> None:
    a = Message()
    a.append(MessageSegment("image", {"url": "http://x/a.png"}))
    a.append(MessageSegment("image", {"file": "http://x/b.png"}))
    b = Message()
    b.append(MessageSegment("image", {"url": "http://x/a.png"}))
    b.append(MessageSegment("image", {"file": "http://x/c.png"}))

    assert extract_image_urls_from_messages(a, b) == ["http://x/a.png", "http://x/b.png", "http://x/c.png"]


def test_extract_at_user_ids_from_messages_accumulates() -> None:
    a = Message()
    a.append(MessageSegment.at("100"))
    b = Message()
    b.append(MessageSegment.at("200"))
    b.append(MessageSegment("at", {"qq": "bad"}))

    assert extract_at_user_ids_from_messages(a, b) == [100, 200]


def test_avatar_resolution_uses_explicit_targets_without_changing_plain_generation() -> None:
    from types import SimpleNamespace

    from pallas_plugin_draw.draw import qq_avatar_url, resolve_draw_input

    sender, bot, other = 20002, 10001, 30003
    for body, expected in (
        ("给我画个圣诞帽", sender),
        ("给你画个圣诞帽", bot),
        ("给牛牛戴上围巾", bot),
        ("给自己的头像加个帽子", sender),
        ("把你的头像改成水彩风格", bot),
        ("给我画一只猫", None),
        ("给我画个眼镜蛇", None),
        ("给我画个帽子商店", None),
        ("给我画个皇冠形状的蛋糕", None),
        ("给我画个圣诞帽吧！", sender),
        ("给我画个圣诞帽，红色的", sender),
        ("一只戴圣诞帽的小羊", None),
        ("给 @30003 戴圣诞帽", other),
    ):
        args = Message(body)
        event = SimpleNamespace(user_id=sender, self_id=bot, reply=None, get_message=lambda args=args: args)
        _, refs = resolve_draw_input(args, event)
        assert refs == ([qq_avatar_url(expected)] if expected is not None else []), body

    image = MessageSegment.image("https://example.com/picture.png")
    reply = SimpleNamespace(sender=SimpleNamespace(user_id=other), message=Message("原文"))
    for args, expected in (
        (Message("给我画个圣诞帽") + image, ["https://example.com/picture.png"]),
        (Message("给你戴帽子") + MessageSegment.at(other), [qq_avatar_url(other)]),
        (Message("给我画个圣诞帽") + MessageSegment.at(bot), [qq_avatar_url(sender)]),
        (Message("戴帽子"), [qq_avatar_url(other)]),
        (Message("戴帽子") + MessageSegment.at("all"), [qq_avatar_url(other)]),
    ):
        event = SimpleNamespace(user_id=sender, self_id=bot, reply=reply, get_message=lambda args=args: args)
        assert resolve_draw_input(args, event)[1] == expected

    reply.message = Message(image)
    args = Message("给你画个圣诞帽") + MessageSegment.at(other)
    event = SimpleNamespace(user_id=sender, self_id=bot, reply=reply, get_message=lambda args=args: args)
    assert resolve_draw_input(args, event)[1] == ["https://example.com/picture.png"]


def test_pallas_character_request_adds_builtin_reference_but_real_cow_does_not() -> None:
    from types import SimpleNamespace

    from pallas_plugin_draw.draw import build_draw_gen_prompt, resolve_draw_input

    event = SimpleNamespace(user_id=20002, self_id=10001, reply=None, get_message=lambda: Message())
    _, pallas_refs = resolve_draw_input(Message("新年牛牛"), event)
    _, cow_refs = resolve_draw_input(Message("画一只牛在山顶吃草"), event)

    assert pallas_refs
    assert pallas_refs[0].startswith("data:image/png;base64,")
    assert cow_refs == []
    prompt = build_draw_gen_prompt("新年牛牛", pallas_refs)
    assert "帕拉斯" in prompt
    assert "不要画成真实奶牛" in prompt
    assert prompt != "画一只牛牛在山顶喝酒"


def test_pallas_avatar_edit_keeps_avatar_reference_only() -> None:
    from types import SimpleNamespace

    from pallas_plugin_draw.draw import qq_avatar_url, resolve_draw_input

    bot_id = 10001
    event = SimpleNamespace(user_id=20002, self_id=bot_id, reply=None, get_message=lambda: Message())
    _, refs = resolve_draw_input(Message("给牛牛戴上围巾"), event)

    assert refs == [qq_avatar_url(bot_id)]


def test_operator_catalog_adds_game_and_role_context() -> None:
    from pallas_plugin_draw.pallas_reference import character_prompt, find_character

    operator = find_character("新年帕拉斯")
    assert operator is not None
    assert operator["game"] == "arknights"
    assert "明日方舟" in character_prompt("新年帕拉斯")

    endfield = find_character("佩丽卡")
    assert endfield is not None
    assert endfield["game"] == "endfield"
    assert "终末地" in character_prompt("佩丽卡在新年庆典")


def test_character_context_respects_avatar_and_plain_scenes():
    from pallas_plugin_draw.draw import build_draw_gen_prompt, qq_avatar_url
    from pallas_plugin_draw.pallas_reference import find_character

    assert find_character("新年红灯笼") is None
    assert find_character("明日方舟的年")["name"] == "年"
    assert "帕拉斯" not in build_draw_gen_prompt("给牛牛戴上围巾", [qq_avatar_url(123)])


def test_character_lookup_observes_updated_catalog(monkeypatch):
    from pallas_plugin_draw import pallas_reference as ref

    rows = [{"game": "endfield", "name": "测试干员", "id": "chr_001_test"}]
    monkeypatch.setattr(ref, "character_catalog", lambda: tuple(rows))
    assert ref.find_character("测试干员穿新衣")["id"] == "chr_001_test"
    rows.clear()
    assert ref.find_character("测试干员穿新衣") is None

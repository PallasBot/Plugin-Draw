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

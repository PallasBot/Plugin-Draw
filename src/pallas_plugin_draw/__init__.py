from nonebot.plugin import PluginMetadata
from pallas.api.metadata import (
    PLUGIN_EXTRA_VERSION,
    PLUGIN_HOMEPAGE,
    PLUGIN_MENU_TEMPLATE,
    SCENE_GROUP,
    join_usage,
    usage_line,
)
from pallas.api.platform import llm_command_tool_row
from pallas.api.storage import plugin_storage_list, plugin_storage_row
from pallas.product.llm.knowledge.declare import knowledge_source_row

__plugin_meta__ = PluginMetadata(
    name="牛牛画画",
    description="群内文字生图、参考图与本人/牛牛/@群友头像改图。",
    usage=join_usage(
        usage_line("牛牛画画 一只戴斗篷的小羊", "按描述生图"),
        usage_line("牛牛画画 改成水彩风格（附参考图）", "按参考图改图，可多图"),
        usage_line("牛牛画画 给我画个圣诞帽", "本人头像改图"),
        usage_line("牛牛画画 给你画个圣诞帽", "牛牛头像改图"),
        usage_line("牛牛画画 给 @群友 戴圣诞帽", "指定群友头像改图"),
    ),
    type="application",
    homepage=PLUGIN_HOMEPAGE,
    supported_adapters={"~onebot.v11"},
    extra={
        "help_tag": "fun",
        "version": PLUGIN_EXTRA_VERSION,
        "menu_template": PLUGIN_MENU_TEMPLATE,
        "ingress_route": {"lane": "remote"},
        "command_prefixes": ["牛牛画画"],
        "command_permissions": [
            {"id": "draw.draw", "label": "牛牛画画", "default": "everyone"},
        ],
        "command_limits": [
            {"id": "draw.draw", "cd_sec": 3},
        ],
        "llm_tools": [
            llm_command_tool_row(
                name="draw.image",
                command_id="draw.draw",
                description=(
                    "根据文字描述生图，或使用原消息附图、明确指定的头像改图。prompt 必填。"
                    "用户明确要给自己或牛牛的头像加装饰时，保留「给我画个圣诞帽」「给你戴圣诞帽」"
                    "或写为「给我的头像…」「给牛牛的头像…」；针对 @ 群友的请求保留修改描述，"
                    "实际 @ 由原消息提供，不猜测 QQ 号。普通生图不要添加头像目标。"
                    "回复图片改图可引导用户回复图片后发送「牛牛画画」。"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": (
                                "必填，保留用户原话及明确头像目标，例如：一只戴斗篷的小羊、给我画个圣诞帽；不要包含命令前缀。"
                            ),
                        },
                    },
                    "required": ["prompt"],
                },
                command_template="牛牛画画 {prompt}",
                source_segments="media",
                hints=["画画", "画一张", "画个", "生图", "画图", "来张图", "绘制"],
            ),
        ],
        "plugin_storage": plugin_storage_list(
            plugin_storage_row("daily_usage", scope="deploy", label="每日用量"),
        ),
        "menu_data": [
            {
                "func": "牛牛画画",
                "trigger_method": "on_cmd",
                "trigger_scene": SCENE_GROUP,
                "trigger_condition": "牛牛画画 一只戴斗篷的小羊",
                "command_permission": "draw.draw",
                "brief_des": "文字生图 · 附图改图 · 本人/牛牛/@群友头像改图",
                "detail_des": (
                    "文字生图：牛牛画画 一只戴斗篷的小羊\n"
                    "参考图：附图或回复图片后发送 牛牛画画 改成水彩风格；支持多图，可省略描述\n"
                    "本人头像：牛牛画画 给我画个圣诞帽\n"
                    "牛牛头像：牛牛画画 给你画个圣诞帽\n"
                    "群友头像：牛牛画画 给 @群友 戴圣诞帽（命令后实际艾特对方），或回复群友文字消息\n"
                    "附图和回复图片优先；普通文字生图无需指定头像"
                ),
            },
        ],
        "knowledge_sources": [
            knowledge_source_row(
                source_id="draw.faq",
                title="牛牛画画说明",
                description="群内文字生图与参考图改图",
                chunks=[
                    {
                        "title": "如何生图",
                        "content": (
                            "在群内发送「牛牛画画 一只戴斗篷的小羊」即可按文字生图；"
                            "描述尽量具体，保留用户原话效果更好。"
                        ),
                        "keywords": "画画,生图,画图,怎么画,牛牛画画",
                    },
                    {
                        "title": "参考图改图",
                        "content": (
                            "可在「牛牛画画」消息中附带一张或多张参考图，或回复带图消息后发送"
                            "「牛牛画画 改成水彩风格」；有参考图时描述可省略。无图片时可指定头像："
                            "「牛牛画画 给我画个圣诞帽」使用本人头像，「给你画个圣诞帽」用牛牛头像，"
                            "命令后艾特群友或回复文字消息可用对方头像。附图优先。"
                        ),
                        "keywords": "改图,参考图,附图,回复图片,参考",
                    },
                    {
                        "title": "与 draw.image 工具的分工",
                        "content": (
                            "闲聊中明确要生图或头像改图时调用 draw.image，保留用户指定的本人、牛牛或艾特头像目标；"
                            "普通文字生图不要自行添加头像。回复图片改图可直接使用「牛牛画画」。"
                        ),
                        "keywords": "工具,draw.image,口令,生图",
                    },
                ],
            ),
        ],
    },
)

from . import direct as _draw_direct  # noqa: F401
from . import draw as _pallas_draw  # noqa: F401
from . import startup as _draw_startup  # noqa: F401

<p align="center">
  <img src="./assets/brand-avatar.png" width="220" height="220" alt="牛牛画画">
</p>

<h1 align="center">牛牛画画 pallas-plugin-draw</h1>

<p align="center">提供群内 AI 生图与参考图改图能力。</p>

<p align="center">
  <img alt="官方插件" src="https://img.shields.io/badge/%E5%AE%98%E6%96%B9%E6%8F%92%E4%BB%B6-FE7D37">
  <img alt="控制台插件商店" src="https://img.shields.io/badge/%E6%8E%A7%E5%88%B6%E5%8F%B0-%E6%8F%92%E4%BB%B6%E5%95%86%E5%BA%97-4EA94B">
  <img alt="安装命令" src="https://img.shields.io/badge/uv%20run%20pallas%20ext%20install%20pallas--plugin--draw-586069">
  <img alt="PyPI 版本" src="https://img.shields.io/pypi/v/pallas-plugin-draw?label=%E7%89%88%E6%9C%AC&color=2563EB">
</p>

## 安装方式

最低支持 [Pallas-Bot v4.5.0](https://github.com/PallasBot/Pallas-Bot/releases/tag/v4.5.0)（`d9b0e687`）。直连画画可独立运行。媒体任务展示和即时显示「已取消」需要本地观测接口，预计随 Bot v4.6.0 提供。完整提交号见 [兼容性清单](release-manifest.json)。

推荐直接在控制台插件商店安装，或在本体项目中执行：

```bash
uv run pallas ext install pallas-plugin-draw
```

也可单独安装本包：

```bash
uv pip install pallas-plugin-draw
```

## 怎么使用

群内 AI 生图；可纯文字、带参考图（附图/回复图），也可使用本人、牛牛或指定群友的 QQ 头像改图。依赖画画网关，可配置每日次数。

可选安装社区插件 **牛牛爱发电（`afdian`）** 后，免费用尽可使用额外额度；未安装时行为与原先一致，不会出现付费相关提示。

### 用户命令

| 口令 / 触发 | 场景 | 说明 |
| --- | --- | --- |
| `牛牛画画 一只戴斗篷的小羊` | 群内 | 按文字生图 |
| `牛牛画画 画一只牛牛在山顶喝酒` | 群内 | 自动参考帕拉斯立绘进行角色二创，不会按真实奶牛处理 |
| `牛牛画画 新年牛牛` | 群内 | 命令参数包含“牛牛”时同样按帕拉斯角色二创 |
| `牛牛画画 改成水彩风格`（附参考图 / 回复图片） | 群内 | 按参考图改图，可多图；只附参考图时描述可省略 |
| `牛牛画画 给我画个圣诞帽` | 群内 | 使用本人头像 |
| `牛牛画画 给你画个圣诞帽` | 群内 | 使用当前牛牛的头像 |
| `牛牛画画 给 @群友 戴圣诞帽` | 群内 | 实际艾特目标；也可回复群友文字消息后改图 |

附图或回复图片优先于头像；明确指定头像时才引用头像，普通生图不受影响。

直接发送「牛牛画画」命令即可使用新头像改图能力。通过 AI 自然语言调用时，要完整保留原始头像目标并避免普通生图附上本人头像，需要含 [`ab62812`](https://github.com/PallasBot/Pallas-Bot/commit/ab628126ee9e4c8f5580604829f4ac57c97c2023) 的 Bot；旧 Bot 建议使用直接命令。绘图归档与任务报错等新控制台诊断同样需要对应的新版 Bot，基本绘图仍兼容 v4.5.0。

### 命令权限

| 命令 ID | 默认等级 |
| --- | --- |
| `draw.draw` | 所有人 |

> 详细用法、限制条件和可用范围以帮助为主。

## 配置项

WebUI **插件 → 牛牛画画** 或 **服务网关 / 连通性**；字段前缀为 `pallas_image_*`（历史命名，见文档站）。

完整键：本仓库 [`config.py`](src/pallas_plugin_draw/config.py)

## 排障

| 现象 | 处理 |
| --- | --- |
| 失败提示 | 看返回文案；持续失败时联系管理员，或用 `牛牛连通` 查看状态 |
| 次数用尽 | 免费次数次日恢复；额外额度请联系管理员确认 |

## 实现

源码位置：[`src/pallas_plugin_draw/`](src/pallas_plugin_draw/)

关键文件：

- [`src/pallas_plugin_draw/__init__.py`](src/pallas_plugin_draw/__init__.py)：注册画画命令与插件元数据。
- [`src/pallas_plugin_draw/config.py`](src/pallas_plugin_draw/config.py)：定义画画网关与限制配置。

实现要点：

- 在 Bot 进程内直连配置的画画网关；主/备线可填 `provider_id` 沿用 AI · Provider 凭证，也可手动填写 base_url / api_key。
- 支持纯文本生成与带参考图的改图路径。
- 结果依赖外部画图网关，失败时以返回文案和连通性为主要事实源。

## 相关链接

| 说明 | 链接 |
| --- | --- |
| 牛牛画画 · 用户文档 | [文档站 · draw](https://PallasBot.github.io/Pallas-Bot-Docs/plugins/draw) |
| 插件开发入门 | [develop/plugin/getting-started](https://PallasBot.github.io/Pallas-Bot-Docs/develop/plugin/getting-started) |

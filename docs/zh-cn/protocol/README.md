# 协议规范总览

本目录记录 Obsyc 在任务清单、流水线节点、推理模型与外部 AI 工具接入层面的数据契约。如果你需要编写新任务、排查配置覆盖顺序，或将第三方客户端对接到 Obsyc 的本地配置与流水线，可按以下分页查阅。

## 规范索引

| 文档 | 覆盖范围 | 对应源码与资源位置 |
| --- | --- | --- |
| [Interface 与任务配置](interface-schema.md) | ObsycFramework ProjectInterface v2 主清单、分片导入、多语言 `$key` 解析、全量任务/预设/选项表与开发隐藏组规则 | `interface.json`、`tasks/*.json`、`options/*.json`、`resource/i18n/*.json` |
| [Pipeline 与模型约定](pipeline-schema.md) | `resource/pipeline/*.json` 节点约定、`pipeline_override` 参数注入、自定义 Action / Recognition 注册表与 7 个模型文件清单 | `resource/pipeline/`、`resource/model/`、`build/resource-models.lock.json`、`agent/registration.py` |
| [MCP 工具协议](mcp-protocol.md) | 本地 stdio JSON-RPC 2.0 传输、只读与 `--allow-write` 权限边界、12 个 MCP 工具的入参与返回结构、原子写入与备份机制 | `src/obsyc/mcp/`、`ai/skills/obsyc-setup/`、`config/mxu-Obsyc.json` |

## 三层契约协作关系

Obsyc 的运行期配置由三层 JSON 契约串联，从界面勾选项一路落到 Python Agent 的动作入参：

```text
config/mxu-Obsyc.json          (用户实例配置页、任务开关、optionValues、globalOptionValues)
          |
          v
interface.json + tasks/*.json     (ProjectInterface v2：将选项选中的 case 或输入值展开为 pipeline_override)
   + options/*.json
          |
          v
resource/pipeline/*.json          (节点级定义：DirectHit / OCR / Custom 识别与 custom_action_param 默认值)
          |
          v
agent/action/*.py                 (@agent_action / @agent_recognition 装饰器接管执行、前后台协同与异常留证)
  + agent/recognition/*.py
```

1. **配置存储层**：桌面客户端与 MCP 服务器（`python -m obsyc.mcp`）读写 `config/mxu-Obsyc.json`，按配置页（`instances`）保存任务队列与选项值。
2. **接口映射层**：`interface.json` 及其 `import` 分片定义控制器、资源路径、任务入口节点（`entry`）以及每个选项分支对应的 `pipeline_override`。
3. **流水线与执行层**：ObsycFramework 加载 `resource/pipeline/*.json` 与 `resource/model/`，将合并后的 `custom_action_param` 或 `custom_recognition_param` 通过 Agent IPC 传给 Python 进程执行。

## 相关阅读

- 终端用户首次接入本地 AI 工具的操作步骤见 [AI 助手与 MCP 接入](../manual/ai-assistant.md)。
- 客户端、Rust 宿主与 Python Agent 的进程协作细节见 [系统架构](../develop/architecture.md)。
- 新增自定义任务与 Python 动作的完整步骤见 [Agent 扩展开发](../develop/custom-agent.md)。

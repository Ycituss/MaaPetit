# Obsyc 设计约定

我们希望代码尽可能容易推理。每一个额外的状态、分支、抽象、依赖和兼容性承诺，都应该能够解释它为什么值得被维护。

> 现在有哪些代码可以删了？

1. **内部 API 可以破坏性变更。**
2. **删除不合适的测试。**如果未来有人用一个更简单、行为完全相同的实现替换现有代码，这个测试是否仍然应该通过？
3. **同一概念不换同义词。**而且，修饰词必须承担区分作用。
4. **不要为了缩小 PR 而破坏模块分层。** 如果改公共接口能让调用方更简单，就把接口和调用方一起改。

## 基建不好用时，优先改进基建

好的基建让做对一件事更容易。现有接口用起来别扭时，先说清楚它缺了什么，再考虑扩展或简化它。为了少改几个文件，在业务里另写一套实现，下一次修 bug 就得记得改两处。

- **地砖设计图**放进 iframe 后，连主题色都要手动列出来，监听变化再发给子页面，拖放也要在两边换算坐标。接入新工具时，优先让页面直接使用客户端的主题、布局和文件操作。画布有特殊需求，可以把画布单独封装。确实需要沙箱时，再划定哪些部分必须隔离。
- **料理性价比扫描**要排除点击前的旧画面，还要一边操作下一格，一边识别上一格的截图。如果现有接口只能截取并识别当前画面，就让取帧接口支持等待指定时刻之后的新帧，让识别接口能接收已有截图。其他任务也能复用这两项能力，只有料理任务需要核对每份售价和总价。
- **前端组件**优先复用已有控件。任务配置页需要显示输入错误时，先用现有输入框的错误状态。提示文案的布局和关联方式如果每页都要重写，就把它们放进公共表单组件。页面只提供校验规则和文案，控件的高度、焦点样式和禁用行为也能保持一致。
- **后端逻辑**有多份相似实现时，先看哪些规则必须一起改。例如多个任务都要平滑转镜，转向算法和默认参数应当只有一份，各任务只决定何时转、转到哪里。合并实现时，把已有调用方迁过来，删掉多余的副本。

评审时可以问一句：**下一个遇到同样需求的人，还得把这段代码再写一遍吗？**

## 从调用者出发
- 把需要一起理解的代码放在一起。一个好接口能隐藏内部步骤，让调用者只关心输入、结果和有意义的失败。
- 让依赖指向提供能力的一方。比如路线执行和任务入口都需要移动操作，可以让二者依赖移动模块。若拆出的路线模块反过来访问主模块几十个私有函数，先重新划分职责。
- 为现有需求设计。引入配置、缓存、策略或回调时，说明实际变化点、要维护的约束或测得的开销。能沿用项目约定和现有库就沿用。

## 在边界解析数据

用户配置、框架回调、FFI 和识别结果进入业务逻辑时，先解析出有明确含义的值。内部函数直接接收这些值，避免沿调用链重复解析、补默认值或用反射探测能力。

把必须同步更新的状态交给一个对象维护，只开放有效的操作。独立的数据字段可以直接读取。给每个字段加一层同名转发无法减少调用者需要了解的细节。

## 观察、失败与取消

一次识别只描述当时的画面。进入下一步前，游戏可能已经切换页面。需要时重新截图确认，尤其是在购买、领取等重复执行会产生副作用的操作前。

| 情况 | 处理方式 |
| --- | --- |
| 画面中没有目标 | 返回未命中，由了解当前任务阶段的流程决定下一步 |
| 动画尚未结束 | 由一层流程管理等待、截止时间和重试，等待期间响应停止请求 |
| 模板损坏、模型加载失败 | 保留原始错误和资源上下文，交给能报告或恢复的边界处理 |
| 用户停止任务 | 让 TaskStopped 传播到任务边界，清理已持有的输入和资源，避免进入重试 |

## 架构检查

面向 main 的 PR 和 main 上的推送都会运行 [Architecture 工作流](.github/workflows/architecture.yml)。检查结果暂不阻塞合并，扫描失败或报告格式异常会让任务失败。Actions 摘要按规则统计，完整 JSON 报告可从 architecture 构件下载。

### Python 函数复杂度

Ruff 使用默认阈值。评审时先看调用者需要了解多少细节，再判断哪些决策和状态应该由同一处维护。例如，连续几层原样转发几十个参数时，先区分会话依赖和单次操作的输入。把所有参数塞进一个上下文对象仍然会让调用者依赖全部细节。

| 规则 | 检查项 | 上限 |
| --- | --- | ---: |
| C901 | 圈复杂度 | 10 |
| PLR0911 | return 语句数 | 6 |
| PLR0912 | 分支数 | 12 |
| PLR0913 | 参数数（含仅限关键字传入的参数） | 5 |
| PLR0915 | 语句数 | 50 |

在仓库根目录复现检查，可在命令末尾追加文件路径缩小范围。

```sh
uvx ruff@0.17.8 check --select C901,PLR0911,PLR0912,PLR0913,PLR0915
```

### Python 条件判断

Python & Manifest Checks 在常规 `ty check` 通过后单独报告两类警告（[#358](https://github.com/Ycituss/Obsyc/issues/358)）。摘要按规则计数，展开 Report Python condition warnings 可查看文件和行号。可在命令末尾追加文件路径，只看正在修改的模块。

```sh
uv run --frozen ty check --warn redundant-condition-strict --warn truthiness-test-of-none-union --exit-zero-on-warning --output-format concise
```

- `redundant-condition-strict` 提示条件恒真或恒假。删除分支前先确认状态能否在两次读取之间变化。例如，截图期间用户可以停止任务，应保留截图后的 `runtime.stopped` 检查。
- `truthiness-test-of-none-union` 提示布尔判断可能混淆 `None` 与其他假值。例如，超时参数为 `0` 表示立即超时、为 `None` 表示使用默认值时，应显式判断 `is None`。

### deslop-please

Errors flagged by `deslop-please` must be fixed from first principles, don't do mechanical moves to hide them.
- `module-cycle` & `tangle`: what is the intended layer of abstraction? Which module should be at which layer?
- `field-leak`: Why we have these fields/functions at all? What are the patterns of use? Can they be hidden behind a narrow interface? Don't fix each leak one at a time, fix them holistically.
- `time-in-test`: what is the test waiting for? Wait for that itself, or pass the clock in and let the test set it.
- Draw a diagram to help user understand the before and proposed after structure.

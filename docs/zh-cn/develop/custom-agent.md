# Agent 扩展开发

Obsyc 的自动化任务由「JSON 入口声明 + Python 自定义动作/识别器」共同构成。JSON 清单负责把任务和可调选项暴露给客户端界面与 MCP 工具，Python Agent 负责画面识别、3D 移动、输入控制与异常恢复。

本文以新增一个名为 `claim_demo` 的独立任务为例，说明从编写 Python 代码到接入界面的完整步骤与运行期约束。

## 新增任务与自定义动作的五步流程

### 第一步：编写动作类

先问放哪。是一个要走路、一直按着键、吃东西，或者在后台跑的任务吗？放 `action/`。分层的任务还做不了这些，L1 以后做得了再搬。写法如下。说的是游戏里某一处的别的任务，放那一处自己的包，写法见下文「游戏里某一处的任务：分层框架」。整张单子在[一个新文件放哪](layered-framework.md#一个新文件放哪)。

在 `action/` 下新建模块（或并入职责相近的现有模块，例如领奖类逻辑统一放在 `action/claim_tasks.py`），继承 `CustomAction` 并使用 `obsyc.agent.registration` 提供的 `@agent_action` 装饰器注册名称。

自定义动作统一使用 `obsyc.<snake_case>` 命名空间：

```python
from __future__ import annotations

import time as wall_time
from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.runtime import Runtime
from obsyc.agent.registration import agent_action
from obsyc.agent.task_control import TaskStopped


def _sleep_stoppable(runtime: Runtime, seconds: float) -> None:
    deadline = wall_time.monotonic() + max(0.0, float(seconds))
    while True:
        if runtime.stopped:
            raise TaskStopped("任务已停止。")
        remaining = deadline - wall_time.monotonic()
        if remaining <= 0:
            return
        wall_time.sleep(min(0.05, remaining))


@agent_action("obsyc.claim_demo")
class ClaimDemoAction(CustomAction):
    def run(self, context, argv) -> bool:
        runtime = Runtime(context)
        params = parse_custom_param(argv.custom_action_param)
        max_retries = int(params.get("max_retries", 3))

        runtime.log("正在检查示例领奖界面……")
        for attempt in range(max_retries):
            if runtime.stopped:
                raise TaskStopped("任务已停止。")
            frame = runtime.capture()
            if frame is None:
                return False
            # 在此调用 OCR、模板匹配或逻辑按键
            _sleep_stoppable(runtime, 0.4)

        runtime.log("示例领奖已完成。")
        return True
```

> [!IMPORTANT]
> 仅当该动作是后续所有任务的前置硬依赖（如 `obsyc.start_game`）时，才在装饰器上设置 `@agent_action("...", stop_on_failure=True)`。普通业务任务保持默认的 `stop_on_failure=False`，单项失败后装饰器会自动保存失败现场截图并放行队列中的下一个任务。

### 第二步：（按需）编写或复用识别器

绝大多数界面判定可直接复用以下两种现成能力，无需新建识别器：

1. **内置 OCR**：在 Pipeline 节点中声明 `"recognition": "OCR"`、`"expected"` 正则与 `"roi"`，或在 Python 动作中直接调用 `runtime.ocr(frame=frame)`。
2. **亮色/色彩过滤模板匹配（`obsyc.ui_template`）**：适合背景半透明变化但图标高亮或具备固定 HSV 色调的游戏 HUD 元素，支持 `gray_limit`、`color` 与 Alpha `mask` 参数，详见 [Pipeline 与模型约定](../protocol/pipeline-schema.md)。

当现有识别方式确实无法表达目标特征时，可在 `recognition/` 下新建类，继承 `CustomRecognition` 并使用 `@agent_recognition("obsyc.<name>")` 装饰：

```python
from obsyc.custom_recognition import CustomRecognition
from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.registration import agent_recognition


@agent_recognition("obsyc.demo_badge")
class DemoBadgeRecognition(CustomRecognition):
    def analyze(self, context, argv):
        del context
        param = parse_custom_param(argv.custom_recognition_param)
        image = argv.image
        if image is None or image.size == 0:
            return CustomRecognition.AnalyzeResult(box=None, detail={"error": "empty frame"})
        # image 已由装饰器完成失焦等待与分辨率校验
        threshold = float(param.get("threshold", 0.85))
        # 计算命中区域 [x, y, w, h]
        return CustomRecognition.AnalyzeResult(box=None, detail={"threshold": threshold})
```

### 第三步：在 `main.py` 显式导入模块

`@agent_action` 与 `@agent_recognition` 只有在模块被 Python 解释器导入时才会写入注册表并挂载到 `AgentServer`。新建独立文件后，必须在 `main.py` 顶部的导入区显式加入：

```python
import obsyc.agent.action.claim_demo
import obsyc.agent.recognition.demo_badge
```

如果漏掉这一步，客户端执行任务时 ObsycFramework 会报告找不到对应的 `custom_action` 或 `custom_recognition`，且 `scripts/build.ps1 -Action Runtime` 阶段可能无法提前发现未引用的孤立文件。

### 第四步：在 `resource/pipeline/` 声明入口节点

在 `resource/pipeline/common.json` 中添加任务入口节点，填入默认参数与毫秒级 `timeout`：

```json
"Obsyc_ClaimDemo": {
  "recognition": "DirectHit",
  "action": "Custom",
  "custom_action": "obsyc.claim_demo",
  "custom_action_param": {
    "max_retries": 3
  },
  "timeout": 90000
}
```

### 第五步：声明任务、选项与双语词条

1. 在对应的 `tasks/*.json` 分片（如日常类放入 `tasks/Routine.json`；若新建了 `tasks/Demo.json` 则必须将其路径追加到根目录 `interface.json` 的 `import` 数组）中声明 `option` 与 `task`：

```json
{
  "option": {
    "Demo_MaxRetries": {
      "type": "select",
      "label": "$option.Demo_MaxRetries.label",
      "description": "$option.Demo_MaxRetries.description",
      "default_case": "3",
      "cases": [
        {
          "name": "3",
          "label": "$option.Demo_MaxRetries.case.3",
          "pipeline_override": {
            "Obsyc_ClaimDemo": {
              "custom_action_param": { "max_retries": 3 }
            }
          }
        },
        {
          "name": "5",
          "label": "$option.Demo_MaxRetries.case.5",
          "pipeline_override": {
            "Obsyc_ClaimDemo": {
              "custom_action_param": { "max_retries": 5 }
            }
          }
        }
      ]
    }
  },
  "task": [
    {
      "name": "claim_demo",
      "label": "$task.claim_demo.label",
      "description": "$task.claim_demo.description",
      "group": ["routine"],
      "default_check": false,
      "entry": "Obsyc_ClaimDemo",
      "controller": ["petit_windows"],
      "option": ["Demo_MaxRetries"]
    }
  ]
}
```

2. 在 `resource/i18n/zh_cn.json` 与 `resource/i18n/en_us.json` 中同步补齐所有新增的 `$` 键（`task.claim_demo.label`、`task.claim_demo.description`、`option.Demo_MaxRetries.*`）。遗漏任一语种都会导致 `tests/test_i18n_integrity.py` 单测失败。
3. 若该任务尚处于实验调测阶段、需要人工预先摆好特定游戏场景，请将其 `group` 设为 `["developer"]` 并加上 `"developer_only": true`，避免误暴露给普通用户或 MCP 自动配置工具。

## 游戏里某一处的任务：分层框架

`src/obsyc/agent/layers/` 是智能体分层框架的公共部分。用它写的功能按游戏里的地方各自成包，层放在包里：`agent/cooking/` 是料理扫描、自动做菜和自动探索，`agent/album/` 是同步万象收藏，`agent/backpack/` 是扫描背包，`agent/crafting/` 是自动制作，`agent/neighbors/` 是扫描喜好，最小，可以照着写。它把「看画面」「操作」「决定做什么」分开，游戏改了界面只用改识别，流程可以脱离游戏测试。

写在 `action/` 里的任务也能用 `agent/layers/` 和 `agent/shared/` 里现成的，例如翻完一份清单、打开背包的一个页签。把自己的 `Runtime` 交给 `RuntimeOps` 就行，自己照常用 `Runtime` 点和按。输入丢了、翻页没有反应，这些怎么处理已经在里面，没看全会说没看全：

```python
from obsyc.agent.layers.l1.runtime_adapter import RuntimeOps
from obsyc.agent.layers.l3.coverage import ListReader, Part
from obsyc.agent.shared.backpack_grid import BackpackCells
from obsyc.agent.shared.backpack_tabs import BACKPACK_TABS
from obsyc.agent.shared.l2.backpack_panel import BackpackPanel

tab = BACKPACK_TABS[0]  # 消耗品
panel = BackpackPanel(RuntimeOps(runtime))
seen, opened = panel.open_tab(tab, panel.open())  # 玩家自己开着的那一页可能停在中间
reader = ListReader(panel, seen, "背包的「消耗品」", opened=opened)
reader.read()
cells = reader.of(BackpackCells(reader.rows.views).cells())
if isinstance(cells, Part):
    runtime.log(f"只看到一部分：{cells.missing}")
```

| 层 | 放什么 | 例子（扫描料理库存） |
| --- | --- | --- |
| 组装入口 `wiring` | 注册任务，构造下面各层并传给 L4，不写逻辑 | `cooking/wiring/inventory_scan.py` |
| L4 功能 | 任务流程和策略：先做什么、何时跳过或停止、写哪些记录 | `cooking/ingredients/l4/inventory_scan.py` |
| L3 宏 | 一段多步操作，返回做完或失败的原因 | `cooking/ingredients/l3/ingredient_list.py` |
| L2 识别 | 从一帧画面读出内容，以及对着画面操作单个控件 | `cooking/ingredients/l2/ingredient_list.py` |
| L1 基本操作 | 截图、点击、拖动、按键、等待，各任务共用 | `layers/l1/ops.py` |

写分层的任务时注意：

- 每层只导入本层和下一层，只有 L1 接触 `Runtime`。`tests/test_layers.py` 会检查，导入错了测试会失败。
- 上面的第一步换成在功能自己的包里建 `l2`、`l3`、`l4` 写代码，再在包的 `wiring/` 加一个注册任务的模块；第三步在 `main.py` 里导入这个 `wiring` 模块。其余步骤不变。
- 物品（有哪些、叫什么、格子里是哪一样）、当前账号、不止一处会出现的画面（跳过提示、「获得物品」页、背包的面板），用 `agent/shared/` 里的模块，不要从别的功能包里导入，也不要另写一份。任务怎么报告、怎么结束，在 `agent/layers/l4/`。
- 测试 L3 和 L4 时用假的下一层，不需要游戏，例子见 `tests/test_cooking_auto_cook.py`。

完整的约束见[智能体分层框架](layered-framework.md)，各层分工的例子见[料理功能统一框架](cooking-framework.md#架构)和[图鉴任务](handbook-tasks.md)。

## 运行期工程规范

### 1. 遵守 `task_control` 协同暂停与停止信号

`@agent_action` 会自动在动作外层建立 `ForegroundSession`（位于 `task_control.py`）。编写动作内部循环时需遵守三条纪律：

- **禁止长阻塞睡眠**：不要直接调用 `time.sleep(5)`。长等待必须拆成 `0.05s` 级别的短步进，每步检查 `runtime.stopped`（或调用会话等待），否则用户点击「停止」或按下 `F11` 后界面会卡住数秒无响应。
- **透传 `TaskStopped`**：如果在动作内部使用了 `try ... except Exception:` 做局部容错，必须在前面先写 `except TaskStopped: raise`，严禁把用户主动停止或窗口关闭异常吞成普通重试。
- **复用单一控制器代理**：不要在循环内频繁直接读取 `context.tasker.controller`（每次属性访问都会在底层替换原生代理句柄），统一通过 `Runtime` 或 `active_session().controller` 访问。

### 2. 通过受保护输入通道配合 `mouse_guard`

所有鼠标点击、拖拽和键盘按键必须通过 `Runtime`（内部已对接 `mouse_guard.py` 与 `ForegroundSession`）提交。严禁在业务模块里自行调用 Win32 `SetCursorPos`、`SendInput` 或 `mouse_event`：

- 受保护通道会在用户按住鼠标键或移动光标时主动礼让，不强抢前台窗口焦点。
- 点击期间自动通过共享内存激活 Rust 侧 `WH_MOUSE_LL` 租约并在结束后补偿还原用户的物理位移。

### 3. 解耦游戏键位与兼容 16:9 / 16:10 坐标

- **逻辑按键优先**：打开手机、地图、背包、交互、跳跃和对话推进时，统一调用 `runtime.press_key("phone")`、`"map"`、`"backpack"`、`"interact"`、`"skip"` 等逻辑动作或读取 `game_keys.py`，不要将默认键 `'m'`、`'e'`、`'f'` 硬编码进业务逻辑。画面上写着「[Esc] 跳过」的动画用 `"skip_cutscene"`：它在游戏里不能改键，和推进对话的 `"skip"` 不是同一个键。
- **分辨率与视口基准**：`petit_windows` 控制器的 `display_short_side` 为 `720`。在 `Windowed16x9` 下截图尺寸固定为 `1280x720`；在 `Fullscreen16x10` 下截图保留原生分辨率（如 `1920x1200` 或 `2560x1600`）。计算 HUD 裁剪框或点击点时，应使用 `game_view.py` 提供的视口换算工具或基于 `frame.shape` 按锚点比例映射，不要在代码里假定帧高度永远等于 `720`。

### 4. 复用 `navigation/` 寻路与定位组件

涉及 3D 场景跑图或相机旋转时，直接复用 `navigation/` 下的既有组件，不要重复造轮子：

- 目标信标视觉追踪使用 `beacon_nav.py` 与 `navigation/controller.py`。
- 野外或海岸方位迷失时调用 `map_return.py` 的 `M` 地图多环定位与方位解算。
- 大角度掉头使用 `smooth_turn.py` 的 S-curve 平滑转镜伺服（该模块保持零 `cv2`/`numpy` 依赖，便于纯逻辑单测）。
- 鱼塘贴岸巡逻可选用 `water_edge.py` 规划贴岸路线，由 `inland_lake_fishing.py` 的寻路策略调用，默认仍使用白线规划。

### 5. 调用 `ort_ctypes` 推理与诊断图脱敏约定

- **零新增推理依赖**：Python 运行包不打包 `onnxruntime`、`torch` 或 `onnx` wheel。加载和运行 `.onnx` 模型统一调用 `ort_ctypes.py`（自动探测并绑定 `obsycfw/onnxruntime_obs.dll`）。
- **并发与回退保护**：跨函数缓存模型实例时须配合 `threading.Lock`，在锁内检查会话实例是否为 `None` 后再执行推理，并处理非 Windows 开发机或 DLL 缺失时的 `cv2.dnn` 回退或明确报错（可参考 `coastal_ai.py` 与 `tests/test_coastal_ai.py`）。
- **UID 遮黑红线**：在动作中保存任何调试截图或采样帧前，必须先通过 `diagnostics.diagnostic_image(frame, full_frame=True)` 遮黑画面右下角和游戏内手机标题处的 UID，禁止直接把原始游戏帧写入磁盘或上报队列。游戏四周可能有黑边，函数不看像素判断，凡是游戏可能占的位置都遮这两处。任务拿到的画面是压成 `1280x720` 的，黑边没被认出来时会一起压进去，函数会向正在运行的任务取原截图的尺寸来补上。在自己开的线程里调用时取不到，要传入 `capture_size`。遮黑后的画面只用来保存和上报，不要再拿去识别。留给玩家的截图（例如焕彩鱼获）用 `capture_original_frame` 取得，没有黑边，拍下时手机也关着，传入 `phone_closed=True` 即可只遮右下角。

### 6. 复用 `game_audio` 采集游戏音频

需要听游戏声音的任务统一使用 `game_audio.py` 的 `GameAudioCapture`，不要另写 WASAPI 采集代码：

- 用 `window_process_id(hwnd)` 传入游戏窗口所属的进程，优先只录游戏本身；拿不到进程或系统不支持时组件会回退到系统回环。
- 用 `with GameAudioCapture(...)` 或在动作的 `finally` 中调用 `stop()` 释放音频设备；读块用 `reader.read(timeout=0.05)`，等待粒度满足停止信号的响应要求。
- 读块循环同时检查 `capture.running` 与停止信号。采集中断不会抛异常，原因在 `capture.error` 中，请写入任务日志。
- 识别计算放在动作自己的线程里，采集线程只负责切块。时间戳语义、性能与隐私边界见 [游戏音频采集](game-audio.md)。

### 7. 复用 `file_io` 执行原子 JSON 写入与跨进程文件锁

需要读写跨进程共享的 JSON 状态或账本文件（例如与 Rust 宿主或多实例共用的记录）时，统一复用 `file_io.py`，不要在业务模块中自行编写平台文件锁或直接覆写目标文件：

- **原子读写**：使用 `read_json` / `write_json`，写入会经临时文件 `fsync` 后原子替换（Windows 侧包含短暂权限冲突退避），避免中途崩溃或并发读取产生残缺 JSON。
- **跨进程锁**：使用 `process_file_lock(path, ...)` 获取排他锁（Windows 调用 `msvcrt.locking`，POSIX 调用 `fcntl.flock`）。与 Rust 侧共享空锁文件时传 `marker=False`。
- **按账号保存的文件**：改用 `read_stored`、`save_stored` 和 `locked_store`，并传入玩家看得懂的名称（参考 `account_state.py`、`shared/account_files.py`、`stats_ledger.py`）。文件系统的报错带有本机路径，其中有系统用户名和 UID，而任务的报错会写进可以导出的日志；这三个函数只抛出 `RecordError`，说明是哪一种记录、出了什么问题。`tests/test_account_file_errors.py` 会报出绕过它们的写法。

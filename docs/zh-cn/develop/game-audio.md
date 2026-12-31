# 游戏音频采集

`src/obsyc/agent/game_audio.py` 提供共享的游戏音频采集组件 `GameAudioCapture`：通过 WASAPI 回环录下游戏播放的声音，转换成 48 kHz 单声道、每块 20 ms 的音频块，交给需要听声音的任务使用。组件经 `ctypes` 直接调用 Windows 音频接口，运行时只依赖 NumPy，不引入新的 Python 包。需要游戏音频的任务应复用它，不要各自再写一份采集代码。

## 音频来源

| 来源 | `source` 值 | 录到的声音 | 使用条件 |
| --- | --- | --- | --- |
| 进程回环 | `"process"` | 只有游戏进程发出的声音，不含音乐播放器、语音聊天和系统提示音 | 传入游戏进程 ID；Windows 10 2004（build 19041）及以上 / Windows 11 |
| 系统回环 | `"system"` | 默认播放设备上的全部声音，即用户听到的一切 | 不传进程 ID 时使用；进程回环打不开时自动回退 |

- 进程回环使用 `ActivateAudioInterfaceAsync` 的「包含进程树」模式。在 Windows 11 build 26300 上实测，它只覆盖目标进程及其直接子进程，孙进程的声音录不到。游戏由主进程发声，传入游戏窗口所属的进程即可。
- 微软文档列出的最低版本为 build 20348，但实际从 build 19041 起即可使用进程回环，因此与 OBS 一样从该版本起尝试。系统版本过低、激活失败或无法打开音频流时，默认回退到系统回环，在 `process_error` 中记录原因并写一条警告日志。
- 构造时传 `system_fallback=False` 可禁止使用系统回环：进程回环打不开，或没有给出进程 ID 时，`start()` 直接失败。
- 目标进程从无声到开始播放，或关闭最后一条音频流时，进程回环会停送 25 到 80 ms（实测），恢复后的块带 `gap`。只要还有一条流在播放，另开或关闭其他流不会中断采集，也不会丢失声音。
- 游戏进程退出后，进程回环不报错，会持续送出静音块。任务需要时请自行检查游戏进程是否存活。
- 系统回环在 `start()` 时绑定当时的默认播放设备，之后用户切换默认设备不会跟随，需要 `stop()` 后重新 `start()`。

## 基本用法

```python
from obsyc.agent.game_audio import GameAudioCapture, window_process_id
from obsyc.agent.navigation.controller import is_win32_controller_info

info = runtime.controller.info
pid = window_process_id(info["hwnd"]) if is_win32_controller_info(info) else None
with GameAudioCapture(pid) as capture:  # pid 为 None 时录系统回环
    if capture.start(stopped=lambda: runtime.stopped):
        reader = capture.reader()
        while capture.running and not runtime.stopped:
            for block in reader.read(timeout=0.05):
                handle(block.samples, block.position, block.t)
    if capture.error and not runtime.stopped:
        runtime.log(f"游戏音频不可用：{capture.error}")
```

`reader.read(timeout=0.05)` 每次最多等待 50 ms，`start()` 在打开来源期间每 50 ms 检查一次 `stopped`，因此可以按 [Agent 扩展开发](custom-agent.md#1-遵守-task_control-协同暂停与停止信号) 的要求及时响应停止信号。

循环条件要同时检查 `running`。采集出错（例如设备被移除）不会向调用方抛异常：采集线程停下，`running` 变为 `False`，原因写在 `error` 中，此后 `read()` 只会等满超时并返回空列表。只检查停止信号的循环会一直空等。

## 接口一览

`GameAudioCapture(process_id=None, *, system_fallback=True, history_sec=6.0)`：

| 成员 | 说明 |
| --- | --- |
| `start(timeout=4.0, *, stopped=...)` | 打开来源并启动采集线程。返回 `True` 表示采集正在运行；打不开时返回 `False`，原因见 `error`。音频服务没有响应时，约 `timeout` 秒后放弃；期间每 50 ms 调用一次 `stopped`，返回真值时立即放弃；`stopped` 抛出异常（例如 `TaskStopped`）时同样放弃打开，异常照常抛给调用方。正在运行时重复调用直接返回 `True`，出错停下后可以再次调用。 |
| `stop()` | 停止采集并释放音频设备；已采集的块仍可读取。也可以用 `with` 语句自动停止。 |
| `reader(since=None)` | 新建独立的读游标（`AudioReader`）。默认从下一块开始；给出 `since` 时从历史中第一个 `t >= since` 的块开始。 |
| `blocks_since(t_min)` | 一次性返回历史中 `t >= t_min` 的块。 |
| `running` | 采集正在运行时为 `True`；采集出错或调用 `stop()` 后立即变为 `False`。 |
| `error` | 采集没有运行的原因（打开失败、设备被移除等）。 |
| `source` | 实际使用的来源：`"process"` 或 `"system"`。 |
| `process_error` | 传了进程 ID 但没有用上进程回环的原因。 |
| `mix_format` | 音频流转换之前的格式（采样率、声道数、位深、是否浮点）。系统回环为设备的混音格式，进程回环固定为 48 kHz 双声道 32 位浮点。 |

`AudioReader`：

| 成员 | 说明 |
| --- | --- |
| `read(timeout=0.05)` | 返回游标之后的新块，最多等待 `timeout` 秒。超时、游标已关闭时返回空列表；采集停止后同样会等满超时，轮询循环不会空转。 |
| `missed` | 因落后超过 `history_sec` 被覆盖而没有读到的块数，早于 `since` 的块不计入。 |
| `close()` | 关闭游标，并唤醒阻塞在 `read` 中的线程。 |

`window_process_id(hwnd)` 返回窗口所属的进程 ID；不在 Windows 上或句柄无效时返回 `None`。

多个任务或线程可以各自持有读游标，互不影响。同一时刻建议只开一个 `GameAudioCapture`，由它的拥有者负责 `start()` 与 `stop()`。

## 音频块约定

`AudioBlock` 的字段：

| 字段 | 含义 |
| --- | --- |
| `samples` | 960 个 `float64` 单声道采样（48 kHz、20 ms），由各声道取平均得到，超出 [-1, 1] 的部分会被裁剪。数组只读，所有读游标拿到的是同一个对象。 |
| `index` | 从 0 开始递增的块序号，不会重复。 |
| `position` | 本块首个采样在流中的位置（单位为 48 kHz 采样）。连续音频里相邻块恰好相差 960；断档处按缺失的时长跳过。做采样级运算请用它。 |
| `t` | 本块首个采样的 `time.perf_counter()` 时间，取自音频引擎的 QPC 时间戳并做平滑，严格递增。 |
| `gap` | 本块开启一段新的连续音频：采集刚开始、来源停送一段时间后恢复，或数据丢失。组件不会为缺失的音频补静音，断档前不足一块（20 ms）的残余音频会丢弃。 |

电平与声道数有关：系统回环在 7.1 声道设备上录双声道的声音，会比在立体声设备上低 12 dB。检测请使用相对电平，不要写死绝对阈值。

系统回环在没有任何程序发声时不送数据，恢复发声后的第一块会带 `gap`。设备混音格式不是 48 kHz 时组件会自动重采样：高于 48 kHz 先经 20 kHz 抗混叠低通再插值，低于 48 kHz 用线性插值上采样，相位在包与包之间保持连续。

## 时间戳语义

`t` 使用 `time.perf_counter()` 时钟。Agent 中的截图与按键时间大多取自 `time.monotonic()` 或 `task_time.monotonic()`，零点与 `t` 不同，而且 Python 3.12 在 Windows 上的 `time.monotonic()` 每 15.6 ms 才更新一次，不能直接与 `t` 相减。需要与声音对齐的截图和按键，请另用 `time.perf_counter()` 记录时刻。

`t` 的精度边界如下：

- **流内相对时间很准**：同一条流内，块与块之间的时间差误差在几十微秒以内。实测间隔 1.5 s 的两段声音，系统回环的时间差误差不超过 15 µs，进程回环为 0。
- **绝对偏移未知**：`t` 是音频引擎处理这段声音的时间，不含扬声器的输出延迟，与真实出声时刻之间的偏移随设备、驱动和来源变化。在两台 Windows 11（build 26300）电脑上实测：
  - 同一段声音，进程回环的 `t` 比系统回环晚 9 到 19 ms。流运行期间这个差值固定（波动不超过 0.03 ms），每次重新开流都会变。
  - 两台电脑的系统回环，从块首采样的 `t` 到读游标拿到整块，分别约 11 ms 与 22 ms（中位数），即两台机器的时间戳含义相差约 10 ms。

> [!IMPORTANT]
> 需要让声音与画面或按键在绝对时间上对齐的任务（例如按节拍按键），应在每次会话开始时校准一次偏移，并且不要在同一个时间模型里混用两种来源。

## 线程与性能

- 采集线程等待 WASAPI 事件，每个音频包（通常 10 ms）唤醒一次，没有忙等；来源不送数据时每 20 ms 检查一次缓冲。WASAPI 缓冲 200 ms，读取线程偶尔卡顿不会丢数据；卡顿超过缓冲时下一块会带 `gap`。
- 采集线程只做格式转换和切块。识别、检测等计算请放在使用方自己的线程里，通过读游标取块。
- 环形历史默认保留 6 s（`history_sec`）。读游标落后超过它时，最旧的块被覆盖，计入 `missed`。
- 实测开销：游戏运行时，采集约占单核 1.9 %（CPU 周期计数）。

## 隐私边界

- 系统回环录到的是用户听到的全部声音，可能包含语音聊天和其他程序的音频。能拿到游戏进程 ID 时优先使用进程回环。
- 组件只在内存中保留最近 `history_sec` 秒的音频，不写盘、不上传。任务如需保存音频用于调试，应在本地保存并在文档中说明，不要随诊断包或遥测上传（遥测边界见 [系统架构](architecture.md#遥测与隐私边界)）。

## 自检与测试

在本机录一段声音并打印统计，不保存音频：

```powershell
uv run --frozen python -m obsyc.agent.game_audio --seconds 10
```

加 `--pid` 并给出进程 ID 时只录该进程，加 `--no-fallback` 时禁止回退到系统回环。输出包括实际来源、流的格式、块数与断档、电平、送达延迟、块间隔偏差和大致的 CPU 占用。打不开来源、没有收到数据或录制中途出错时，退出码为 1。

`tests/test_game_audio.py` 不打开任何音频设备。它用模拟数据覆盖格式解析、声道合并、重采样、时间轴、采集线程的启停和读游标，并用 Python 实现的假 COM 对象走真实的虚函数表，检查 WASAPI 调用顺序、引用计数与完成回调的生命周期。

## 已知限制

- 仅支持 Windows（WASAPI），其他平台上 `start()` 返回 `False`。
- 进程回环只覆盖目标进程及其直接子进程（实测）；游戏退出后持续送静音。
- 不跟随默认播放设备的切换；设备被移除时采集停止，`error` 给出原因，可以再次 `start()`。
- 短于 30 ms 的停送要等后续 3 个音频包的时间戳互相印证才能确认。在标出 `gap` 之前，会有约 20 ms 音频的 `t` 与 `position` 偏早，偏差等于停送的时长。
- 驱动不提供时间戳的音频流按读取时间估算 `t`，短于 0.5 s 的停顿不会标成 `gap`。
- 通过 `ssh` 等远程命令运行在会话 0 时，进程回环能打开，但录不到桌面会话中游戏的声音，只有静音。远程测试请用系统回环，或在用户桌面会话中运行。

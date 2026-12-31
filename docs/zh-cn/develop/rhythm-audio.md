# 节奏挑战音频识别

「自动节奏挑战」默认用游戏音频识别主持人的示范动作。开启音频时不跑视觉姿态识别，也不按轮退回视觉谱面：每一轮的按键位置取自对齐到预编码谱库的谱面，方向（A/W/D）从音频里听；对不上谱面的轮次按检出的音符回放。开唱前，常驻辅助在截屏循环里读一次「本场曲目」卡片，这首歌的会话只按卡片点名的谱面对齐。进入挑战时读一次屏幕上的 banner 作为入口；进入后整场不再截屏，LISTEN/PLAY 由 whoosh 提示音、拍子时钟和锁定谱面的网格驱动。关闭「音频识别」开关（或这一场改用视觉）时走视觉识别：截屏识别 banner 和主持人的动作，同样读曲目卡、对齐到这个谱库，见「视觉对齐谱面」。

## 适用范围

- 进入星空街市阿莱舞台的「节奏挑战」后，常驻辅助检测到节奏挑战 banner 时启动一场会话。
- 开唱前的自由按键阶段（屏幕底部显示「按W键，做向上动作」等按键提示）里，常驻辅助识别该提示后每隔一段随机时间随机按一次 A/W/D，提示自动节奏已生效；提示在正式 LISTEN 开始时消失，之后照常按 banner 启动会话（见下文「自由按键阶段」）。
- 开启音频识别时，主持人示范音效的模板匹配给出每一轮 LISTEN 听到的音。谱面追踪器把它对齐到谱库里某张谱的某一轮：位置按谱面，方向按每个音位置上的 A/W/D 得分在同键谱型下选出（见下文「谱面锁定」）。
- 开唱前，屏幕中间会显示「本场曲目」卡片（曲名和难度）。常驻辅助看到卡片的标题（开启音频识别时，听到卡片的音效也算）就读出曲名，这首歌的会话只按它的谱面对齐，音频和视觉都一样；没读到卡片时按全部谱面识别（见下文「曲目识别」）。
- 某一轮对不上谱面时，改按这一轮检出的音符回放，日志写明原因；没有检出音符时这一轮不按，不会切回视觉姿态解析，PLAY 期间会继续补入晚到的音符。音频会话启动失败、或开局前录不到游戏声音（游戏被静音）时，这一场改用视觉识别。
- 视觉识别把每轮 LISTEN 看到的主持人动作对齐到同一个谱库：位置按 banner 定出的谱面网格，方向按看到的动作在同键谱型下选出；对不上谱面的轮次按看到的动作回放（见下文「视觉对齐谱面」）。
- PLAY 段只按谱面回放按键，这段音频不参与判定。

## 模块与职责

| 文件 | 职责 |
| --- | --- |
| `src/obsyc/agent/rhythm_dsp.py` | 检测用到的信号处理（NumPy 实现，不依赖 scipy）：Butterworth 滤波器、overlap-save 流式滤波、分块频域相关、多相重采样、HPSS、峰值查找与 WAV 读取 |
| `src/obsyc/agent/rhythm_audio.py` | 模板加载、流式检测器、离线分析、小节与回合组装 |
| `src/obsyc/agent/game_audio.py` | 共享的游戏音频采集 `GameAudioCapture`（见 [游戏音频采集](game-audio.md)）：游戏进程回环或系统回环，48 kHz 单声道 20 ms 块与最近 6 s 历史 |
| `src/obsyc/agent/rhythm_audio_runtime.py` | 读取游戏音频、预卷、检测线程、拍子时钟、谱面追踪与 LISTEN/PLAY 相位 |
| `src/obsyc/agent/rhythm_charts.py` | 预编码谱库：读取 `charts.json`、同键谱型、方向分配（调试 UI 共用） |
| `src/obsyc/agent/rhythm_chart_tracker.py` | 现场谱面对齐（音频与视觉共用）：谱面假设打分、出谱与锁定、各曲速的轮次网格与网格拟合 |
| `src/obsyc/agent/rhythm_song_card.py` | 曲目识别：「本场曲目」标题的模板匹配、卡片音效 `SongCardCue`、曲名与难度的 OCR 和谱库匹配 |
| `src/obsyc/agent/rhythm_vision.py` | `run_rhythm_session` 的相位机与按键调度，`RhythmAudioSource` 接口，谱面回放与逐键定向，视觉对齐谱面（`_VisionChart`），自由按键提示识别（`detect_free_press`）与单键点击 `tap_rhythm_key` |
| `src/obsyc/agent/rhythm_free_press.py` | 自由按键阶段的试按状态机：连续确认、随机间隔、随机按键与退出 |
| `src/obsyc/agent/rhythm_report.py` | 一场的失败报告：会话运行时记录的类别、计数与时长，出错时生成匿名事件 `rhythm_session`（见「失败遥测」） |
| `src/obsyc/agent/action/assist/kinds/rhythm.py` | 读取 `Obsyc_Assist_Rhythm_Audio`，按游戏窗口所属进程启动和停止采集，读取谱库，在截屏循环里读曲目卡并交给会话（音频与视觉都用），检测自由按键阶段并随机试按，记录降级日志，为出错的一场发送失败遥测 |
| `resource/audio/rhythm/` | `a.npy`、`w.npy`、`d.npy`、`whoosh.npy`、`countdown_beep.npy`、曲目卡音效 `song_card.npy`，以及 24 张预编码谱面 `charts.json` |
| `resource/image/rhythm/song_card_header.png` | 曲目卡标题「本场曲目」的模板 |
| `resource/image/rhythm/free_press_w.png` | 自由按键阶段 W 按键提示条「按W键，做向上动作」的模板（透明背景，只保留提示条与文字） |
| `tests/rhythm_audio_debug/` | 录屏调试 UI：把预编码谱库对齐到录屏，核对逐轮选键并编辑谱面 |
| `client/src/features/assist/ResidentAssistModal.tsx` | 「自动节奏挑战」卡片里的「音频识别」开关 |

## 运行链路

```text
GameAudioCapture：游戏进程回环（系统不支持时为默认播放设备的系统回环）
  -> 48 kHz 单声道 20 ms 块，保留最近 6 s（采集线程）
  -> begin_session() 建立读游标，先回放最近 2.6 s（预卷；从 PLAY banner 进场时回放到它的 LISTEN 小节的 whoosh 之前，约 4.4 s），再跟读新块；带上开唱前读到的曲目卡时，追踪器只对齐卡片点名的谱面
  -> 检测线程：300-6000 Hz 带通 -> A/W/D 与 whoosh 模板 NCC -> 弱音 HPSS 复核
  -> 3-2-1 倒数 beep 给出初始 beat_period 与 beat_zero（拍子时钟）
  -> whoosh 标记 LISTEN 小节起点；每个新的有效 whoosh 以递减权重（0.3 到 0.01）融合进拍长
  -> banner_phase() 从首个 banner 所在小节的 whoosh 起给出 LISTEN/PLAY（whoosh 被盖住时，读到曲目卡的首场从这首歌的 3-2-1 起，否则从 banner 起），有效 whoosh 在 0.3 s 容差内重锚相位
  -> 谱面追踪器在每个曲速自己的网格上给听完的轮次打分；只剩一个曲速后相位跟随它的网格，锁定谱面后跟随拟合网格
  -> 每个 PLAY 开始时向追踪器要本轮谱面：位置按网格，每次按键前按已听到的 A/W/D 得分重选方向
  -> 对不上谱面时，从拍子时钟的 LISTEN 起点按 whoosh 推导的 bar 取 LISTEN 音符，吸附到拍子网格（每拍 4 格），按 whoosh 拟合出的标准 bar 排程
  -> 沿用 t_play + offset + replay_bias 的调度与按键
```

采集线程只做格式转换和切块，检测线程用自己的读游标独立消费，HPSS 复核不会阻塞采集。检测线程与会话共用检测器：每喂一个块只持锁一次（补静音时逐块释放），HPSS 复核在锁外运行，复核通过的音再持锁写入，会话读取按键得分最多等一个块。采集丢失的音频（`gap` 或读游标落后被覆盖的块）按 `position` 以静音补进检测器，最多补到检测器回看的 2 s（HPSS 复核窗口），紧随其后的检测时间仍然正确；3-2-1 也在补齐静音的同一条时间轴上搜索。检测线程检出音符后立即写入检测器列表，`run_rhythm_session` 在 PLAY 期间持续读取新的音符，所以最后一个 LISTEN 音符即使在 PLAY 开始后才检出，也不会丢。

## 音频模板与检测

主持人示范音效是固定样本。`resource/audio/rhythm/` 保存 48 kHz 单声道模板：

- `a.npy`、`w.npy`、`d.npy`：0.40 s 窗口的 A/W/D 示范音效。
- `whoosh.npy`：0.35 s 的小节开始提示音。
- `countdown_beep.npy`：0.35 s 的 3-2-1 倒数提示音，用于拍子时钟和离线分析的曲目切分。

检测在 300-6000 Hz 带通信号上做归一化互相关（NCC）。强音直接接受，弱音等其后 `VERIFY_DELAY = 0.30 s` 的音频到齐，再取截至最新块的 2 s 原始音频，降到 22.05 kHz 后做谐波/打击分离（HPSS），只对打击部分带通一次（与离线 `key_curves` 的处理相同），在模板应在的位置 ±12 ms 内复核，避免被持续的音乐掩盖。同一个键 `NOTE_MIN_GAP = 0.12 s` 内的多次检出算一个音：一个声音的相关峰可能有两个尖，复核也可能再找到已接受的音；谱面里同键的音至少相隔 227 ms，离线峰值查找也按这个间距。

| 阈值 | 取值 | 作用 |
| --- | --- | --- |
| `RAW_ACCEPT` | A 0.55 / W 0.45 / D 0.55 | 带通 NCC 达到该值直接接受 |
| `RAW_FLOOR` | 0.40 | 低于该值不进入 HPSS 复核 |
| `HPSS_THR` | A 0.55 / W 0.50 / D 0.55 | HPSS 复核后的接受阈值 |
| `WHOOSH_THR` | 0.50 | 小节提示音的检测阈值 |
| `COUNTDOWN_THR` | 0.60 | 倒数 beep 的检测阈值 |

A 模板的参考点比真实发声晚一个十六分音符，因此 `KEY_TIME_OFFSET["A"] = -0.1363`，W/D 不做偏移。

![A/W/D 模板的时域与频谱](../../images/rhythm-audio/audio-templates.png)

*0.40 s 窗、300-6000 Hz 的 A/W/D 模板。*

![逐采样 NCC 曲线](../../images/rhythm-audio/ncc-curves.png)

*一个小节的逐采样 NCC，虚线是视频姿态标签。*

![音符与背景分数分布](../../images/rhythm-audio/score-distribution.png)

*音符时刻与背景的分数分布，背景 p99.9 约为 0.36。*

![弱音 HPSS 复核](../../images/rhythm-audio/hpss-vs-raw.png)

*弱 W 的带通分数 0.44，HPSS 后 0.86。*

![其他角色按键的拒识](../../images/rhythm-audio/interference-rejection.png)

*其他角色的按键是另一套音色，模板分数 0.12 到 0.17。*

## 信号处理与性能

检测用到的信号处理都在 `rhythm_dsp.py` 里用 NumPy 实现，项目不依赖 scipy。每个函数对应一个 scipy 函数，在 `tests/test_rhythm_dsp.py` 里与 scipy 生成的参考数据比对，误差在 1e-12（相对输入幅度）以内：

| `rhythm_dsp.py` | 对应的 scipy 函数 | 做法 |
| --- | --- | --- |
| `butter_zpk`、`butter_impulse_response` | `signal.butter`、`signal.sosfilt` | 由零极点直接求冲激响应，截断到衰减至 1e-13 以下，滤波改为 FIR 卷积 |
| `FirStream`、`fir_filter` | `signal.sosfilt`（带 `zi`） | overlap-save 分段 FFT 卷积，流式与整段结果一致 |
| `BlockCorrelator`、`correlate_valid` | `signal.fftconvolve` | 均匀分块频域卷积（UPOLS），四个模板共用一次块 FFT |
| `Resampler` | `signal.resample_poly` | 多相 FIR 重采样，支持流式分段输出 |
| `hpss_percussive`、`hpss_percussive_range` | `signal.stft`、`ndimage.median_filter`、`signal.istft` | 中值用固定比较网络按帧块计算，只算复核需要的帧 |
| `find_peaks` | `signal.find_peaks` | 支持 `height` 与 `distance` |
| `read_wav` | `io.wavfile.read` | PCM 与 IEEE float WAV，PCM 缩放到 [-1, 1] |

参考数据 `tests/fixtures/rhythm_dsp/reference.npz` 由同目录的 `make_reference.py` 生成。scipy 只在重新生成时临时装入，不进入项目依赖：

```bash
uv run --no-project --with numpy==1.26.4 --with scipy==1.13.1 python tests/fixtures/rhythm_dsp/make_reference.py
```

流式检测每 20 ms 块做一次带通、一次四模板相关和一次能量归一化。每个模板位置的 NCC 只算一次并保存，峰值判定不随块边界变化，whoosh 取扫描窗内的真实峰值。用一段 198 s 的实机录屏逐块回放，一台笔记本和一台台式机上每块平均都不到 0.5 ms，p99 不到 1 ms。一次 HPSS 复核在空闲的笔记本上约 9–12 ms，机器繁忙时更久；它只在出现弱音候选时运行，在检测线程里、检测器锁外执行，既不阻塞采集线程，也不挡住读取谱面的会话线程。在那台台式机上，未进入挑战时回环采集约占一个核的 2%，挑战中采集加检测约 4–5%；按键等待的时间误差与关闭音频时相同。

## 谱面与回放时序

- whoosh 标记 LISTEN 小节起点，PLAY 小节从 `whoosh + bar` 开始；小节只用来切回合，不决定格子。
- 3-2-1 的三个 beep 等间隔，间隔即初始 `beat_period`，第一个 beep 为 `beat_zero`；网格按拍展开，每拍 `BEAT_SUBDIVISIONS = 4` 格。
- 倒数只有两个间隔，直接自由运行会漂移（同一首歌两场给出 699–709 ms 的估计，录音里的真实值约 705.5–706.6 ms）。因此拍长用新识别的有效 whoosh 加权融合：
  - whoosh 每 2 个小节响一次。每个新的有效 whoosh 相对上一个有效 whoosh 的间隔给出一次拍长观测；漏检时按当前拍长推断跨了几个 2 小节间隔，再均摊。
  - 观测以权重 `w` 融入当前拍长：`beat_period += w * (obs - beat_period)`。
  - 权重曲线为 `w = 0.01 + 0.29 * (1 - s^3)`，其中 `s = min(1, 小节数 / 34)`：开局 0.3，第 17 小节约 0.264，第 30 小节约 0.10，第 34 小节（约第 17 轮）降到 0.01，之后保持 0.01。
  - 每个 whoosh 只处理一次。3-2-1 只提供拍数和初始相位。
- 合成相位从首个 banner 所在小节的 whoosh 自身的时间起算：落在 banner 推算的小节起点前 0.5 s 到后 0.15 s 之间的 whoosh，还没听到所在小节的音也可以用；whoosh 被盖住时见下文「谱面锁定」。从 PLAY banner 进场时，它的 LISTEN 小节早一个 bar 开始：曲速已知（读到曲目卡，或倒数只对得上一个曲速）时，在早一个 bar 的位置用同一个窗口找 whoosh，否则在 banner 前 1.5–4.0 s 里找。两首数半拍的慢歌，首场的第一个 banner 在小节开始半拍后才出现：最后一声倒数盖住了 whoosh，半拍后还有一个像 whoosh 的音（实机一场 banner 比小节起点晚 389 ms）。读到曲目卡的首场按 `opening_banner_beat` 把 banner 推算的起点再提前半拍，否则窗口里只剩那个半拍后的音，整场晚两个十六分。会话入口的 banner 帧只用来进入挑战：常驻辅助每 0.1 s 轮询一次，看到 banner 会晚一些，而游戏的声音比对应的画面晚约 0.1 s 才到达回环，所以在音频时钟上，首个 banner 帧与所在小节的起点相差几十毫秒，每场都不同（实机四场为 -57 到 +24 ms）。从 banner 帧起算时，这个偏差会加到整场每一次按键上，所以它只写进日志。
- 每个有效 whoosh 到达时，把合成相位重锚到它预测的 LISTEN 起点。只有与拍子时钟预测的偏差不超过 `PHASE_ANCHOR_TOL = 0.3 s` 时才接受，用来拒绝 whoosh 形状的误检。漏检段在两个锚点之间按修正后的拍长自由运行。
- 每个回合的格数由 `beats = round(bar / beat_period)` 决定：4/4 和 4/2 都是 4 拍，16 格；2/4 是 8 格；3/4 是 12 格。4/2 那首只是小节更短，拍子结构不变。
- 默认 `bar = 2.181 s`；检测器拿到两个 whoosh 后，用间隔中位数反推并更新 bar。
- 每个 PLAY 开始时取 LISTEN 音符。窗口起点吸附到拍子时钟上离 `t_listen` 最近的 LISTEN 起点：`t_listen` 是会话发现切换的时间（首轮是 banner 帧，之后是相位轮询），总比真实起点晚一点，不吸附时落在第一拍上的音符会被挤出窗口。窗口长度用 whoosh 推导出的 bar，合成相位的间隔会抖动，不用来定窗口；`_refresh_beat()` 把 `beat_zero` 锚到离窗口起点最近的有效 whoosh，当前 whoosh 漏检时自然退回上一条格线，不会误用更新的 whoosh。
- 按键排程使用 whoosh 拟合出的标准 bar。`t_play - t_listen` 是合成相位的间隔，相位在小节中途重锚或轮询抖动时会变化（实测 2.75–2.88 s，真值 2.82 s）。直接拿它当 PLAY 的 bar 长度，会让整个小节的音符整体提前或延后。现在用 `bar_period`（拍子时钟推得的 bar）替换这个间隔，谱面 offset 加上 `bar_period - bar_dur` 的修正；PLAY 期间晚到的音符同样修正：本轮的 LISTEN 起点和修正在 PLAY 开始时就定下，那时一个音都还没检出也一样。已经晚过 `CHART_LATE_SKIP_SEC = 0.05 s` 的音（谱面音或检出音）跳过不按，免得落进下一个音的判定窗。
- 过滤后的音符吸附到拍子网格（`beat_zero + k * beat_period / 4`），点击使用格点时间；没有 3-2-1 的中途进场才退回 `bar / 4` 网格。吸附只消除检测抖动，不做全局时移。
- 只有带 LISTEN 音符的 whoosh 才用于重锚合成相位，启动相位的 whoosh 由 banner 时间约束，音乐里的 whoosh 形状误检不会凭空造出回合。锚定之后相位跟随修正后的拍子时钟，连续漏检 whoosh 不会中断会话。
- 会话结束：锁定谱面后，在它最后一个 PLAY 小节结束时收尾（见下文「谱面锁定」），它连续 `LOCKED_UNHEARD_ROUNDS = 2` 轮一个音都没听到时提前结束。没有锁定谱面时由音频活动判定：连续 3 个小节没有检出任何音符（庆祝或回到大厅）时结束，还没检出过音符时从相位钟起步算起；开局 20 s 内不按这条规则结束。采集中断或检测线程退出时立即结束。结束时 `banner_phase()` 返回 `None`，会话再按 4.2 s 无相位超时退出。
- 单个异常的小节间隔（漏检导致 2–3 倍 bar）会被替换：音频模式以 `bar_period` 为参照，视觉模式以最近 5 个实测间隔的中位数为参照，攒够 3 个才开始核对。修正 `t_listen` 后再取谱面。参照只取实测的间隔，不取替换值，所以首个 banner 看得晚、首轮量短的一次误差不会带坏之后各轮。两首慢歌的 3-2-1 按半拍数：有谱库时，倒数间隔只与半拍相符就按 8 声一个小节算，`bar_period` 仍是整小节，不会被当成一半。
- PLAY 开始时还没有检出音符的回合，由 `round_notes()` 找最近的 whoosh；whoosh 漏检时按上一个锚点加 bar 外推。
- 会话时钟（帧时间、相位与按键排程）使用 `time.perf_counter()`，与音频块的 `t` 是同一个时钟，`clock_offset` 恒为 0。Windows 上 Python 3.12 的 `time.monotonic()` 每 15.6 ms 才走一格，按键时间会随之抖动。
- 谱面 offset 相对 `t_listen` 计算，排程时加在 `t_play` 上，再加 `bar_period - bar_dur` 的修正，两次轮询的时机正好抵消：按键时间等于 `note.t + bar_period + AUDIO_REPLAY_BIAS`，即示范音之后一个标准 bar 再加 bias，与 banner 识别延迟和相位轮询都无关。音符时间按音频块的 `t` 换算，同一段连续音频内的时间差精确到采样。
- 从 LISTEN banner 进场时，详细日志记一次 banner 比首个 whoosh 晚多少（whoosh 被盖住时记一次从 3-2-1 倒数还是从 banner 起步）。每轮记一行：用了谱面时写谱面轮次、方向与谱型、补按了几个未检出的音（还没锁定时，网格与会话给出的 LISTEN 起点相差 30 ms 以上也写网格校正：第一轮的起点来自 banner，开头的音也可能把起点挪动整十六分），没用谱面时写原因；再加按键实际按下时间相对计划时间的平均与最晚偏差，以及发键耗时，用来核对按键是否按计划落下。
- 按键落点由 replay bias 决定：视觉为 `DEFAULT_REPLAY_BIAS = -0.055 s`，音频为 `AUDIO_REPLAY_BIAS = -0.13 s`。游戏的声音到达进程回环比对应的画面晚约 0.1 s：实机录制里，横幅比 whoosh、主持人的动作比它的音、屏幕下方的按键图标亮起比玩家的 PERFECT 音，都早约 0.1 s。旧值 -0.0175 s（视觉 bias 加姿态分类器约 37.5 ms 的滞后）假设采到的声音就在拍上，结果按键比主持人的拍晚约 113 ms：PERFECT 音比主持人的音晚 103–120 ms，按键图标亮起比主持人起手晚约 112 ms，两种测法一致。新值补上这段输出延迟和按键输入延迟。实机上视觉按键还会再提前 `VISION_CAPTURE_LAG = 0.07 s`（见「视觉对齐谱面」的按键一条）。
- PLAY 期间新检出的音符按 offset 插入待点击列表，插入位置不会早于已经点击的游标。

## 谱面锁定

每首歌的三个难度各有一张预编码谱面（`resource/audio/rhythm/charts.json`，共 24 张）。谱面固定每一轮的节奏和哪几个音同键；按键本身每局每轮重新随机，所以谱库只存格位和同键谱型，不存按键。`rhythm_charts.py` 读取谱库，调试 UI 也用它。

会话先听完每个 LISTEN 小节再回放，所以追踪器（`rhythm_chart_tracker.py`）不做预测，只把听到的对齐到谱面：

- 假设：一张谱，加上会话第一轮对应它的第几轮。每张谱的每一轮都可以是第一轮，中途进场也覆盖。开局前听到 3-2-1 时，偏向从第一轮开始、曲速与倒数间隔相符的谱（慢歌按半拍数 8 下）；倒数只与一个曲速相符时，在轮次定下之前用它作会话的 bar，这个曲速的谱全被淘汰后就不再用。
- 打分：每一轮在每个曲速的网格上，取 24 个半十六分格的 A/W/D 得分（池化的模板 NCC，每格 ±0.35 个十六分）。谱面预测的音听到了（不低于 0.40）各加 1 分；预测的音明显没有（低于 0.30）、整十六分上多出响音（不低于 0.50）各扣 2 分；按同键谱型选出的方向比逐音自由选方向少多少分，再扣多少。落后最佳假设 8 分以上的假设淘汰，只在打过分的曲速里淘汰：还没定位网格的曲速只有先验分，不会被碰巧先对上的错曲速淘汰。
- 出谱：最佳假设的格位领先其他格位组合至少 2 分，且这一轮最多 1 个预测音没听到、最多 1 个多出的音，才按谱面回放；否则这一轮按检出音符回放，日志写明原因（领先不够、没听到、多出、一个都没听到）。
- 锁定：某个假设领先所有其他假设 6 分、且至少打过 2 轮时锁定。锁定后，用已出谱轮次里匹配上的检出（减去各键的 `DELTA`）和 whoosh，以谱面 bar 为先验做最小二乘，拟合网格起点和 bar，偏离超过 25 ms 的点剔除，单个晚到的主持人音或漏检的 whoosh 不会挪动按键。只有和最新一次出谱用同一条网格（相差不超过半个十六分）的轮次参与拟合：网格被音符挪动整十六分之前出谱的轮次，音都对到了错的格上。锁定后预测音没听到不再拒绝这一轮：主持人的示范音实测可能晚 46–52 ms，回放应留在网格上。
- 网格：每个曲速各有一条轮次网格，从会话给出的第一个 LISTEN 起点按谱库 bar（精确到 0.02%）展开，再用落在格线 ±60 ms 内的 whoosh 的中位偏差校正。会话给出的某一轮 LISTEN 起点只用来在网格上找是第几轮，会话相位漂移不会挪动格子。`advance` 在每个曲速自己的网格上给证据已完整的轮次打分，不等会话来问；只剩一个曲速时它就是会话的 bar（whoosh 间隔的估计在谱库曲速 ±2.5% 内时也吸附到谱库曲速），相位钟改用它的网格，锁定后改用拟合网格。
- 方向：每个音在格点附近 ±0.5 个十六分（不超过与相邻音间距的一半）取 A/W/D 得分，枚举谱型里 X/Y/Z 到 A/W/D 的所有一一对应，取总分最高者。每次按键前按当时听到的全部证据重选一次，已按下的音不变。得分不低于 0.55、且领先次高键 0.15 的音为高置信；高置信的音与谱型矛盾时，这一轮按音频方向，日志写明。
- 出谱时还有证据没完整的轮次是临时谱面：第一个音按下前再向追踪器要一次，届时不再成立就改按检出音符。迟到超过 50 ms 的谱面音跳过，不补按。
- 收尾：锁定谱面的最后一个 PLAY 小节结束 0.1 s 后，`banner_phase()` 返回 `"END"`，会话结束。主持人每个 LISTEN 小节的音都会响，所以锁定谱面连续 2 轮预测的音一个都没听到（各键得分都低于 0.40）时，说明玩家离开了挑战或游戏的声音没了：`banner_phase()` 返回 `None`，会话不会按锁定谱面一直按到歌曲结束。追踪器在 `advance` 给锁定谱面的轮次打分时记下这一轮有没有听到音（`unheard_rounds()`），锁定改变时清零。

开局的 whoosh 可能被音乐盖住。等不到 banner 所在小节的 whoosh 时，读到曲目卡的首场先按这首歌的 3-2-1 起步（见下文「曲目识别」），听不出倒数时相位钟改从 banner 起步：首个 banner 帧减去 `BANNER_LAG_SEC = -0.02 s`（即往后推 20 ms）当作这一小节的起点（实机四场的首个 banner 帧比小节起点早 57、41 ms，晚 7、24 ms）。旧值 0.10 s 沿用了早先约 130 ms 的 banner 延迟，起点因此早 76–157 ms，超过半个十六分，按音符相位对齐时网格会整体早一个十六分。这样的起点可能偏几十毫秒，所以每个曲速的网格要先按检出音符的十六分相位对齐：取它各 LISTEN 小节里检出音符相对十六分格的圆周平均，至少 6 个音、合成长度不低于 0.75 才算对齐（实机里错误曲速的 6 个音也到过 0.63–0.65）。读到曲目卡时，已知谱面的网格直接按主持人的音定位，见下文「曲目识别」。三十二分音符落在半格，只会削弱一致性，不会带偏方向。对齐之前，这个曲速的轮次不打分，也不参与比较；错误曲速的音符一轮之内就偏离它的十六分格，很少能对齐。锁定谱面之前，开局 20 s 内连续几个小节检不出音符也不结束会话：有的歌头几轮每轮只有两个音，可能全被音乐盖住，网格已经放好时也一样。

banner 看得晚时，从 banner 起步的起点可能晚到 0.4 s（实机一场晚 0.39 s），超过两个十六分，按音符相位对齐的网格会错开整十六分。之后的 whoosh 会把它定准：在每个曲速的网格上取各 whoosh 相对所在轮次起点的偏差，只看落在起点窗口里的（起点前 `START_EARLY_SEC = 0.5 s` 到后 `START_LATE_SEC = 0.15 s`，即等 whoosh 的窗口），按 60 ms 宽分组。有 `WHOOSH_TIMING_MIN = 2` 个 whoosh 对上同一个偏差时，网格按它们的中位偏差放置，从此只有 whoosh 对上最多的曲速参与比较：错误曲速上的 whoosh 每轮偏开整十六分，对不到一起。单个像 whoosh 的音不算数：两首慢歌在首个 whoosh 半拍后还有一个这样的音。whoosh 或倒数给出的精确起点也这样核对，窗口两边都放宽到 0.65 s，起点自己的 whoosh 算在偏差 0 那一组；对上另一个偏差的 whoosh 比这一组多时，网格挪过去，所有曲速照常参与比较；不过两个 whoosh 也可能碰巧对上错误曲速的网格，所以假设已全部淘汰的曲速，只有它的 whoosh 对上的最多时，才因网格挪动而恢复（见下文「曲目识别」）。开局后 whoosh 被盖住几轮时，另一张谱（常是同一首歌的另一个难度、错开几轮）可能在 whoosh 定时之前就在错开的网格上锁定：whoosh 把锁定曲速的网格定在离拟合网格半个十六分以上的地方时，解除锁定，这个曲速的轮次按 whoosh 的网格重新打分。

## 曲目识别

开唱前半分钟到一分钟，屏幕中间会显示「本场曲目」卡片约 2.7 s，写着曲名和难度（如「困难节奏」），同时响起卡片自己的音效：几下敲击，接着是唱片转起来的声音。每首歌都有这张卡；参考录屏里卡片到第一个 whoosh 隔 28–62 s，随歌而定，同一首歌每次相同。常驻辅助每截一帧就检查一次这张卡（`rhythm_song_card.py`），画面和声音任一路触发即读卡（声音只在开启音频识别时听），音频和视觉的会话都用它：

- 画面：在标题区域（1280×720 下 x 540–740、y 118–170）用 `song_card_header.png` 做模板匹配（`TM_CCOEFF_NORMED`），不低于 `HEADER_THRESHOLD = 0.75` 即卡片在屏上。实机 5 张卡在首帧之后都是 0.98–1.00，其他 5558 帧最高 0.38；每帧中位耗时 0.23 ms。16:10 画面与 banner 一样，按上边缘和中心两种锚定搜索。
- 声音（只在开启音频识别时）：`SongCardCue` 逐块听游戏音频。会话之间由常驻辅助调用 `song_card_cue()`，它用自己的读游标，从不等待。每个 20 ms 块取最近 2048 个采样（Hann 窗），算 200 Hz–12 kHz 内 32 个对数间隔频带的能量（dB）；最近 60 帧（1.2 s）与模板 `song_card.npy` 各自减去每个频带的均值后求相关，不低于 `CUE_THRESHOLD = 0.7` 即听到卡片，起伏不到 2 dB 的窗口（近乎静音）不算。实机 5 张卡为 0.90–0.94，23 段参考录音为 0.81–0.94（另一段录音开始时卡片已经出现），其他时间最高 0.46，没有误触发；每块约 0.2 ms。卡片出现约 1.1 s 后听到，之后 `CUE_WINDOW_SEC = 3 s` 内不看模板分数也读卡。

触发后对曲名和难度区域（x 400–880、y 445–520）做 OCR，每 0.3 s 最多一次。曲名与谱库里的曲名做模糊匹配，相似度不低于 0.6、且领先次佳 0.15 才算读出；难度取「简单 / 中等 / 普通 / 困难」，读不出难度时卡片点名这首歌的三张谱。难度行比曲名晚约 0.3 s 出现：只读出曲名的卡在 5 s 内继续重读，读出难度就补上，仍按第一次读到的时间计；读出难度的卡 5 s 内不再重读。一张卡在 `SONG_START_SEC = 75 s` 加这首歌最长谱面的时长、再加 15 s 内有效，这期间开始的会话都用它。

会话开始时把卡片交给 `begin_session(song=...)`（视觉交给 `run_rhythm_session(song=...)`，见「视觉对齐谱面」），追踪器的 `know()` 只给卡片点名的谱面打分，它们的曲速从一开始就是会话的 bar。卡片读出后的第一场会话，如果在卡片后 75 s 内开始，就是从这首歌的第一轮进场的，追踪器偏向谱面的第一轮。漏看 LISTEN banner、从 PLAY banner 进场时也一样：从 whoosh 起步时追踪器的第 0 轮就是这一轮，从 banner 起步时第 0 轮是下一轮，偏向随之顺延一轮（开局前听到 3-2-1 时的偏向也这样顺延）。按倒数起步和首个 banner 晚半拍，只用于从 LISTEN 进场的首场。

从 banner 起步时，在 whoosh 定时之前，已知谱面的网格不等音符的十六分相位一致，直接按主持人的音定位：对已知谱面的每个第一轮（不论是否已被淘汰：定位不能取决于它所定位的轮次打出的分）取接下来 4 轮的谱面音，在起点窗口内（起点前 0.5 s 到后 0.15 s），找让最多检出音（减去各键的 `DELTA`）落在谱面音 ±0.2 个十六分内的偏移，有 2 个音就能定位。它对的是谱面的音型，不是周期性的十六分格，所以不会只因十六分格的周期错开；离起点每远一个十六分扣 0.5 个音，对上的音一样多时取离起点近的。第一轮的音通常就够定位，第一轮通常就能按谱面回放；banner 晚到 0.4 s 时，窗口里也容得下开头音型在三个十六分后的重复，第一轮可能对错，第二轮的音再把网格挪对。网格因此挪动半个十六分以上时，之前打过分的轮次在证据还在时按挪过的网格重新打分，被淘汰的假设恢复。

whoosh 被盖住时，卡片后的首场先按这首歌的 3-2-1 起步，听不出倒数才从 banner 起步。谱库记着每首歌的倒数落在哪几拍（多数歌在 whoosh 前 3、2、1 拍；两首慢歌数半拍，落在 whoosh 前 1 拍、前半拍和 whoosh 上；`count_in_beats`），卡片又给出了曲速，所以倒数音的检测阈值可以从 `COUNTDOWN_THR = 0.60` 放宽到 `COUNT_IN_THR = 0.35`：音乐盖住 whoosh 的几场实机录音里，倒数音只有 0.32–0.51。等 whoosh 的 0.6 s 过后，在第一声倒数前一拍到当前的音频里找倒数音候选。每个候选按它落在哪一拍推出一个起点，只保留落在 whoosh 窗口里（banner 推算的起点前 0.5 s 到后 0.15 s）的：banner 可能看得晚，窗口只用来选是哪一拍。与这个起点的各拍相差 30 ms 以内的候选至少要有 2 个，取对上最多的一组（一样多时取得分高的，再一样时取离 banner 推算的起点近的），起点取它们推出的平均值。倒数音比所在拍晚约 14 ms 被检出（`COUNT_IN_LAG_SEC`），推起点时先减掉。这样的起点是精确的，追踪器直接在这里放网格，不再按音符对齐。离线验证：参考录音里 40 个从第一轮开始的开头，38 个按倒数起步，误差 -9.0 到 +11.5 ms，另外 2 个听不到倒数音；13 场实机录音的开头全部按倒数起步，误差 -3.8 到 +13.5 ms；在各首歌第 2–7 轮的 LISTEN 起点上做同样的搜索，都找不出倒数，不会误起步。

whoosh 或倒数给出的起点精确到几毫秒，但 banner 看得晚时，可能把一个像 whoosh 的音或偏了一个数的倒数当成起点，整体偏半拍或一拍。卡片后的首场（从 PLAY banner 进场也算），在 whoosh 核对它之前（见上文「谱面锁定」），已知谱面开头的音会核对这个起点：在起点前后 `START_CHECK_SLOTS = 4` 个十六分内逐个整十六分平移，数谱面接下来 4 轮的音里有几个有检出音（减去各键的 `DELTA`）落在 ±0.3 个十六分内。对上最多的平移比起点本身多至少 `START_CHECK_MARGIN = 2` 个、至少有 2 个、且没有别的平移一样多时，网格挪过去。只按整十六分挪，起点的毫秒精度不变；主持人的音可能晚到，所以不按音符细调。音型以一拍为周期时，开头一两个音对两种平移一样合适，这时等更多的音。起点挪动之前已经打过分的轮次，证据还在时（最近 7 s）按挪过的网格重新打分，被这些分数淘汰的假设恢复；核对只看「从第一轮开始」的先验，不管那个假设是否已被错的网格淘汰。在 24 张谱上模拟起点偏 ±2、±4 个十六分：96 种情况里 66 种在第一轮结束前纠正，其余在第二轮结束前纠正，途中没有挪错；对的起点加一个杂音，从不挪动。

卡片可能读错。锁定谱面之前，已知谱面连续 `KNOWN_MISFIT_ROUNDS = 3` 轮对不上（没听到、多出、一个都没听到、网格定不下来，或者没有明显领先且漏了不止 1 个音）时，追踪器放弃卡片，改按全部谱面识别，日志写明曲名可能读错。之前听过的轮次只有按键证据还在的（最近 7 s）才重新打分。曲名不在谱库里、曲目识别初始化失败、缺少标题模板或识别出错时，日志写明，按全部谱面识别；读不到音效模板时只看画面读卡。

## 自由按键阶段

开唱前舞台底部显示三个按键提示条（「按W键，做向上动作」「按A键，做向左动作」「按D键，做向右动作」），玩家可以随意按 A/W/D 试动作；正式 LISTEN 开始后这排提示消失。常驻辅助每 0.1 s 截屏时在 `detect_banner` 未命中后检测它（`RhythmVision.detect_free_press`）：

- 模板与阈值：只匹配居中的 W 提示条。`free_press_w.png` 是 1280×720 参考尺度的 184×51 RGBA 图，alpha 遮罩只保留圆角提示条和文字，透明背景不参与匹配。在参考坐标 ROI（x 520–760、y 495–590）里做 masked `TM_CCOEFF_NORMED`，不低于 `FREE_PRESS_MATCH_THRESHOLD = 0.85` 算命中。实机 16:9 窗口截图命中 0.987–0.990，21:9 超宽屏 0.996；W 模板匹配 A/D 提示条最高 0.74，提示行以外最高 0.40。提示条有上下/左右浮动动画，匹配本身按平移处理，ROI 留了余量。模板目前只适配简体中文提示条，其他语言界面不识别该阶段。
- 显示比例：提示条居中，横向按 `panel_roi` 映射（21:9 压缩 0.75，模板同步按 `horizontal_scale` 缩放），纵向按底部锚定 `scale_bottom_anchored_roi` 映射（16:10 用 `vertical_scale`）。
- 状态与去抖：先看 `detect_banner_fast`，有 LISTEN/PLAY 相位时直接不命中，正式阶段让位给 banner。连续 2 次轮询命中才进入自由按键阶段；连续 `FREE_PRESS_EXIT_SEC = 1.5 s` 不命中退出；动画过渡帧不会让状态抖动。banner 命中启动会话时立即复位。
- 试按：阶段确认后先等 `0.2–0.5 s`（`FREE_PRESS_FIRST_DELAY_SEC`）按第一下，之后每次手势间隔随机 `0.6–1.4 s`（`FREE_PRESS_INTERVAL_SEC`）。每次手势是 1–3 个键的随机组合：单键、同键连按（如 A-A）或短连招（如 W-A-D），连招内相邻两键间隔 `0.10–0.18 s`（`FREE_PRESS_COMBO_GAP_SEC`）。手势首键从洗牌袋里抽，每 3 次手势内 A/W/D 各出现一次，W 不会被长期跳过；连招内后续键一半概率重复上一键，其余随机。按键用 `tap_rhythm_key` 做 22 ms 短按，只在游戏窗口处于前台时按，且显式禁用后台回退（外层检查后瞬间切窗也不会用 `click_window_key` 向后台发键）；发键前再用 `Hands` 的 `stopped_by_now` 做一次新鲜停止核验，避开常驻循环 0.2 s 的停止查询缓存。试按以后 `look` 仍返回 `Look.NOTHING`，避免 `cooldown = 2.0` 秒拖慢下一次 banner 检测和下一次试按。
- 音频与视觉模式都用这套检测：音频模式下常驻辅助在会话外仍每 0.1 s 截屏，试按的玩家键音与主持人示范音模板不匹配，不会影响随后 `begin_session` 的预卷。缺少 `free_press_w.png` 时只记录日志并跳过试按，不影响自动节奏挑战本身。

## 视觉对齐谱面

关闭音频识别、或这一场改用视觉时，`run_rhythm_session` 照旧截屏识别 banner 和主持人的动作，每个 PLAY 开始时把这一轮 LISTEN 小节解析出的动作交给谱面追踪器（`rhythm_vision._VisionChart`）。谱库、打分、出谱和锁定规则都与音频相同（见「谱面锁定」）。视觉没有 whoosh，也听不到 3-2-1，所以追踪器的输入换成屏幕上的：

- 检出与证据：解析出的动作起点减去姿态分类器的滞后（`VISION_ONSET_LAG`，按动作类型和键取值），就是这个音在 banner 网格上的时间；追踪器的 `delta` 为 0。某个时间 ±50 ms（`VISION_SCORE_TOL`，追踪器的窗口更宽时取更宽的）内有这个键的动作，这个键记 `VISION_NOTE_SCORE = 0.52`；解析过的时间段里没有，记 0；解析窗口之外（比如首轮入口晚，前半个小节没截到）记 `VISION_UNSEEN_SCORE = 0.35`，既不算听到也不算没有。0.52 达不到高置信（0.55），所以看错的一个键会被同键谱型纠正。
- whoosh：会话自己截到的 LISTEN 和 PLAY banner 的第一帧，每小节一个（`whoosh_bars=1`）。常驻辅助的入口帧不算：它每 0.1 s 轮询一次，看到 banner 会晚一些。进场后不到 `MIN_BAR_SWITCH_SEC` 加 `BANNER_TIMED_SLACK_SEC = 0.1 s` 的 LISTEN、PLAY 切换也不算：它可能是等防抖结束才放行的。
- 起点：会话自己截到的第一个 banner 是精确起点。从 LISTEN 进场时，第一轮的起点是入口帧，常常偏晚（首个 banner 本身也可能出现得晚：16 场录屏里入口帧比 banner 网格中位晚 42 ms，最多晚 0.91 s），所以起点取这一轮的 PLAY banner（都在网格 ±25 ms 内，慢歌也一样）。这时追踪器的第 0 轮就是这一轮，它的 LISTEN 小节在 PLAY banner 前一个 bar 开始（`begin(..., play=True, listened=True)`）；入口之前没截到的音没有证据，按这一轮其余的动作和同键谱型补上。从 PLAY 小节末尾进场、紧接着的 LISTEN 切换被防抖推迟时也一样，起点取这一轮的 PLAY banner。PLAY 切换不算数时，从下一个 LISTEN banner 起步。
- 曲目卡：会话开始时交给追踪器（`know()`），与音频相同；只有卡片后从 LISTEN 进场的首场偏向谱面的第一轮。
- 网格拟合：锁定后只用 banner 拟合网格（`fit_notes=False`）。动作起点的离散约是 banner 的两倍，而且一场里的动作可能连续几轮整体比表里晚 10–20 ms，混进拟合会把 bar 带斜：离线回放里，一首歌的按键从头到尾从早 4.5 ms 漂到早 11 ms，只用 banner 后误差稳定在 -6.6 到 -0.2 ms。
- 按键：谱面音在网格上的时间加一个 bar，再加 `VISION_GRID_LAG = 0.027 s` 和视觉的 `DEFAULT_REPLAY_BIAS`。原来按「动作起点 + bar + bias」按键，0.027 s 是这些音的平均滞后，按谱面时所有键都取这个值。按录屏视频的时间换算，按键在 banner 网格加 bar 之前 28 ms。实机截到的画面却比会话给它记的时间旧：截图链路有延迟，视觉每秒也只采约 26 帧。实测两首困难歌，视觉按键比同一首歌音频模式的按键晚 62–72 ms（看游戏音频里玩家按键音相对谱面网格的位置），所以实机上视觉按键再提前 `VISION_CAPTURE_LAG = 0.07 s`，按看到的动作回放的轮次也一样；离线回放用视频时间戳，不加这一项。
- 不用谱面的轮次（还没出谱、对不上、谱库外的歌、谱库读不到）按看到的动作回放，与原来的视觉识别相同。视觉看得到每一个动作，所以一轮解析出至少 `VISION_UNMATCHED_MIN = 2` 个动作、谱面的音却一个都没对上时，这一轮也不用谱面（未用谱面原因 `unmatched`）：游戏卡顿会让之后的轮次整体偏离锁定的网格，banner 也跟着偏，锁定拟合却把偏开的 banner 当离群点剔除，仍停在旧网格上。

各键的动作滞后取 16 场实机录屏（30、60、120 fps）里 831 个音相对各场 banner 网格的中位数，不同帧率之间相差不到 5 ms：

| 动作 | A | D | W |
| --- | --- | --- | --- |
| 新姿势（`POSE`） | 35 ms | 19 ms | 22 ms |
| 同键重复（`RETRIG`） | 33 ms | 26 ms | 50 ms |

日志每轮写看到的动作，以及谱面轮次、方向与谱型，或者未用谱面的原因；谱面相关的遥测字段对视觉会话同样填写（见「失败遥测」）。

离线回放：在 16 场实机录屏上，用虚拟时钟和真实的 `run_rhythm_session` 跑视觉识别（按时钟的每一刻把录屏的画面交给会话），从常驻辅助会看到第一个 LISTEN banner 的那一帧进场，每次按键与音频真值比对，±60 ms 内且方向正确才算命中。854 个音里，原来的视觉识别命中 784 个（91.8%）；对齐谱面后，不读曲目卡命中 823 个（96.4%），读到曲目卡命中 828 个（97.0%）。其中 26 个音的真值在录音里找不到主持人的音，方向是猜的：一场开头被音乐盖住的 4 个、一段录屏截断前最后一轮的 4 个，以及一场最后 5 轮的 18 个（那里整条时间线挪后了，见「限制与排障」）。除去这 26 个，读卡时其余 828 个全部命中；按键误差的 5%–95% 分位从 -41/+37 ms 缩到 -11/+8 ms，偏差超过 30 ms 的按键从 184 个降到 0 个。不读卡时，第一轮通常按看到的动作回放（还不知道曲速），一场简单曲到第 3 轮才出谱、第 8 轮才锁定，没有多漏音。

## 开关与降级

常驻辅助页的「自动节奏挑战」卡片里有「音频识别」开关：

- 默认开启。它是 `tasks/Exploration.json` 的全局选项 `AssistRhythmAudio`，与自动拾取的触发方式一样，也能在「设置 → 运行与快捷键」的「自动节奏挑战」分组里修改。
- 它不计入「至少开启一个辅助功能」的判断，只开这一项不会启动空任务。
- 关闭后不启动音频采集，节奏挑战走视觉识别，同样读曲目卡、对齐谱库（见「视觉对齐谱面」）。

任务侧由 `AssistRhythmAudio` 的 `Yes` / `No` 写入 `Obsyc_Assist_Rhythm_Audio` 的 `custom_action_param.value`。该节点在 `resource/pipeline/exploration.json` 中默认为 `true`，agent 用 `switched_on("Obsyc_Assist_Rhythm_Audio", True)` 读取。

同一张卡片里还有「自由按键阶段随机试按」开关（`AssistRhythmFreePress`，默认关闭）：

- 默认关闭，只有显式开启才创建 `RhythmFreePress` 并检测自由按键阶段；关闭时不做该阶段的模板匹配，也不试按。
- 同样属于 `tasks/Exploration.json` 的全局选项，和音频识别一起放在「设置 → 运行与快捷键 → 自动节奏挑战」分组里；不计入「至少开启一个辅助功能」的判断。
- 写入 `Obsyc_Assist_Rhythm_FreePress` 的 `custom_action_param.value`，该节点在 `resource/pipeline/exploration.json` 中默认为 `false`，agent 用 `switched_on("Obsyc_Assist_Rhythm_FreePress", False)` 读取。它只依赖自动节奏挑战本身开启，与音频/视觉识别方式无关。

降级顺序：

1. 采集初始化失败或打不开音频来源：记录日志，本次常驻辅助的节奏挑战都使用视觉识别。
2. 某一场开始时音频会话启动失败：这一场使用视觉识别，下一场再尝试音频。开局前的采集历史里至少有 `SILENT_CHECK_MIN_SEC = 2 s` 音频、峰值却都低于 `SILENT_PEAK = 1e-5` 时也算启动失败（游戏被静音：进程回环对没有声音的进程给出全零），日志写明游戏可能被静音。采集中途中断（例如设备被移除）或检测线程出错退出时，`banner_phase()` 立即不再给出相位，这一场在 4.2 s 无相位超时后结束；采集中断后的每一场都使用视觉识别，日志写明原因。
3. 某一轮对不上谱面（或谱库读不到、这首歌不在谱库里）：这一轮按检出音符回放；没有检出音符时这一轮不按，不切回视觉，PLAY 期间继续等待晚到的音符。视觉识别时同样按这一轮看到的动作回放；谱库读不到时日志写明，整场按看到的动作回放。
4. 没有可用的曲目卡（错过、读错、不在谱库或识别出错）：按全部谱面识别，见「曲目识别」。

## 失败遥测

只有出了问题的一场才上报。`run_rhythm_session` 运行时填写 `RhythmSessionReport`（`src/obsyc/agent/rhythm_report.py`），随结果返回；一场结束后，常驻辅助用 `report.event(...)` 生成匿名事件 `rhythm_session`，`failures` 为空（这一场打得顺利）时不生成。事件经 `telemetry.emit_event` 发送，与其他匿名统计一样只在正式发行构建、用户打开「匿名功能与性能统计」时发出，占用同一份每日配额；每次运行常驻辅助最多发 `EVENTS_PER_RUN = 5` 条，一首歌反复出错也不会挤占其他任务的配额。

事件只有类别、计数和时长，不含音频、截图、OCR 文本、任何一轮的按键方向，也不含玩家或账号信息。锁定的谱面按谱库编号上报（`locked_chart`，即 `charts.json` 里某首歌的某个难度；换过锁时是最后锁定的那张）：失败集中在同一个编号上时，就能找出编错的谱面；平均小节本身也大致对应是哪首歌。各项内容：

- 概况：由音频还是视觉运行（`mode`）、从 LISTEN 还是 PLAY 进场、开着音频识别却用了视觉的原因（`audio_fallback`：`silent` 游戏静音、`capture` 采集没在运行、`error` 启动出错、`unavailable`）、怎么结束（`end`：`chart_end` 锁定谱面结束、`no_phase` 无相位超时、`no_banner` 无横幅超时、`stopped`、`window_lost`），以及轮数、按键数、平均小节、时长和截屏耗时（p50、p95）。
- 曲目卡读到了什么（`chart` 曲名和难度、`song` 只有曲名、`unknown` 不在谱库、`none` 没读到、`dropped` 被放弃）。
- 谱面（有谱库时，音频和视觉都有）：最后锁定的谱库编号和这次锁定开始的轮次、换过几次锁（`relocks`）、按谱面与按检出音符回放的轮数、补按的音、各种未用谱面原因的轮数（视觉多一种 `unmatched`）、锁定后仍没有谱面的轮数、证据补全后放弃的谱面、与谱型矛盾的轮数、锁定后最大的网格校正。
- 音频模式：相位钟怎么起步（whoosh、倒数及听到几声、banner）和首个 banner 晚了多少；检测线程喂一个块的耗时（p50、p99、最大）、喂入时落后音频多久（p99、最大）、丢失的块数和采集来源。
- 按键：跳过的迟到音、没能发出的按键、按键相对计划的平均与最晚偏差、发键平均耗时；没有音可按的轮数、被替换的小节间隔。
- 视觉模式：每轮采样帧率的最低值与中位数、慢歌首轮校准是否生效（首轮按谱面时不校准）。

`failures` 里的类别：

| 类别 | 含义 |
| --- | --- |
| `stopped`、`window_lost` | 这一场被停止，或游戏窗口关闭 |
| `audio_fallback` | 开着音频识别，这一场却用了视觉 |
| `phase_error` | 音频相位钟出错 |
| `capture_lost` | 音频采集在这一场中途停止 |
| `no_rounds` | 一轮都没打 |
| `no_lock` | 有谱库，打了 `NO_LOCK_ROUNDS = 4` 轮以上仍没锁定谱面 |
| `card_dropped` | 曲目卡的谱面连续对不上，被放弃 |
| `relock` | 锁定的谱面让位后又锁定了谱面（另一张谱、同一张谱的其他轮次，或解除后再锁同一处） |
| `unplanned_after_lock` | 锁定谱面后仍有轮次没有谱面 |
| `early_end` | 锁定谱面后，这一场没打到锁定谱面的最后一轮就因无相位或无横幅结束（视觉模式每场都以无横幅结束，打到最后一轮就不算） |
| `empty_rounds` | 有一轮没有音可按 |
| `late_skips` | 有音因时间已过被跳过 |
| `tap_failed` | 有按键没能发出（例如游戏不在前台、又不能后台按键） |
| `press_lag` | 有按键比计划晚 `PRESS_LAG_MS = 25 ms` 以上 |
| `pattern_conflict` | 高置信音符与谱型矛盾 |
| `dropped_plan` | 谱面在证据补全后不再成立 |
| `bar_fix` | 小节间隔异常，被替换 |
| `low_fps` | 视觉模式每轮采样帧率的中位数低于 `LOW_FPS = 24` |

## 关键参数

| 参数 | 取值 | 位置 | 说明 |
| --- | --- | --- | --- |
| `SR` | 48000 | `rhythm_audio.py` | 检测采样率 |
| `BAND` | 300-6000 Hz | `rhythm_audio.py` | 检测带通 |
| `HOP` | 960 采样（20 ms） | `rhythm_audio.py` | 流式块长 |
| `DEFAULT_BAR` | 2.181 s | `rhythm_audio.py` | 首轮小节时长，之后按 whoosh 间隔更新 |
| `BEAT_SUBDIVISIONS` | 4 | `rhythm_audio.py` | 每拍格数；4/4 与 4/2 每小节 16 格 |
| `COUNTDOWN_MIN_GAP` / `COUNTDOWN_MAX_GAP` | 0.30 / 1.00 s | `rhythm_audio.py` | 3-2-1 beep 间隔范围，覆盖不同曲速 |
| `GRID_PHASE_SEC` | 0.0 s | `rhythm_audio.py` | 没有 3-2-1 时 bar 网格的相位校准 |
| `WHOOSH_MIN_GAP` | 3.0 s | `rhythm_audio.py` | 两个 whoosh 的最小间隔 |
| `HPSS_WIN` / `VERIFY_DELAY` | 2.0 / 0.30 s | `rhythm_audio.py` | HPSS 复核窗口长度，以及弱音之后要等多久的音频再复核 |
| `NOTE_MIN_GAP` | 0.12 s | `rhythm_audio.py` | 同一个键相隔不到这么久的检出算一个音 |
| `PREROLL_SEC` | 2.6 s | `rhythm_audio_runtime.py` | 会话开始时回放的历史长度；从 PLAY banner 进场时改为回放到 banner 前 `PLAY_WHOOSH_MAX_BAR = 4.0 s` 再加一个扫描窗，好听到它的 LISTEN 小节的 whoosh（慢歌的小节有 2.82–3.2 s） |
| `COUNTDOWN_WINDOW_SEC` | 6.0 s | `rhythm_audio_runtime.py` | 会话开始时搜索 3-2-1 的历史长度；采集默认保留 6 s 历史 |
| `PHASE_END_SILENCE_BARS` | 3.0 | `rhythm_audio_runtime.py` | 连续多少个小节没有音符才判定会话结束 |
| `WHOOSH_TEMPO_MIN_GAP` / `WHOOSH_TEMPO_MAX_GAP` | 3.0 / 6.5 s | `rhythm_audio_runtime.py` | 有效 whoosh 间隔的基本范围；漏检时按推断的 2 小节间隔数放宽上限 |
| `PHASE_ANCHOR_TOL` | 0.3 s | `rhythm_audio_runtime.py` | 有效 whoosh 重锚合成相位时允许的预测偏差 |
| `TEMPO_WEIGHT_START` / `TEMPO_WEIGHT_MIN` | 0.3 / 0.01 | `rhythm_audio_runtime.py` | 新 whoosh 观测影响拍长的起始与最小权重 |
| `TEMPO_WEIGHT_DECAY_BARS` | 34.0 | `rhythm_audio_runtime.py` | 权重从 0.3 衰减到 0.01 所跨的小节数（约 17 轮） |
| `DEFAULT_REPLAY_BIAS` | -0.055 s | `rhythm_vision.py` | 视觉链路按键提前量 |
| `VISION_CAPTURE_LAG` | 0.07 s | `rhythm_vision.py` | 实机截到的画面比会话记下的时间旧多少（截图链路加采样，实测）；实机上视觉按键在 `DEFAULT_REPLAY_BIAS` 之外再提前这么多，离线回放不加 |
| `AUDIO_REPLAY_BIAS` | -0.13 s | `rhythm_vision.py` | 音频链路按键提前量（游戏音频输出延迟加按键输入，实测） |
| `CHART_LATE_SKIP_SEC` | 0.05 s | `rhythm_vision.py` | 迟到超过这么久的谱面音和检出音跳过 |
| `CHART_GRID_LOG_SEC` | 0.03 s | `rhythm_vision.py` | 还没锁定的谱面，网格与会话给出的 LISTEN 起点相差这么多时，日志写网格校正 |
| `VISION_ONSET_LAG` | 见「视觉对齐谱面」 | `rhythm_vision.py` | 视觉：动作起点比这个音在 banner 网格上的时间晚多少，按动作类型和键取值 |
| `VISION_GRID_LAG` | 0.027 s | `rhythm_vision.py` | 视觉按谱面按键时，在网格时间加一个 bar 之外再加的量（这些音的平均滞后），之后再加 `DEFAULT_REPLAY_BIAS` |
| `VISION_NOTE_SCORE` / `VISION_UNSEEN_SCORE` / `VISION_SCORE_TOL` | 0.52 / 0.35 / 0.05 s | `rhythm_vision.py` | 视觉证据：看到的动作给它的键的得分、解析窗口之外的得分、动作算在某个时间上的容差 |
| `VISION_UNMATCHED_MIN` | 2 | `rhythm_vision.py` | 一轮解析出至少这么多动作、谱面的音却一个都没对上时，这一轮不用谱面 |
| `BANNER_TIMED_SLACK_SEC` | 0.1 s | `rhythm_vision.py` | 进场后不到 `MIN_BAR_SWITCH_SEC` 加这么久的 LISTEN、PLAY 切换可能被防抖推迟，不作视觉谱面的 banner |
| `BANNER_LAG_SEC` | -0.02 s | `rhythm_audio_runtime.py` | 音频时钟上，首个 banner 帧比所在小节起点晚多少（负值为早）；whoosh 被盖住时，相位钟从 banner 帧减去它起步；慢歌首场再减半拍（`opening_banner_beat`） |
| `BANNER_WHOOSH_EARLY` / `BANNER_WHOOSH_LATE` | 0.5 / 0.15 s | `rhythm_audio_runtime.py` | 落在 banner 推算的小节起点前后这个范围内的 whoosh 启动相位钟；倒数推出的起点也要落在这个范围内 |
| `BANNER_START_WAIT_SEC` | 0.6 s | `rhythm_audio_runtime.py` | 等这个 whoosh 的时间，过后从 3-2-1 或 banner 起步 |
| `COUNT_IN_THR` | 0.35 | `rhythm_audio_runtime.py` | 读到曲目卡的首场，按这首歌的倒数拍位找 3-2-1 时的检测阈值 |
| `COUNT_IN_MIN_BEEPS` / `COUNT_IN_TOL` | 2 / 0.03 s | `rhythm_audio_runtime.py` | 按倒数起步至少要对上的拍数，以及每声与所在拍的容差 |
| `COUNT_IN_LAG_SEC` | 0.014 s | `rhythm_audio_runtime.py` | 倒数音比所在拍晚多少被检出 |
| `START_SILENCE_GRACE_SEC` | 20 s | `rhythm_audio_runtime.py` | 锁定谱面之前，开局这段时间内音符静音不结束会话 |
| `SONG_END_GRACE_SEC` | 0.1 s | `rhythm_audio_runtime.py` | 锁定谱面的最后一个 PLAY 小节结束后多久收尾 |
| `LOCKED_UNHEARD_ROUNDS` | 2 | `rhythm_audio_runtime.py` | 锁定谱面连续多少轮一个音都没听到时结束会话 |
| `SILENT_CHECK_MIN_SEC` / `SILENT_PEAK` | 2.0 s / 1e-5 | `rhythm_audio_runtime.py` | 开局前至少有这么长的采集历史、峰值都低于这个值时，判定游戏被静音，这一场改用视觉 |
| `DECIDE_LEAD` / `LOCK_LEAD` | 2 / 6 | `rhythm_chart_tracker.py` | 按谱面出谱、锁定谱面所需的领先分数 |
| `LIBRARY_TEMPO_TOL` | 2.5% | `rhythm_chart_tracker.py` | whoosh 间隔估计吸附到谱库曲速的范围 |
| `PHASE_FIT_MIN_NOTES` / `PHASE_FIT_MIN_R` | 6 / 0.75 | `rhythm_chart_tracker.py` | 从 banner 起步时，对齐一个曲速的网格所需的检出音符数与相位一致性 |
| `START_EARLY_SEC` / `START_LATE_SEC` | 0.5 / 0.15 s | `rhythm_chart_tracker.py` | 从 banner 起步时，小节最早在起点之前、最晚在起点之后多久开始：whoosh 定时与已知谱面网格的搜索范围（精确起点两边都放宽到两者之和） |
| `WHOOSH_TIMING_MIN` / `CHART_SHIFT_MIN_NOTES` | 2 / 2 | `rhythm_chart_tracker.py` | 定下起点所需的、对上同一偏差的 whoosh 数；定位已知谱面网格所需的音数 |
| `START_CHECK_SLOTS` / `START_CHECK_TOL_SLOTS` / `START_CHECK_MARGIN` | 4 个十六分 / 0.3 个十六分 / 2 | `rhythm_chart_tracker.py` | 卡片后的首场核对精确起点：整十六分平移的范围、检出音与谱面音的容差、挪动起点至少要多对上的音数 |
| `KNOWN_MISFIT_ROUNDS` | 3 | `rhythm_chart_tracker.py` | 已知谱面连续对不上多少轮后改按全部谱面识别 |
| `ChartTracker(delta, whoosh_bars, fit_notes)` | 音频 `DELTA` / 2 / 是；视觉 0 / 1 / 否 | `rhythm_chart_tracker.py` | 检出减去多少才是网格时间、whoosh 隔几个小节一个、锁定拟合是否用匹配上的检出 |
| `HEADER_THRESHOLD` | 0.75 | `rhythm_song_card.py` | 曲目卡标题的模板匹配阈值 |
| `CUE_THRESHOLD` | 0.7 | `rhythm_song_card.py` | 曲目卡音效的相关阈值 |
| `CUE_WINDOW_SEC` | 3.0 s | `rhythm_song_card.py` | 听到卡片音效后，这段时间内不看模板分数也读卡 |
| `SONG_START_SEC` | 75 s | `rhythm_song_card.py` | 卡片后这段时间内开始的首场会话（从 LISTEN 或 PLAY 进场），从谱面第一轮开始 |

## 调试 UI

`tests/rhythm_audio_debug/` 用一段录屏核对预编码谱库：把 `charts.json` 里的谱面对齐到录屏，逐轮显示每个音选了哪个键、检测器听到了什么，并可以直接在时间轴上修改谱面。每张谱固定节奏和每轮的同键关系（`pattern` 里同一字母的音按同一个键），按键每轮随机，所以每轮只需要判断 X/Y/Z 各是 A/W/D 中的哪个。

在仓库根目录执行；不带参数也能启动，视频区就是「点击选择录屏」按钮：

```bash
uv run python -m tests.rhythm_audio_debug --video "path/to/recording.mp4" --charts "path/to/charts.json"
```

本机没有 ffmpeg 时，用 `uv run --with imageio-ffmpeg` 临时带上 `imageio-ffmpeg`。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--video` | 无 | 启动即加载该录屏；录屏没有音轨时自动用同目录同名的 `.m4a` 等音频 |
| `--audio` | 自动 | 指定音频：WAV 直接用，其它格式经 ffmpeg 转换 |
| `--charts` | 自动查找 | 谱库；依次找 `resource/audio/rhythm/charts.json`，以及仓库和上三级目录里的 `.build/rhythm-charts/charts.json` |
| `--ffmpeg` | 自动查找 | 显式指定 ffmpeg，查找顺序为 PATH、`imageio-ffmpeg`、`3rd/` 便携版 |
| `--bar` | 自动 | 强制检测器的小节时长 |
| `--start` | 第一轮前 0.5 s | 加载后跳到的秒数 |
| `--check` | 关闭 | 只打印谱面识别、逐轮选键和待核对清单，不开窗口，必须配合 `--video` |
| `--snapshot` | 无 | 加载后把窗口截成 PNG 并退出，游戏画面模糊处理 |

首次加载会在视频同目录生成 `<视频名>_rhythm_debug/`，包含 48 kHz 单声道 WAV 和 960 宽 @30 fps 的预览代理。

![调试 UI 截图](../../images/rhythm-audio/debug-ui.png)

*一段实机录屏里「星空漫游指北·困难」的 R08（同键 XYZZ），选中第 6 位的音；游戏画面已模糊。*

识别与选键分四步：

1. 检测器对整段音频算出 A/W/D 的模板匹配曲线（`key_curves`）和 whoosh 曲线，再挑出音符，与运行时是同一套模板和参数。
2. 每张谱的音符、LISTEN 窗口和回合起点在 5 ms 网格上与检出做互相关，取得分最高、互不重叠的谱面；命中至少 max(6, 期望音数的一半) 且 F1 ≥ 0.5 才接受。谱面选择框也可以手动指定一张谱。
3. 用命中的音符和 whoosh 峰做最小二乘，拟合起点和小节长度，残差超过 25 ms 的点不参与。
4. 每个音在格点附近 ±0.35 个十六分内取各键曲线的最大值，枚举 X/Y/Z 到 A/W/D 的所有一一对应，取总分最高者；「余量」是最佳与次佳分配的分差。

时间轴有三行：

- 谱面：颜色是本轮选中的键（红 A、绿 W、蓝 D）。实心表示检出且同键，黄角表示检测器听到的是别的键，浅色表示没检出但该键得分不低于 0.40，空心表示没有证据；橙色虚框加「?」、「½」、「•」分别表示待核对、半格和未保存的修改；PLAY 段的虚线框是玩家要按的位置。
- 检出：检测器挑出的音符，底部带黄脚的不在谱上。
- 证据：A/W/D 三条匹配曲线和灰色的 whoosh 曲线。

右侧「待核对清单」按时间列出需要人工确认的位置，N/P 逐项跳转：

| 类型 | 含义 |
| --- | --- |
| 待核对 | 谱上标记了 `unsure` 的音 |
| 半拍 | 落在半格（三十二分）上的音 |
| 听不到 | 没有检出，三个键的得分都低于 0.30 |
| 方向 | 检测器听到的键和按同键关系选出的键不同 |
| 多出 | LISTEN 窗口里有得分不低于 0.50 的检出不在谱上 |
| 分配 | 本轮余量低于 0.15 |

播放跟随声卡的播放位置，可以在 0.5× 到 2× 之间变速（音调跟着升降）、循环当前回合，也可以在谱面音符和玩家应按的位置叠加 A/W/D 三种音高的提示音。打开「编辑谱面」（E）后可以加音、改组、标记待核对和删除，改动立即重算本轮选键；Ctrl+S 保存时，第一次把原文件留作 `charts.json.bak`，之后整文件原子替换。谱库格式、完整的界面说明和快捷键见 `tests/rhythm_audio_debug/README.md`。

## 测试与验证

```bash
uv run --frozen pytest tests/test_rhythm_dsp.py tests/test_rhythm_audio.py tests/test_rhythm_charts.py tests/test_rhythm_chart_tracker.py tests/test_rhythm_audio_runtime.py tests/test_rhythm_vision.py tests/test_rhythm_song_card.py tests/test_rhythm_report.py
```

- `test_rhythm_dsp.py`：`rhythm_dsp.py` 与 scipy 参考数据逐项比对，包括流式与整段一致、HPSS 中值网络与 `np.median` 一致、各种 WAV 格式。
- `test_rhythm_audio.py`：模板、HPSS、NCC、整段匹配曲线（`key_curves`）的峰位与复用、流式检测的确定性与重置、gap 内被压下的 whoosh 离开扫描窗后不被它的尾巴顶替（whoosh 按自己的峰值时刻记录）、回合字符串、曲目切分、3-2-1 拍子时钟与动态格数、被音乐压低的倒数音候选、被音乐压低的弱音经 HPSS 复核找回、HPSS 复核与 `key_curves` 一样处理窗口（原始音频分离后只带通一次）、由调用方在锁外复核、关闭 HPSS 时不排队、同一个声音的同键检出合成一个音。
- `test_rhythm_charts.py`：谱库的曲目与难度、格位与谱型格式、读取时拒绝不合模型的谱库（没有谱面或回合、bar 不是正数、没有音、格位越界或不在半格上、谱型对不上格位或超过三个键）、运行时与调试 UI 共用同一模型、同键谱型下的方向分配、每首歌的倒数拍位、首个 banner 落在最后一声倒数之后一个数、调试 UI 保存谱库失败时不丢弃未保存的修改，以及调试 UI 的音频缓存只在来源不变时复用。
- `test_rhythm_chart_tracker.py`：在模拟的 LISTEN 小节上验证从开头锁定每张谱、中途进场不出错位谱面、听不到的音照样回放、同曲速的歌分得开、晚到的主持人轮次不挪网格、高置信音推翻谱型、谱库外的歌不出谱、临时谱面、倒数与轮次定下曲速、倒数间隔对应每小节 4 声还是 8 声、会话相位漂移不挪格子、拒绝原因、从 banner 或 PLAY 进场时按音符对齐网格、whoosh 定准看得晚的 banner 起点（单个像 whoosh 的音不算）、whoosh 把偏了一个数的精确起点挪对（对上起点的 whoosh 一样多时不动）、whoosh 把锁定曲速定在别处时解除锁定、从 PLAY banner 起步时第一轮的偏向顺延一轮、晚定下的曲速跳过证据已丢失的轮次、锁定谱面后连续没听到音的轮数、剪枝只在打过分的曲速里、倒数曲速的谱全被淘汰后不再给出曲速，以及读到曲目卡时：从第一轮跟上已知谱面、只收同一曲速的谱、从 banner 起步时按主持人的音定位网格（banner 晚 0.27 s 也一样，晚 0.4 s 时从第二轮起）、开头的音把偏了一个数的精确起点挪对（对的起点不动，中途进场不核对）、网格挪动前出谱的轮次不进锁定拟合、挪动前打过分的轮次重新打分、读错的卡片让位给全部谱面（音符否决的轮次不锁定它，同一轮重复询问只算一次不合）；视觉的用法：看到 LISTEN 小节后从 PLAY banner 起步时第 0 轮就是这一轮、每小节一个的 banner 单独拟合锁定网格（音符整体偏晚也不带偏）、碰巧对上错误曲速的 whoosh 不让已全部淘汰的曲速恢复、whoosh 只能隔一或两个小节。
- `test_rhythm_audio_runtime.py`：在假采集上验证读游标的预卷与跟读（从 PLAY banner 进场时回放到它的 LISTEN 小节的 whoosh 之前）、结束会话与采集中断时检测线程退出、丢失音频补静音、HPSS 复核在锁外且每个检测块单独持锁、3-2-1 时间轴、谱面窗口与最近 whoosh 锚点、谱面窗口吸附到 LISTEN 起点、拍子重锚与 0.3 s 容差、whoosh 加权拍长、无截屏的相位时钟（从 banner 所在小节的 whoosh 或 banner 起步；从 PLAY banner 进场时找它的 LISTEN 小节的 whoosh，曲速已知时只在早一个 bar 的同一个窗口里找）、从倒数推起点（对上的拍数、容差、whoosh 窗口、banner 看得晚时仍取全部三声、一样多时取离 banner 近的、慢歌的半拍）、谱库曲速吸附、半拍倒数时 `bar_period` 仍是整小节、追踪器网格驱动相位与收尾、开局静音宽限、开局前录不到声音时改用视觉、采集中断或检测线程退出后不再给相位、没检出过音符时从相位起点计静音、锁定谱面连续两轮没听到音时结束、会话读取检测器的音符与 whoosh 时持锁、从 LISTEN 进场的会话在第一个 LISTEN 起点之前不报 PLAY，以及曲目卡点名会话的谱面、只有卡片后的首场算第一轮（从 PLAY 进场时不按倒数起步）、没有卡片时不限定谱面、会话之间听曲目卡音效，以及 whoosh 被盖住时卡片后的首场按倒数起步、whoosh 仍然优先、慢歌首场的 banner 晚半拍；失败报告用的诊断数字：会话没启动的原因、喂块耗时与落后时长（只算会话的块，不算预卷）、丢失块数、新会话重新计数。
- `test_rhythm_vision.py`：视觉解析与调度、音频谱面与晚到音符补入、音频独占模式、异常小节替换（参照只取实测间隔、攒够 3 个才核对，半拍倒数按整小节核对）、相位时钟中断或出错后退出、标准 bar 按键排程、banner 延迟与每轮日志、还没锁定时的网格校正、从 banner 或倒数起步的日志、谱面回放与临时谱面复核、逐键定向（取 `chart_keys` 给出的计划）、迟到的谱面音与检出音跳过、PLAY 开始后才检出的音沿用本轮的 LISTEN 起点与 bar 修正、收尾与开局等待、虚拟时钟在小节尾不空转、音频模式的 LISTEN 轮询在真实时钟上休眠而不空转、音频不可用时整场改用视觉、会话抛出异常（游戏窗口关闭、停止）时仍结束音频会话，以及曲目卡交给音频源、只读到曲名时按这首歌的谱面对齐、用不上的卡片与被放弃的卡片各写一次日志；视觉对齐谱面：证据的三种得分、在 banner 网格上按谱型的键按下（看错一个键、漏看一个音也一样）、首轮入口晚时从它的 PLAY banner 放网格、没有会话自己截到的 banner 时不出谱、谱面的音一个都没对上看到的动作时这一轮不用谱面、首轮按谱面时不做慢歌首轮校准，以及整场视觉会话读到曲目卡时从第一轮按谱面、被防抖推迟的 PLAY 或 LISTEN 切换不放网格、锁定谱面打完整首时不报失败；会话填写失败报告（不写日志时也一样）：谱面与检出音符的轮数、锁定轮次、未用谱面的原因、放弃的谱面、没有音可按的轮次、迟到跳过与没能发出的按键、相位钟的起步、曲目卡状态、音频没运行的原因、视觉采样帧率。
- `test_rhythm_report.py`：失败报告：顺利的一场不生成事件、每种失败类别单独触发、打到锁定谱面最后一轮的场次不算提前结束（最后一轮按动作回放也一样）而没打到的算、锁定让位后再锁记为 `relock`（事件里是最后的锁定）、音频与视觉事件的内容、事件里只有 ASCII 代码和数字，以及最大的事件原样通过遥测清洗且远小于大小上限。
- `test_assist_stories.py`：常驻辅助在一首歌前后做的事：从第一小节的那张画面开始打、交出曲目卡、没有声音、谱面或曲目卡时用手上有的打、只发出错的一场、每次运行最多 `EVENTS_PER_RUN` 条、没发出去的不计数，以及停止音频出错时仍松开按键。
- `test_rhythm_song_card.py`：曲名与难度的匹配（OCR 错字与标点、读不出难度、读不出曲名）、标题模板分数、每张卡只读一次并保留到这首歌结束、难度晚于曲名出现时补读难度、只有第一场会话拿到开场卡、占位文字重读、看不到卡片时不跑 OCR、听到音效后不看标题也读卡、16:10 画面；`SongCardCue` 在合成音效上：混在音乐里也能听到（误差 ±0.04 s 内）、只有音乐或静音不触发、丢失音频后重新累积、每张卡只触发一次、内置模板可读且坏模板报错。

离线验证使用一局困难曲的实机录屏（13 个回合）：谱面 13/13 回合、47 个音符与手工核对表逐格一致。

预编码谱面取自 8 首曲子各 3 个难度的参考录屏。在这 24 段录屏上，调试 UI 不看文件名也能 24/24 认出谱面，逐轮选出的按键与提取谱面时记录的一致（1153 个音）。另一段包含简单、困难两局的实机录屏，26 轮选键与手工核对表全部一致。

端到端回放：在虚拟时钟上用真实的 `run_rhythm_session` 和音频运行时重放 40 局（16 局实机录屏、24 段参考录屏），每次按键与谱面真值比对，±60 ms 内且方向正确才算命中；两首慢歌第一场的首个 banner 按实测晚半拍出现。按读对的曲目卡重放时，2011 个音命中 1994 个（99.2%），首个 banner 帧相对小节起点取 -0.06、-0.02、+0.03 s 时都一样，晚 0.25 s 时也一样。其中 14 局开局的 whoosh 被盖住：13 局按 3-2-1 倒数起步，听不到倒数的 1 局从 banner 起步；未命中的只剩这一局第一轮的 4 个音（被音乐盖住），以及不读卡时同样未命中的一局末尾几轮。banner 晚 0.25 s 时，3 局慢歌的窗口里只剩半拍后像提示音的声音，起步晚两个十六分，开头的音把起点挪回；从 banner 起步的那一局晚 0.27 s，谱面的音在起点窗口里给它定位；都没有多漏音。慢歌的首个 banner 若其实不晚，倒数读早一个数，同样被挪回，命中 1973 个：从 banner 起步的那一局这时早了半拍，超出起点窗口，64 个音漏了 25 个。不读曲目卡时命中 1893–1901 个（约 94%）：慢歌第一场从晚半拍的 banner 或半拍后的声音起步，等两次 whoosh 对上同一个偏差才定准网格（其间在错开的网格上锁定的谱面被解除），327 个音命中 274–275 个（见限制）；其余歌未命中的音大多在开头几轮，那时谱面还没领先到能出谱。另用 13 场实机录音和日志里真实的 banner 时间重放：706 个音不读卡命中 668 个，读到曲目卡时（只读到曲名也一样）全部命中；其中 7 场开局 whoosh 被盖住，读卡时都按倒数起步。40 局都从第一个 PLAY banner 进场（模拟漏看 LISTEN banner）重放时，读到曲目卡命中 1885 个：第一轮的音进场时已经错过（少命中 108 个），另有一局第二轮漏 1 个，其余与从 LISTEN 进场相同；banner 晚 0.25 s 时命中 1884 个；不读卡时命中 1848 和 1721 个。视觉识别在 16 场实机录屏上的回放见「视觉对齐谱面」。

## 限制与排障

- 优先只录游戏进程的声音。系统不支持进程回环（早于 build 19041）或拿不到游戏进程时，改录默认播放设备的全部声音：这时游戏要从默认播放设备输出，其他程序的声音也会录进来。游戏被静音时录不到声音，这一场改用视觉识别。
- `AUDIO_REPLAY_BIAS` 是在一台机器上、一局简单歌里实测的。进程回环的时间戳比整机回环晚 9–19 ms，每条流不同，按键输入延迟也随帧率变化，换一台机器可能偏约 ±10 ms。每局用「按键到玩家 PERFECT 音」的往返时间自校准可以消除这部分，目前还没做。
- `VISION_CAPTURE_LAG` 是在一台机器上、两首困难歌里实测的（视觉每秒约 26 帧）。截图链路的延迟和采样帧率随机器而变，换一台机器可能不同。每局用「按键到屏幕下方按键图标亮起」的往返时间自校准可以消除这部分，目前还没做。
- A 的 -136.3 ms 是在当前音效和一首困难曲上校准的；游戏更换音效后需要重新生成模板并复核该偏移。
- 模板来自当前游戏版本。版本更新更换音效后，按 `resource/audio/rhythm/README.md` 的说明重建；曲目卡的音效模板 `song_card.npy` 和标题模板 `song_card_header.png` 也一样，音效模板失效时仍能按标题读卡。
- 3-2-1 必须落在采集历史（6 s）内；中途进场没有倒数时，谱库里的歌照样按轮次对齐，谱库外的歌退回 `bar / 4` 网格，精度会下降。
- 谱库只收录现有 8 首歌各 3 个难度。新歌或改谱后要用调试 UI 重新编码 `charts.json`，在那之前这首歌按检出音符回放。
- 没读到曲目卡时，第一轮通常按检出音符回放：谱面要在几轮里领先才出谱，从 banner 起步时还要等网格对齐。读到曲目卡时第一轮通常就按谱面回放，开头几轮的音全被音乐盖住时仍要等。
- 没读到曲目卡时，两首慢歌的第一场会晚半拍起步：首个 banner 晚半拍出现，whoosh 被最后一声倒数盖住，起步只能取 banner 或半拍后像提示音的声音。没有卡片就不知道是哪首歌、是不是第一场，开头的音也只对齐网格的十六分相位，看不出整十六分的偏差；要等两次 whoosh 对上同一个偏差才能定准网格，之前几轮可能对到错的轮次或错的难度（回放里这 7 局约 16% 的音未命中，多在开头几轮）。读到曲目卡或只读到曲名时没有这个问题。
- 曲目卡出现时，常驻辅助要在运行、游戏画面要能截取，才读得到；中途开启常驻辅助或错过卡片时，这首歌按全部谱面识别。
- 视觉对齐谱面时，没读到曲目卡的第一轮通常按看到的动作回放：还不知道曲速，第一轮的入口又常常偏晚，起点要等这一轮的 PLAY banner。读到曲目卡时第一轮通常就按谱面回放。
- 视觉的网格只由会话截到的 banner 拟合，锁定后不跟着整条时间线平移。一段实机录屏从倒数第 5 轮起，banner、主持人的动作和录音里主持人的音都比前面各轮拟合出的网格晚约 0.1 s（0.08–0.16 s）：整条时间线挪后了，像是游戏卡了一下。锁定网格停在原处，这几轮因为多出的音、或谱面的音一个都没对上看到的动作而不用谱面，按看到的动作回放，看到的方向与录音里的音一致；离线回放的真值按前面各轮的网格外推，这几轮无从核对。之后的轮次不会重新锁定到挪过的网格上。
- 4/2 那首只是小节更短，`beats = round(bar / beat_period)` 会自然得到更少的拍，不需要单独的拍号表。
- 暂不支持 6/8：它的拍是附点四分，每拍 3 格，需要 `BEAT_SUBDIVISIONS = 3` 和不同的拍相位。
- 进入挑战仍需要一次视觉 banner（曲目卡也在进入前由截屏循环读取）；进入后不截屏，LISTEN/PLAY 和结束都由 whoosh、拍子时钟与锁定谱面驱动，结束后主循环继续其他辅助。
- 日志出现「音频采集不可用」或「使用视觉识别」时，先看日志里的原因，再检查游戏是否静音、「音频识别」开关是否开启；录的是默认播放设备时，还要检查游戏是否从默认播放设备输出。

## 源码索引

- `src/obsyc/agent/rhythm_dsp.py`：`BlockCorrelator`、`FirStream`、`Resampler`、`hpss_percussive_range`。
- `src/obsyc/agent/rhythm_audio.py`：`RhythmAudioDetector`、`analyze`、`key_curves`、`notes_from_curves`、`build_rounds`。
- `src/obsyc/agent/rhythm_audio_runtime.py`：`RhythmAudioRuntime`（`banner_phase`、`chart_round`、`chart_keys`、`song_card_cue`、`diagnostics`）。
- `src/obsyc/agent/rhythm_charts.py`：`load_library`、`ChartLibrary`、`Chart`、`assign`、`DELTA`。
- `src/obsyc/agent/rhythm_chart_tracker.py`：`ChartTracker`（`know`、`begin`）、`RoundPlan`、`Rejection`。
- `src/obsyc/agent/rhythm_song_card.py`：`SongCardReader`、`SongCardCue`、`SongCard`、`match_card`。
- `src/obsyc/agent/rhythm_vision.py`：`run_rhythm_session`、`RhythmAudioSource`、`sanitize_bar_duration`、`parse_listen_notes`、`listen_parse_window`、`_VisionChart`、`VisionEvidence`。
- `src/obsyc/agent/rhythm_report.py`：`RhythmSessionReport`（`failures`、`event`）、`EVENTS_PER_RUN`。
- `src/obsyc/agent/action/assist/kinds/rhythm.py`：`begin` 和 `_open_audio`、`_load_charts`、`_open_card_reader`、`_open_free_press`、`_read_the_card`、`_try_a_key`、`by_ear`。
- `tasks/Exploration.json`：`AssistRhythmAudio`、`AssistRhythmFreePress` 选项与 `rhythm_assist` 设置分组。
- `tests/rhythm_audio_debug/charts.py`：谱库保存、整段录屏上的谱面识别与对齐、逐轮选键、待核对规则。
- `tests/rhythm_audio_debug/README.md`：调试 UI 的详细说明。

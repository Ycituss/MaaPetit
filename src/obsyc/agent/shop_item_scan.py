"""按键流水线：按步骤顺序执行按键，并在指定区间内按固定间隔识别、保存结果。

设计要点：
- 识别默认只做「记录」，**不影响**流水线控制流；步骤按顺序照常执行到底。
- 识别区间用 step 列表中的 ``recognize`` 步骤表示：进入该区间后按
  ``interval_s`` 周期调用 OCR，直到区间预算 ``duration_s`` 用尽（或任务停止）。
- 识别结果累积写入 ``config/shop_item_scan/<name>.json``，供其它功能读取。
- 全部等待走 ``task_time`` 可中断睡眠，禁止长阻塞。
- 额外支持 ``gate``（入口判断，失败即终止）、``wait``（停顿）、``keys``（多键同时按住）
  以及「按住 keys 的同时并行识别」。
- 自动商品识别复用手动同源的 shop_ocr 规则；为避免影响手动识别，暂不修改手动侧
  共享源码，公共物品/短名称与自动/手动统一规则建议与「我的发布」互通一起处理。
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from queue import Empty, SimpleQueue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from obsyc.agent.file_io import read_json, write_json
from obsyc.agent.runtime_paths import data_directory
from obsyc.paths import app_root
from obsyc.agent.scheduling import PeriodicSchedule
from obsyc.agent.shop_item_vision import (
    ShopItemRecognition,
    is_noise_text,
    recognize_shop_item,
)
from obsyc.agent.shop_layout_vision import (
    SHOP_TAB_TITLES,
    detect_coin_centers,
    group_coin_cards,
)
from obsyc.agent.shop_title_vision import recognize_shop_title
from obsyc.agent.aggregator_publish import (
    AggregatorConnectionError,
    AggregatorPublishError,
    check_shop_item_catalog_item,
    publish_shop_items,
)
from obsyc.agent.task_control import TaskStopped

ROOT = app_root()
DEFAULT_HISTORY_DIR = "config/shop_item_scan"

# 读取缓存只保留较短一段，避免单条历史/内存过大；商品名另行独立收集。
MAX_SAMPLES_PER_SECTION = 100
# 任务历史文件只保留最近若干条，避免长期运行无限增长。
MAX_HISTORY_ENTRIES = 50
# 单次识别的 ROI 默认值（1280x720 参考坐标系）。
FULL_ROI = (0, 0, 1280, 720)
# 与 ForegroundInput.wait() 的单次等待上限保持一致；长按等待需分片。
MAX_FOREGROUND_WAIT_SECONDS = 8

# 目录校验状态码。
CATALOG_STATUS_DISABLED = "disabled"
CATALOG_STATUS_OK = "ok"
CATALOG_STATUS_ERROR = "error"
CATALOG_STATUS_NETWORK_ERROR = "network_error"

# 识别后兜底清洗：丢弃过短/过长文本与导航/交互提示文字。
MIN_RECOGNIZED_TEXT_LEN = 4
MAX_RECOGNIZED_TEXT_LEN = 15
IGNORED_RECOGNITION_TEXTS = frozenset(
    {"格连", "打开货柜", "进入格连商店", "回收服饰", "查看展牌"}
)


def is_valid_recognition_text(text: Any) -> bool:
    """兜底过滤：丢弃空文本、过短/过长文本以及已知导航/交互提示词。"""
    value = str(text).strip()
    return (
        len(value) >= MIN_RECOGNIZED_TEXT_LEN
        and len(value) <= MAX_RECOGNIZED_TEXT_LEN
        and value not in IGNORED_RECOGNITION_TEXTS
    )


def is_catalog_candidate_text(text: Any) -> bool:
    """判断文本是否作为商品候选进入目录校验，过滤界面词和明显噪声。"""
    value = str(text).strip()
    return (
        bool(value)
        and value not in IGNORED_RECOGNITION_TEXTS
        and not is_noise_text(value)
    )


def _now_iso() -> str:
    """返回带本地时区的秒级 ISO 时间戳，写入历史记录用。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def prune_prefix_texts(texts: Sequence[str]) -> list[str]:
    """去除是另一结果前缀的较短结果（如 殿黄恐龙 / 殿黄恐龙睡衣）。

    「殿黄恐龙鞋」与「殿黄恐龙睡衣」互不为前缀，均保留。
    """
    items: list[str] = []
    for raw in texts:
        value = str(raw).strip()
        if value and value not in items:
            items.append(value)
    return [
        item
        for item in items
        if not any(other != item and other.startswith(item) for other in items)
    ]


@dataclass
class KeyStep:
    """``steps`` 中的一项：按键、入口判断、等待、多键按住或持续识别设置。"""

    key: str | None = None
    keys: tuple[str, ...] | None = None
    seconds: float | None = None
    post_delay: float = 0.0
    # gate 识别预算与 start_recognize 的采样间隔。
    interval_s: float = 1.0
    duration_s: float = 0.0
    # 入口判断：未识别到文本则流水线失败终止。
    gate: dict[str, Any] | None = None
    # 纯等待（秒）。
    wait: float = 0.0
    # 从该步骤起开启持续识别：后续按住步骤期间按 interval_s 周期识别。
    start_recognize: dict[str, Any] | None = None
    # 按住 keys 直到识别到指定文字：命中后松开按键、停止识别并可触发 on_match。
    hold_until: dict[str, Any] | None = None
    # 商店标题点击 + 卡片悬停识别的测试步骤。
    shop_probe: dict[str, Any] | None = None
    # 将已识别到的商品自动发布到聚合站。
    publish_shop_items: dict[str, Any] | None = None


@dataclass
class PipelineResult:
    """流水线执行结果（可选返回给调用方）。"""

    steps_run: int = 0
    samples: list[dict[str, Any]] = field(default_factory=list)
    # shop_probe 阶段识别到的商品名（已去重，保持出现顺序）。
    shop_items: list[str] = field(default_factory=list)
    history_path: str = ""
    # 本次运行是否至少成功上传了一个商品到聚合站。
    publish_uploaded: bool = False
    # 上传前是否已经输出过最终识别结果，避免动作结束时重复输出。
    summary_logged: bool = False
    # 上传是否因网络连接失败（超时/SSL/连接中断）而失败。
    publish_connection_failed: bool = False
    # 本次是否尝试上传但发布失败。
    publish_failed: bool = False
    # 本次目录校验状态：disabled / ok / error / network_error。
    catalog_status: str = ""
    stopped: bool = False
    failed: bool = False
    failure_reason: str = ""


class ShopItemScanRunner:
    """按步骤顺序执行按键，并在识别区间内按间隔采样记录。"""

    def __init__(
        self,
        runtime,
        *,
        name: str = "default",
        history_dir: str | Path | None = None,
        publish_identity: dict[str, str] | None = None,
    ) -> None:
        self.runtime = runtime
        self.name = (name or "default").strip() or "default"
        self.history_dir = (
            Path(history_dir)
            if history_dir
            else data_directory(ROOT) / DEFAULT_HISTORY_DIR
        )
        self.publish_identity = publish_identity or {}
        self.samples: list[dict[str, Any]] = []
        # 读取缓存只保留短历史；候选商品名独立按出现顺序收集并在目录校验前去重。
        self._pending_names: list[str] = []
        self._pending_seen: set[str] = set()
        self._items_resolved = False
        self.pending_move_positions: list[tuple[int, int]] = []
        self.shop_items: list[str] = []
        self.publish_uploaded = False
        self.summary_logged = False
        self.publish_connection_failed = False
        self.publish_failed = False
        self._active_recognition: dict[str, Any] | None = None
        self._catalog_checks_enabled = False
        self.catalog_status = CATALOG_STATUS_DISABLED
        # 每个候选名只保留一个后台目录查询 future；缓存列表继续用于去重。
        self._catalog_futures: dict[str, Future[bool]] = {}
        self._catalog_executor: ThreadPoolExecutor | None = None
        self._catalog_confirmed: SimpleQueue[str] = SimpleQueue()
        self._confirmed_logged: set[str] = set()
        self._catalog_stop = threading.Event()
        self._catalog_query_failed = threading.Event()
        self._catalog_network_failed = threading.Event()

    # ── 历史文件 ────────────────────────────────────────────────────────
    @property
    def history_path(self) -> Path:
        return self.history_dir / f"{self.name}.json"

    def _append_history(self, entry: dict[str, Any]) -> None:
        """向历史 JSON 数组追加最近记录；只保存当前流程需要的阶段结果。"""
        path = self.history_path
        try:
            existing = read_json(path, default=[])
            if not isinstance(existing, list):
                existing = []
            existing.append(entry)
            if len(existing) > MAX_HISTORY_ENTRIES:
                existing = existing[-MAX_HISTORY_ENTRIES:]
            write_json(path, existing)
        except (OSError, TypeError, ValueError):
            # 历史写入失败不应阻断流水线。
            pass

    # ── 商品名收集与目录校验 ─────────────────────────────────────────────
    def _run_catalog_check(
        self,
        name: str,
        stop_event: threading.Event,
        query_failed: threading.Event,
        network_failed: threading.Event,
    ) -> bool:
        """后台查询单个名称；失败熔断后新任务不再发请求。"""
        if stop_event.is_set():
            raise TaskStopped("任务已停止")
        if query_failed.is_set():
            if network_failed.is_set():
                raise AggregatorConnectionError("聚合站目录查询失败：并发查询已熔断")
            raise AggregatorPublishError("聚合站目录查询失败：并发查询已熔断")
        try:
            matched = check_shop_item_catalog_item(
                name,
                stop_check=stop_event.is_set,
            )
        except AggregatorConnectionError:
            network_failed.set()
            query_failed.set()
            raise
        except AggregatorPublishError:
            query_failed.set()
            raise
        if matched:
            self._catalog_confirmed.put(name)
        return matched

    def _start_catalog_check(self, name: str) -> None:
        """候选进入缓存后立即在后台提交目录查询，后续统一收集结果。"""
        if self._catalog_executor is None:
            self._catalog_executor = ThreadPoolExecutor(
                max_workers=3, thread_name_prefix="shop-catalog"
            )
        stop_event = self._catalog_stop
        query_failed = self._catalog_query_failed
        network_failed = self._catalog_network_failed
        self._catalog_futures[name] = self._catalog_executor.submit(
            self._run_catalog_check,
            name,
            stop_event,
            query_failed,
            network_failed,
        )

    def _sync_catalog_stop(self) -> None:
        """由主线程把任务停止状态同步到线程安全停止事件。"""
        if self._catalog_stop.is_set():
            return
        if self._stopped():
            self._catalog_stop.set()

    def _await_catalog_future(self, future: Future[bool]) -> bool:
        """短超时轮询后台结果，以便及时响应任务停止。"""
        while True:
            self._sync_catalog_stop()
            if self._catalog_stop.is_set():
                raise TaskStopped("任务已停止")
            try:
                return future.result(timeout=0.1)
            except TimeoutError:
                continue

    def _drain_catalog_confirmed(self) -> None:
        """在主线程输出已由目录确认的名称，避免后台线程直接操作日志。"""
        while True:
            try:
                name = self._catalog_confirmed.get_nowait()
            except Empty:
                return
            if name in self._confirmed_logged:
                continue
            self._confirmed_logged.add(name)
            self._log(f"识别到商品：{name}")

    def _shutdown_catalog_checks(self) -> None:
        """结束本轮后台目录查询并取消尚未开始的任务。"""
        self._catalog_stop.set()
        executor = self._catalog_executor
        self._catalog_executor = None
        self._catalog_futures.clear()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def _reset_catalog_checks(self) -> None:
        """开始新一轮流水线前清空上一轮的后台查询与确认日志状态。"""
        self._shutdown_catalog_checks()
        self._catalog_stop = threading.Event()
        self._catalog_query_failed = threading.Event()
        self._catalog_network_failed = threading.Event()
        while True:
            try:
                self._catalog_confirmed.get_nowait()
            except Empty:
                break
        self._confirmed_logged.clear()

    def _remember_candidate(self, value: Any) -> None:
        """候选入缓存并按出现顺序去重，同时在后台立即启动目录校验。"""
        text = str(value).strip()
        if (
            not text
            or text in self._pending_seen
            or not is_catalog_candidate_text(text)
        ):
            return
        self._pending_seen.add(text)
        self._pending_names.append(text)
        if self._catalog_checks_enabled:
            self._start_catalog_check(text)

    def _remember_candidates(self, values: Sequence[Any]) -> None:
        """批量记录一条 OCR 读取结果里的候选商品名。"""
        for value in values:
            self._remember_candidate(value)

    def _fallback_shop_items(self, candidates: Sequence[str]) -> list[str]:
        """目录无法确认商品时的本地兜底：剔除短名/过长名并裁剪前缀项。"""
        valid = [str(name).strip() for name in candidates if is_valid_recognition_text(name)]
        return prune_prefix_texts(valid)

    def _catalog_checks_requested(self, steps: Sequence[KeyStep]) -> bool:
        """判断本次运行是否需要联网校验目录。

        所有发布步骤都关闭 catalog_check 时不发起目录请求；未填写星空码仍会
        校验目录，只是最终不会上传。没有发布步骤时保持目录校验可用。
        """
        publish_cfgs = [
            step.publish_shop_items
            for step in steps
            if step.publish_shop_items is not None
        ]
        if publish_cfgs and all(
            not bool(cfg.get("catalog_check", True)) for cfg in publish_cfgs
        ):
            return False
        return True

    def _resolve_shop_items(self, *, catalog_check: bool) -> None:
        """把候选商品名写入最终列表；仅未确认项在目录失败时回退本地兜底。"""
        if self._items_resolved:
            return
        candidates = list(self._pending_names)
        catalog_check = catalog_check and self._catalog_checks_enabled
        try:
            if not candidates:
                self.shop_items = []
                self.catalog_status = (
                    CATALOG_STATUS_OK if catalog_check else CATALOG_STATUS_DISABLED
                )
            elif not catalog_check:
                self.catalog_status = CATALOG_STATUS_DISABLED
                self.shop_items = self._fallback_shop_items(candidates)
            else:
                confirmed: set[str] = set()
                unconfirmed: list[str] = []
                network_error = False
                catalog_error = False
                for name in candidates:
                    future = self._catalog_futures.get(name)
                    if future is None:
                        self._start_catalog_check(name)
                        future = self._catalog_futures[name]
                    try:
                        if self._await_catalog_future(future):
                            confirmed.add(name)
                    except AggregatorConnectionError:
                        network_error = True
                        unconfirmed.append(name)
                    except AggregatorPublishError:
                        catalog_error = True
                        unconfirmed.append(name)

                if network_error:
                    self.catalog_status = CATALOG_STATUS_NETWORK_ERROR
                elif catalog_error:
                    self.catalog_status = CATALOG_STATUS_ERROR
                else:
                    self.catalog_status = CATALOG_STATUS_OK

                # 目录已确认的名称直接保留（包括 1–3 字短名）；
                # 仅对目录无法确认的名称应用最小长度/噪声/前缀兜底。
                fallback_names = set(self._fallback_shop_items(unconfirmed))
                self.shop_items = [
                    name
                    for name in candidates
                    if name in confirmed or name in fallback_names
                ]
                self._drain_catalog_confirmed()
        finally:
            self._drain_catalog_confirmed()
            self._shutdown_catalog_checks()
        self._items_resolved = True

    # ── 执行 ─────────────────────────────────────────────────────────────
    def run(
        self,
        steps: Sequence[KeyStep | dict[str, Any]],
        *,
        on_sample: Callable[[dict[str, Any]], None] | None = None,
    ) -> PipelineResult:
        """执行完整步骤列表并返回本次运行的汇总结果。

        每个步骤按配置优先级分派到 gate/start_recognize/hold_until/shop_probe/
        publish_shop_items/wait/keys/单键流程。单个步骤的普通异常会转换为
        ``failed`` 结果并停止后续步骤；``TaskStopped`` 则向上抛出，交由外层任务控制。
        """
        result = PipelineResult(history_path=str(self.history_path))
        # 先把 JSON 字典统一转换为 KeyStep；解析失败会直接抛给调用方。
        self._reset_catalog_checks()
        parsed = [self._coerce_step(item) for item in steps]
        self._catalog_checks_enabled = self._catalog_checks_requested(parsed)
        self.catalog_status = (
            CATALOG_STATUS_OK if self._catalog_checks_enabled else CATALOG_STATUS_DISABLED
        )
        self._active_recognition = None
        self._items_resolved = False
        self.publish_uploaded = False
        self.summary_logged = False
        self.publish_connection_failed = False
        self.publish_failed = False

        for step in parsed:
            # 每一步开始前检查任务停止；停止时保留已完成的采样并结束。
            if self._stopped():
                result.stopped = True
                break
            try:
                if step.gate is not None:
                    passed = self._run_gate(step)
                    result.steps_run += 1
                    if not passed:
                        # gate 是入口条件：长时间未识别到指定文字即判定整个任务失败。
                        result.failed = True
                        result.failure_reason = (
                            f"未识别到「{self._gate_text(step.gate)}」"
                        )
                        break
                elif step.start_recognize is not None:
                    # 开启后，后续按住类步骤（keys/单键长按）会自动并行采样，
                    # 直到 hold_until 命中或任务结束。
                    self._active_recognition = {
                        "cfg": step.start_recognize,
                        "interval_s": step.interval_s,
                    }
                    result.steps_run += 1
                elif step.hold_until is not None:
                    matched = self._run_hold_until(step.hold_until, on_sample)
                    result.steps_run += 1
                    if not matched:
                        if self._stopped():
                            result.stopped = True
                        else:
                            expected = str(
                                (step.hold_until or {}).get("recognize", {}).get("text") or ""
                            ).strip()
                            result.failed = True
                            result.failure_reason = (
                                f"未识别到「{expected}」"
                                if expected
                                else "hold_until 未识别到指定文字"
                            )
                        break
                elif step.shop_probe is not None:
                    recognized_title = self._run_shop_probe(step.shop_probe)
                    result.steps_run += 1
                    if not recognized_title:
                        if self._stopped():
                            result.stopped = True
                        else:
                            result.failed = True
                            result.failure_reason = "未识别到任何商店标签标题"
                        break
                elif step.publish_shop_items is not None:
                    self._run_publish_shop_items(step.publish_shop_items)
                    result.steps_run += 1
                elif step.wait > 0:
                    self._sleep(step.wait)
                    result.steps_run += 1
                elif step.keys is not None:
                    self._run_keys_step(step, on_sample)
                    result.steps_run += 1
                else:
                    self._run_key_step(step, on_sample)
                    result.steps_run += 1
                self._drain_catalog_confirmed()
            except TaskStopped:
                # 停止信号必须继续向上传递，不能被当成本步骤失败吞掉。
                self._drain_catalog_confirmed()
                self._shutdown_catalog_checks()
                raise
            except Exception as error:
                # 其他异常（配置错误、OCR 异常等）记录为失败并终止当前流水线。
                result.failed = True
                result.failure_reason = str(error) or error.__class__.__name__
                break

        # 没有 publish 步骤时也在结束时生成最终商品列表；连接失败则使用本地兜底。
        if (
            not self._items_resolved
            and self._pending_names
            and not result.failed
            and not self._stopped()
        ):
            try:
                self._resolve_shop_items(catalog_check=True)
            except TaskStopped:
                raise
            except Exception as error:
                result.failed = True
                result.failure_reason = str(error) or error.__class__.__name__

        self._drain_catalog_confirmed()
        if not self._items_resolved:
            self._shutdown_catalog_checks()
        result.samples = list(self.samples)
        result.shop_items = list(self.shop_items)
        result.publish_uploaded = self.publish_uploaded
        result.summary_logged = self.summary_logged
        result.publish_connection_failed = self.publish_connection_failed
        result.publish_failed = self.publish_failed
        result.catalog_status = self.catalog_status
        return result

    def _coerce_step(self, item: KeyStep | dict[str, Any]) -> KeyStep:
        """把 JSON 字典步骤规范化为 KeyStep，并校验必要字段。

        JSON 中同一对象只能表达一种步骤类型；这里按固定优先级判断，
        例如带 gate 的对象不会同时被解释为按键步骤。
        """
        if isinstance(item, KeyStep):
            return item
        if not isinstance(item, dict):
            raise ValueError("流水线步骤必须是对象。")

        # 优先级 1：入口判断（gate）。
        if item.get("gate") is not None:
            gate = item.get("gate")
            if not isinstance(gate, dict):
                raise ValueError("gate 必须是对象。")
            return KeyStep(
                gate=gate,
                interval_s=float(item.get("interval_s", 1.0)),
                duration_s=float(item.get("duration_s", 0.0)),
            )

        # 优先级 2：按住直到识别到指定文字（命中后松开并可选触发按键）。
        if item.get("hold_until") is not None:
            hold_until = item.get("hold_until")
            if not isinstance(hold_until, dict):
                raise ValueError("hold_until 必须是对象。")
            return KeyStep(hold_until=hold_until)

        # 优先级 3：商店标题点击 + 卡片悬停识别（shop_probe）。
        if item.get("shop_probe") is not None:
            shop_probe = item.get("shop_probe")
            if not isinstance(shop_probe, dict):
                raise ValueError("shop_probe 必须是对象。")
            return KeyStep(shop_probe=shop_probe)

        # 优先级 4：自动发布商品到聚合站（publish_shop_items）。
        if item.get("publish_shop_items") is not None:
            publish_cfg = item.get("publish_shop_items")
            if not isinstance(publish_cfg, dict):
                raise ValueError("publish_shop_items 必须是对象。")
            return KeyStep(publish_shop_items=publish_cfg)

        # 优先级 5：持续识别开始（后续按住步骤期间并行识别）。
        if item.get("start_recognize") is not None:
            start_recognize = item.get("start_recognize")
            if not isinstance(start_recognize, dict):
                raise ValueError("start_recognize 必须是对象。")
            return KeyStep(
                start_recognize=start_recognize,
                interval_s=float(item.get("interval_s", 1.0)),
            )

        # 优先级 6：纯等待。
        if item.get("wait") is not None:
            return KeyStep(wait=float(item.get("wait", 0.0)))

        # 优先级 7：多键同时按住（由 start_recognize 控制并行识别）。
        if item.get("keys") is not None:
            raw_keys = item.get("keys")
            if not isinstance(raw_keys, (list, tuple)) or not raw_keys:
                raise ValueError("keys 必须是非空数组。")
            return KeyStep(
                keys=tuple(str(k) for k in raw_keys),
                seconds=(
                    float(item["seconds"]) if item.get("seconds") is not None else None
                ),
                post_delay=float(item.get("post_delay", 0.0)),
            )

        # 兜底：普通按键步骤。
        key = item.get("action")
        if not key:
            raise ValueError("按键步骤缺少 action。")
        return KeyStep(
            key=str(key),
            seconds=(
                float(item["seconds"]) if item.get("seconds") is not None else None
            ),
            post_delay=float(item.get("post_delay", 0.0)),
        )

    def _stopped(self) -> bool:
        """读取 runtime.stopped；测试替身或异常情况下返回 False。"""
        try:
            return bool(self.runtime.stopped)
        except TaskStopped:
            raise
        except Exception:
            return False

    def _sleep(self, seconds: float) -> None:
        """可中断睡眠：统一走 runtime.sleep，避免直接阻塞主循环。"""
        if seconds > 0:
            self.runtime.sleep(seconds)

    def _run_key_step(
        self,
        step: KeyStep,
        on_sample: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """执行单个按键步骤；长按时复用多键按住逻辑以支持并行识别。"""
        target = str(step.key)
        if step.seconds is not None:
            seconds = float(step.seconds)
            # start_recognize 开启后，把持续识别配置附加到这次长按上。
            if self._active_recognition is not None:
                self._run_keys_step(
                    KeyStep(keys=(target,), seconds=seconds),
                    on_sample,
                )
                return
            self.runtime.hold_key(target, seconds)
        else:
            self.runtime.press_key(target, post_delay=step.post_delay)

    def _run_keys_step(
        self,
        step: KeyStep,
        on_sample: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """同时按住多个按键 seconds 秒；带 recognize（或已开启持续识别）时在按住期间按间隔识别。

        按下和抬起直接使用 runtime 的前台输入 adapter；无论识别是否抛异常，
        finally 都按相反顺序释放按键，避免按键黏在按下状态。
        """
        keys = [str(k) for k in (step.keys or ())]
        if not keys:
            return
        seconds = float(step.seconds or 0.0)
        if seconds <= 0:
            for k in keys:
                self.runtime.press_key(k, post_delay=step.post_delay)
            return

        recognition = self._active_recognition
        cfg = recognition.get("cfg") if recognition is not None else None
        interval = (
            float(recognition.get("interval_s", 1.0)) if recognition is not None else 1.0
        )

        with self.runtime.pressed_keys(keys) as held:
            if cfg is not None:
                self._poll_section(cfg, interval, seconds, on_sample, wait=held.wait)
            else:
                # 保持按键状态，按底层单次等待上限分片，避免超过 8 秒报错。
                remaining = seconds
                while remaining > MAX_FOREGROUND_WAIT_SECONDS:
                    held.wait(MAX_FOREGROUND_WAIT_SECONDS)
                    remaining -= MAX_FOREGROUND_WAIT_SECONDS
                if remaining > 0:
                    held.wait(remaining)

    def _run_hold_until(
        self,
        cfg: dict[str, Any],
        on_sample: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """按住 keys 直到识别到指定文字；命中后松开按键、停止识别，并可选执行 on_match。

        ``recognize`` 定义 OCR 条件和 ``timeout_s``；超时或任务停止时停止轮询，
        但无论是否命中，按键都会在 finally 中释放。命中后的 on_match 只在松开按键后执行。
        """
        keys = [str(k) for k in (cfg.get("keys") or ())]
        if not keys:
            raise ValueError("hold_until 需要 keys 数组。")
        recognize = cfg.get("recognize")
        if not isinstance(recognize, dict):
            raise ValueError("hold_until 需要 recognize 对象。")
        interval_s = float(cfg.get("interval_s", 1.0))
        timeout_s = float(cfg.get("timeout_s", 0.0))
        on_match = cfg.get("on_match")
        if on_match is not None and not isinstance(on_match, dict):
            raise ValueError("hold_until 的 on_match 必须是对象。")

        matched = False

        def handle(sample: dict[str, Any]) -> bool:
            nonlocal matched
            if on_sample is not None:
                try:
                    on_sample(sample)
                except TaskStopped:
                    raise
                except Exception:
                    pass
            if sample.get("matched"):
                matched = True
                sample["triggered"] = True
                return True
            return False

        with self.runtime.pressed_keys(keys) as held:
            # 先全部按下，再在按住期间轮询 OCR，直到 handle 返回 True 或超时。
            self._poll_section(
                recognize,
                interval_s,
                timeout_s,
                handle,
                wait=held.wait,
            )

        if matched:
            # 命中后停止持续识别（若之前已开启），再执行 on_match 按键。
            # on_match 本身不参与本步骤的结果；解析失败时忽略，保持主流程继续。
            self._active_recognition = None
            if on_match is not None:
                try:
                    self._run_key_step(self._coerce_step(on_match))
                except (ValueError, TypeError, KeyError):
                    pass
        return matched

    def _run_shop_probe(self, cfg: dict[str, Any]) -> bool:
        """先 OCR 识别标题文字再点击 → 匹配金币图标定位卡片 → 悬停并调用 shop_ocr。

        返回本次是否至少识别并点击了一个标题；全部标题未识别时由调用方终止后续点击。
        配置字段：``settle_s`` 点击标题后的等待，``hover_s`` 悬停卡片后的等待，
        ``title_timeout_s``/``title_interval_s`` 标题 OCR 的重试参数；可选 ``scan``
        映射用于只扫描指定标题及其行列。标题识别失败时跳过该标题，不做固定坐标盲点。
        """
        settle_s = max(0.0, float(cfg.get("settle_s", 0.8)))
        hover_s = max(0.0, float(cfg.get("hover_s", 0.5)))
        title_timeout_s = max(0.0, float(cfg.get("title_timeout_s", 5.0)))
        title_interval_s = max(0.05, float(cfg.get("title_interval_s", 0.2)))
        # scan 为可选过滤："all"/"*" 表示该标题扫描全部卡片；
        # 数组形式表示只扫描指定的 (row, col)，非法坐标会被跳过。
        scan_cfg = cfg.get("scan")
        scan_map: dict[str, list[tuple[int, int]] | None] | None = None
        if isinstance(scan_cfg, dict):
            scan_map = {}
            for name, spec in scan_cfg.items():
                if isinstance(spec, str) and spec.strip().lower() in ("all", "*"):
                    scan_map[str(name)] = None
                elif isinstance(spec, (list, tuple)):
                    coords: list[tuple[int, int]] = []
                    for pair in spec:
                        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                            try:
                                coords.append((int(pair[0]), int(pair[1])))
                            except (TypeError, ValueError):
                                continue
                    scan_map[str(name)] = coords
        # 只遍历标题列表；scan_map 存在时还需命中过滤表。
        titles = list(SHOP_TAB_TITLES)
        if scan_map is not None:
            titles = [t for t in titles if t in scan_map]
        records: list[dict[str, Any]] = []
        self.pending_move_positions = []
        recognized_title = False
        for title in titles:
            if self._stopped():
                break
            # 每个标题都重新 OCR 定位；只有找到文字才点击，未找到则直接跳过该标题。
            center = recognize_shop_title(
                self.runtime,
                title,
                timeout_s=title_timeout_s,
                interval_s=title_interval_s,
            )
            if center is None:
                continue
            tx, ty = center
            recognized_title = True
            self.runtime.click(tx, ty)
            self._sleep(settle_s)

            # 用金币图标检测替代固定卡片槽位；检测结果在归一化帧中，由 Runtime 反算。
            frame = self.runtime.capture()
            centers = detect_coin_centers(
                frame,
                horizontal_scale=float(getattr(self.runtime, "capture_horizontal_scale", 1.0)),
                vertical_scale=float(getattr(self.runtime, "capture_vertical_scale", 1.0)),
            )
            cards = list(group_coin_cards(centers))
            if scan_map is not None:
                spec = scan_map.get(title)
                if spec is not None:
                    wanted = set(spec)
                    cards = [c for c in cards if (c.row, c.col) in wanted]

            # 多个金币图标的中心先全部进入待移动位置，再逐个悬停触发 shop_ocr。
            pending_positions = [card.center for card in cards]
            self.pending_move_positions.extend(pending_positions)

            # 逐张卡片：移入金币图标中心 → 等待详情浮层出现 → 调用 F8 同款商品名识别。
            for card in cards:
                if self._stopped():
                    break
                mx, my = card.center
                self.runtime.move(mx, my)
                self._sleep(hover_s)
                recognition = self._capture_shop_item()
                # 名称先作为候选独立收集，最终经目录校验或兜底过滤后写入商品列表；
                # raw_texts 仍会完整写入 records，便于问题排查。
                item_name = recognition.item_name or ""
                self._remember_candidate(item_name)
                # 每张卡片单独留档，记录源标题、行列、中心坐标、识别分支和原始 OCR。
                records.append(
                    {
                        "title": title,
                        "row": card.row,
                        "col": card.col,
                        "center": [mx, my],
                        "item_name": item_name or None,
                        "raw_texts": recognition.raw_texts,
                        "method": recognition.method,
                    }
                )

        self._append_history(
            {
                "at": _now_iso(),
                "name": self.name,
                "titles": list(titles),
                "pending_positions": [list(point) for point in self.pending_move_positions],
                "items": records,
            }
        )
        return recognized_title

    def _run_publish_shop_items(self, cfg: dict[str, Any]) -> None:
        """将最终识别结果发布到聚合站商店频道（复用同一接口与校验）。

        先从短读取缓存的候选名去重，再按 ``catalog_check`` 查询聚合站目录并写入
        商品列表；目录连接失败时回退本地短名/前缀兜底过滤。没有配置星空码时仍会
        生成最终商品列表，但不上传；发布异常会转换成 RuntimeError 交给上层记录。
        """
        identity = self.publish_identity or {}
        star_code = str(identity.get("starCode") or "").strip()
        catalog_check = bool(cfg.get("catalog_check", True))
        self._resolve_shop_items(catalog_check=catalog_check)
        if self.catalog_status == CATALOG_STATUS_NETWORK_ERROR:
            # 目录校验阶段确认过网络问题，后续即使有星空码也不上传。
            return
        if not star_code:
            # 没有配置星空码时不发布；识别信息会在任务结束时统一输出。
            return
        items = list(self.shop_items)
        if not items:
            return
        # 上传前先输出最终识别内容，网络失败时也能看到已识别结果。
        self._log("识别结果：" + " / ".join(items))
        self.summary_logged = True
        self._log("扫描内容完毕，正在上传聚合站。")
        # 目录查询与 batch 请求都在 aggregator_publish 中完成；这里只负责日志和历史。
        try:
            outcome = publish_shop_items(
                items,
                star_code=star_code,
                author_uid=str(identity.get("authorUid") or ""),
                author_name=str(identity.get("authorName") or ""),
                catalog_check=False,
                stop_check=lambda: self._stopped(),
            )
        except AggregatorConnectionError as error:
            self.publish_connection_failed = True
            self.publish_failed = True
            raise RuntimeError("聚合站连接失败，请检查网络后重新运行。") from error
        except AggregatorPublishError as error:
            self.publish_failed = True
            raise RuntimeError(f"聚合站发布：{error}") from error
        if outcome.published_items:
            self.publish_uploaded = True
        # 只向历史写入可公开的摘要与条目 id，不把 ownerToken 写入历史文件。
        self._append_history(
            {
                "at": _now_iso(),
                "name": self.name,
                "publish": {
                    "published_items": list(outcome.published_items),
                    "skipped_items": list(outcome.skipped_items),
                    "ids": [entry["id"] for entry in outcome.entries],
                    "state_path": outcome.state_path,
                },
            }
        )

    # ── 入口判断 ─────────────────────────────────────────────────────────
    @staticmethod
    def _gate_text(gate: dict[str, Any]) -> str:
        return str(gate.get("text") or "").strip()

    def _run_gate(self, step: KeyStep) -> bool:
        """轮询 gate 条件，命中返回 True；超时或停止返回 False。"""
        cfg = step.gate or {}
        expected = self._gate_text(cfg)
        if not expected:
            raise ValueError("gate 必须提供 text。")
        matched = False

        def handle(sample: dict[str, Any]) -> bool:
            # gate 只关心是否命中，命中后让轮询提前结束。
            nonlocal matched
            if sample.get("matched"):
                matched = True
                return True
            return False

        # 只记录 gate 结果，不再重复写入整段采样；完整扫描结果由 shop_probe 留存。
        self._poll_section(cfg, step.interval_s, step.duration_s, handle)
        self._append_history(
            {
                "at": _now_iso(),
                "name": self.name,
                "gate": expected,
                "matched": matched,
            }
        )
        return matched

    # ── 轮询识别 ─────────────────────────────────────────────────────────
    def _poll_section(
        self,
        cfg: dict[str, Any],
        interval_s: float,
        duration_s: float,
        on_sample: Callable[[dict[str, Any]], bool | None] | None = None,
        *,
        wait: Callable[[float], None] | None = None,
    ) -> None:
        """按 interval 周期 OCR，直到 duration_s 用尽、命中回调返回 True 或任务停止。"""
        cfg = cfg or {}
        interval = max(0.05, float(interval_s))
        duration = max(0.0, float(duration_s))
        expected: str = str(cfg.get("text") or "")
        roi = self._resolve_roi(cfg.get("roi"))
        mode = str(cfg.get("mode") or "").strip().lower()
        started = time.monotonic()
        # duration<=0 表示不设总预算（由命中回调或任务停止结束）。
        deadline = started + duration if duration > 0 else started

        # PeriodicSchedule requires positive intervals AND positive cooldowns;
        # an unused tiny cooldown keeps the scheduler contract satisfied.
        # 这里把 interval 作为采样最小间隔；循环中再按小步睡眠以便及时响应停止。
        schedule = PeriodicSchedule({"ocr": interval}, {"ocr": 0.01}, now=time.monotonic())
        while not self._stopped():
            now = time.monotonic()
            if duration > 0 and now >= deadline:
                break
            if "ocr" not in schedule.due(now):
                # 距离下次采样还有间隔：分段睡眠，保证可中断。
                pause = max(0.05, min(interval * 0.25, 0.25))
                if duration > 0:
                    pause = min(pause, max(0.0, deadline - now))
                (wait or self._sleep)(pause)
                continue

            if mode == "shop_item":
                recognition = self._capture_shop_item()
                hits = [recognition.item_name] if recognition.item_name else []
                sample = {
                    "at": _now_iso(),
                    "elapsed_s": round(now - started, 2),
                    "texts": hits,
                    "raw_texts": recognition.raw_texts,
                    "method": recognition.method,
                    "matched": self._match_expected(expected, hits),
                }
            else:
                hits = self._capture_texts(roi)
                sample = {
                    "at": _now_iso(),
                    "elapsed_s": round(now - started, 2),
                    "texts": hits,
                    "matched": self._match_expected(expected, hits),
                }
            # 只有商品识别模式才收集候选；gate/hold_until 等界面文本不作为商品。
            if mode == "shop_item":
                self._remember_candidates(hits)
            self._drain_catalog_confirmed()
            self.samples.append(sample)
            if len(self.samples) > MAX_SAMPLES_PER_SECTION:
                self.samples = self.samples[-MAX_SAMPLES_PER_SECTION:]
            # 回调返回 True 表示本区间目标已满足；回调异常不应打断流水线。
            should_stop = False
            if on_sample is not None:
                try:
                    should_stop = bool(on_sample(sample))
                except TaskStopped:
                    raise
                except Exception:
                    should_stop = False
            if should_stop:
                break
            schedule.checked("ocr", time.monotonic(), acted=False)

    def _log(self, text: str) -> None:
        """优先使用 runtime.log；测试替身缺少日志方法时静默忽略。"""
        log = getattr(self.runtime, "log", None)
        if callable(log):
            try:
                log(text)
            except TaskStopped:
                raise
            except Exception:
                pass

    @staticmethod
    def _match_expected(expected: str, hits: Sequence[str]) -> bool | None:
        """匹配识别文本；空文本不做匹配（返回 None）。OCR 可能拆词，按整行再拼一次。"""
        if not expected:
            return None
        if any(expected in text for text in hits):
            return True
        joined = "".join(text.strip() for text in hits)
        return expected in joined

    def _resolve_roi(self, raw: Any) -> tuple[int, int, int, int]:
        """解析 [x,y,w,h] ROI；格式错误时使用全画面 1280×720 兜底。"""
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            try:
                return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
            except (TypeError, ValueError):
                return FULL_ROI
        return FULL_ROI

    def _capture_texts(self, roi: tuple[int, int, int, int]) -> list[str]:
        """捕获一帧并 OCR，返回文本列表（异常时返回空列表）。"""
        try:
            hits = self.runtime.ocr(roi=roi)
            return [h.text for h in hits if getattr(h, "text", "")]
        except TaskStopped:
            raise
        except Exception:
            return []

    def _capture_shop_item(self) -> ShopItemRecognition:
        """按 shop_ocr.rs 的流程识别格连商店商品名（异常时返回未识别）。"""
        try:
            return recognize_shop_item(self.runtime)
        except TaskStopped:
            raise
        except Exception:
            return ShopItemRecognition(None, [], "error")

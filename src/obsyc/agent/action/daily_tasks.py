from __future__ import annotations

from obsyc.agent.runtime_paths import data_directory

from datetime import datetime
import re
from typing import Any

from obsyc.custom_action import CustomAction

from obsyc.agent.client_config import parse_custom_param
from obsyc.agent.daily.catalog import PHONE_APPS, classify_daily_mission
from obsyc.agent.daily.clock import (
    is_module_completed_today,
    next_daily_reset,
    record_module_result,
    server_day_key,
)
from obsyc.agent.daily.modules import DEFAULT_MODULE_ORDER, MODULE_REGISTRY
from obsyc.agent.daily.runtime import Executors
from obsyc.agent.diagnostics import save_image
from obsyc.agent.file_io import write_json
from obsyc.agent.navigation.models import GameWindowClosed, NavigationError
from obsyc.agent.registration import agent_action
from obsyc.agent.task_control import TaskStopped
from obsyc.agent.telemetry import record_task_metrics
from obsyc.agent.zh_text import normalize_zh_ocr
from obsyc.paths import app_root

ROOT = app_root()


def _selected_modules(params: dict[str, Any]) -> list[str]:
    explicit = params.get("modules")
    if isinstance(explicit, dict):
        return [mid for mid in DEFAULT_MODULE_ORDER if explicit.get(mid, False)]
    if isinstance(explicit, list):
        return [mid for mid in DEFAULT_MODULE_ORDER if mid in explicit]
    flag_map = {mid: params.get(f"enable_{mid}") for mid in DEFAULT_MODULE_ORDER}
    if any(value is not None for value in flag_map.values()):
        return [mid for mid in DEFAULT_MODULE_ORDER if bool(flag_map[mid])]
    return list(DEFAULT_MODULE_ORDER)


@agent_action("DailyRoutineAction", stop_on_failure=True)
class DailyRoutineAction(CustomAction):
    def run(self, context, argv):
        runtime = Executors(context)
        params = parse_custom_param(argv.custom_action_param)
        check_main_ui = bool(params.get("check_main_ui", True))
        skip_completed = bool(params.get("skip_completed_today", False))
        modules = _selected_modules(params)
        day_key = server_day_key()
        reset_at = next_daily_reset().strftime("%m-%d %H:%M")

        runtime.log(f"开始执行《星布谷地》日常一条龙（游戏日 {day_key}，下次 06:00 刷新：{reset_at}）……")
        if not modules:
            runtime.log("未勾选任何日常子模块，已结束。")
            return True

        done_count = 0
        skipped_count = 0
        warn_count = 0
        module_statuses: dict[str, str] = {}

        try:
            if runtime.stopped:
                runtime.log("检测到停止请求，日常一条龙提前结束。")
                raise TaskStopped("检测到停止请求，日常一条龙提前结束。")

            if check_main_ui:
                if runtime.ui.ensure_main_hud():
                    runtime.log("已确认游戏处于主界面 HUD。")
                elif runtime.stopped:
                    runtime.log("检测到停止请求，日常一条龙提前结束。")
                    raise TaskStopped("检测到停止请求，日常一条龙提前结束。")
                else:
                    runtime.log("未完全匹配主界面关键词，继续按 OCR 模式执行已勾选模块。")

            for module_id in modules:
                if runtime.stopped:
                    runtime.log("检测到停止请求，日常一条龙提前结束。")
                    raise TaskStopped("检测到停止请求，日常一条龙提前结束。")
                label, runner = MODULE_REGISTRY[module_id]
                if skip_completed and is_module_completed_today(module_id, day_key):
                    runtime.log(f"【{label}】今日（{day_key} 06:00 后）已完成，自动跳过。")
                    skipped_count += 1
                    module_statuses[module_id] = "skipped"
                    continue
                try:
                    result = runner(runtime, params)
                except TaskStopped:
                    runtime.log("检测到停止请求，日常一条龙提前结束。")
                    raise
                except GameWindowClosed:
                    runtime.log("检测到游戏窗口已关闭，日常一条龙提前结束。")
                    raise
                except Exception as error:
                    if isinstance(error, NavigationError) and runtime.stopped:
                        runtime.log("检测到停止请求，日常一条龙提前结束。")
                        raise TaskStopped(str(error)) from error
                    runtime.diagnostic(f"daily_{module_id}", str(error))
                    runtime.log(f"【{label}】执行异常：{error}，将继续下一项。")
                    record_module_result(module_id, "failed", str(error), day_key=day_key)
                    warn_count += 1
                    module_statuses[module_id] = "failed"
                    continue

                if runtime.stopped or result.status == "stopped":
                    module_statuses[module_id] = "stopped"
                    runtime.log("检测到停止请求，日常一条龙提前结束。")
                    raise TaskStopped("检测到停止请求，日常一条龙提前结束。")

                module_statuses[module_id] = str(result.status)
                if result.status == "done":
                    done_count += 1
                    record_module_result(module_id, "done", result.summary, day_key=day_key)
                elif result.status == "skipped":
                    skipped_count += 1
                else:
                    warn_count += 1
                runtime.log(f"【{result.label}】{result.summary}")
        finally:
            record_task_metrics(done=done_count, skipped=skipped_count, warn=warn_count, total=len(modules))

        runtime.log(
            f"《星布谷地》日常一条龙结束：完成 {done_count} 项，跳过 {skipped_count} 项，待校准/异常 {warn_count} 项。"
        )
        return True


@agent_action("obsyc.daily_module")
class DailyModuleAction(CustomAction):
    """Run a single named daily module independently."""

    def run(self, context, argv):
        runtime = Executors(context)
        params = parse_custom_param(argv.custom_action_param)
        module_id = str(params.get("module") or "")
        if module_id not in MODULE_REGISTRY:
            runtime.log(f"未知的日常子模块：{module_id}")
            return False
        if runtime.stopped:
            runtime.log("检测到停止请求，日常模块提前结束。")
            raise TaskStopped("检测到停止请求，日常模块提前结束。")
        label, runner = MODULE_REGISTRY[module_id]
        day_key = server_day_key()
        runtime.log(f"开始单独执行日常模块：【{label}】（游戏日 {day_key}）……")
        result = runner(runtime, params)
        if runtime.stopped or result.status == "stopped":
            runtime.log(f"【{label}】检测到停止请求，已提前结束。")
            raise TaskStopped("检测到停止请求，日常模块提前结束。")
        if result.status == "done":
            record_module_result(module_id, "done", result.summary, day_key=day_key)
        runtime.log(f"【{result.label}】{result.summary}")
        return result.status in {"done", "skipped"}


@agent_action("InspectUIAction")
class InspectUIAction(CustomAction):
    """Capture a 1280x720 UID-masked screenshot + full OCR box dump for Day-1 calibration."""

    def run(self, context, argv):
        runtime = Executors(context)
        params = parse_custom_param(argv.custom_action_param)
        save_snapshot = bool(params.get("save_snapshot", True))
        raw_tag = str(params.get("tag") or "screen").strip()
        tag = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]", "_", raw_tag)[:32] or "screen"

        frame = runtime.capture()
        h, w = frame.shape[:2]
        hud = runtime.ui.is_main_hud(frame=frame)
        phone = runtime.ui.is_phone_open(frame=frame)
        hits = runtime.ocr(frame=frame)

        norm_texts = [normalize_zh_ocr(hit.text) for hit in hits]
        detected_apps = [
            app_id
            for app_id, labels in PHONE_APPS.items()
            if any(any(lbl in text for lbl in labels) for text in norm_texts)
        ]
        detected_missions = [
            {"text": hit.text, "tier": tier, "box": list(hit.box)}
            for hit in hits
            if (tier := classify_daily_mission(hit.text)) is not None
        ]

        saved_note = ""
        if save_snapshot:
            now = datetime.now().astimezone()
            folder = data_directory(ROOT) / "debug" / "calibration"
            stem = f"{now.strftime('%Y%m%d-%H%M%S')}-{tag}"
            img_path = save_image(folder / f"{stem}.png", frame, full_frame=True)
            json_path = folder / f"{stem}.json"
            payload = {
                "captured_at": now.isoformat(timespec="seconds"),
                "tag": tag,
                "frame_size": [int(w), int(h)],
                "is_main_hud": hud,
                "is_phone_open": phone,
                "detected_phone_apps": detected_apps,
                "detected_daily_missions": detected_missions,
                "ocr_count": len(hits),
                "ocr_hits": [
                    {
                        "text": hit.text,
                        "box": list(hit.box),
                        "center": list(hit.center),
                        "score": round(float(hit.score), 4),
                    }
                    for hit in hits
                ],
            }
            write_json(json_path, payload)
            saved_note = f"，已导出校准包：debug/calibration/{img_path.name} + {json_path.name}"

        sample = " | ".join(hit.text for hit in hits[:20]) if hits else "（无识别文本）"
        runtime.log(
            f"画面自检完成：{w}×{h}，主界面={hud}，手机={phone}，OCR 命中 {len(hits)} 条{saved_note}。"
        )
        runtime.log(f"OCR 采样文本：{sample}", detail=True)
        return True

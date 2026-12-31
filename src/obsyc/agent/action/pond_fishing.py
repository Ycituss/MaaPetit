"""Stationary fishing with the inland engine. No stock line navigation."""

import time
from abc import ABC, abstractmethod
from collections import Counter

import cv2
import numpy as np

from obsyc.agent.action import inland_lake_fishing as lake
from obsyc.agent.action.pond_aim import aim_options
from obsyc.agent.action.pond_route import Lost, PondAborted
from obsyc.agent.action.pond_scan import marginal, shadow
from obsyc.agent.coastal_samples import CoastalSampleCollector
from obsyc.agent.inland_ai import DEFAULT_INLAND_LINE_MODEL
from obsyc.agent.task_control import TaskStopped


class HookVision(lake.FishingVision):
    """Signal a confirmed bite to this pond session only."""

    first_check = None
    hooked_at = None

    def detect_bite(self, frame, **kwargs):
        hit = super().detect_bite(frame, **kwargs)
        if hit is not None:
            self.hooked_at = time.monotonic()
        return hit


class PondFishing(ABC):
    patrol_name = "six_ponds"
    sample_mode = "inland_lake"
    label = "双排六池钓鱼"
    fixed_pond = True
    food_watch = None

    @staticmethod
    @abstractmethod
    def water_segmenter(): ...

    @abstractmethod
    def run_session(self): ...

    @abstractmethod
    def in_pond(self, fishes, angle=0): ...

    @abstractmethod
    def view_ok(self, frame): ...

    @abstractmethod
    def empty_preview(self, pond): ...

    @abstractmethod
    def leave_after_catch(self, pond): ...

    vision_type = HookVision
    water_error = Lost

    def __init__(self, route, task_id):
        self.route = route
        rt = self.rt = route.rt
        self.adapter = route.adapter
        params = route.params
        self.task_id = task_id
        self.per_visit = max(0, int(params.get("per_visit", 0)))
        self.auto_eat = bool(params.get("auto_eat", True))
        self.record_harvest = bool(params.get("record_harvest", True))
        self.quality = lake.normalize_fish_target_quality(
            params.get("target_quality", "all")
        )
        self.strategy = lake.resolve_inland_cast_strategy(
            params.get("cast_strategy", "flick_cast")
        )
        self.screenshot_dir = None
        self.mask_screenshot_uid = params.get("radiant_screenshot_mask_uid") is not False
        if params.get("auto_radiant_screenshot") is True:
            try:
                self.screenshot_dir = lake.radiant_screenshot_dir(
                    params.get("radiant_screenshot_dir")
                )
            except (ValueError, RuntimeError):
                rt.log("焕彩截图目录无效，本次不保存截图。")
        self.seg = self.water_segmenter()
        fish = lake.get_fish_detector()
        if not (self.seg and self.seg.ready and fish and fish.ready):
            raise Lost("未能加载水域分割或鱼影检测模型")
        self.cached = None
        self.remaining = 0
        self.look = bool(params.get("check_sides", True))
        self.confirmed_at = 0.0
        self.observed_water = self.observed_frame = self.observed_generation = None
        self.fv = self.vision_type(
            fullscreen=rt.display_profile == lake.DisplayProfile.FULLSCREEN,
            horizontal_scale_fn=lambda: rt.capture_horizontal_scale,
        )
        self.cv = lake.CoastalVision()
        self.food = lake.FoodVision(
            horizontal_scale_fn=lambda: rt.capture_horizontal_scale
        )
        self.dialog = lake.DialogueDetector(
            vertical_scale_fn=lambda: rt.capture_vertical_scale,
            horizontal_scale_fn=lambda: rt.capture_horizontal_scale,
        )
        if not (self.fv.bite_ready and self.cv.reticle_ready):
            raise Lost("缺少咬钩或落点识别模板")
        if self.auto_eat and not self.food.ready:
            raise Lost("自动进食所需模板不可用")
        self.guard = lake.NetworkReconnectGuard.from_context(rt.context, params=params)
        self.count = lake._SessionCounters()
        self.harvest = Counter()
        self.skip = []
        self.adaptive = lake.CoastalAdaptiveTracker()
        # Only for the stock popup, reconnect and food handler. Never call startup/step.
        self.idle = lake._ContinuousLinePatrol()
        self.popup = lake._PatrolPopupState()
        self.footprints = lake.HudFootprintsClaimState.from_params({})
        self.stop = lake.FishingStopController(
            lake.parse_fishing_stop_policy(
                dict(max_catches=params.get("max_catches", 0), no_catch_stop_minutes=0),
                mode="inland_lake",
            )
        )
        self.stats = lake.FishingSessionTracker(
            "inland_lake",
            record_harvest=self.record_harvest,
            meta=dict(
                obsyc_task_id=task_id,
                patrol_strategy=self.patrol_name,
                line_model=DEFAULT_INLAND_LINE_MODEL,
                cast_strategy=self.strategy.key,
                target_quality=self.quality,
            ),
            clock=lake.active_clock(),
        )
        self.sampler = CoastalSampleCollector(
            mode=self.sample_mode,
            controller=getattr(rt, "controller", None),
        )

    def equip(self):
        if (
            lake._ensure_inland_rod_ready(self.rt, self.adapter, self.fv, self.count)
            is not None
        ):
            raise PondAborted(self.count.stop_reason or "未能装备鱼竿")

    def segment(self, frame):
        return self.seg.segment(frame, refine_white_line_cv=False)

    def detect(self, frame, water=None, *, escape=False, weak=False):
        confidence = lake.INLAND_AI_CONF_FISH
        if escape:
            confidence = (
                lake.ESCAPE_WEAK_RECHECK_CONF_FISH
                if weak
                else lake.INLAND_AI_ESCAPE_CONF_FISH
            )
        if getattr(self.route, "early_dx", 0):
            # A mid-reel miss must not trigger a same-frame recast facing a bridge.
            return []
        return lake.detect_inland_fish_shadows(
            frame,
            water_mask=water,
            use_inland_seg=water is None,
            inland_segmenter=self.seg,
            conf_fish=confidence,
            # Six fixed ponds are above the path. The HUD, avatar and water
            # filters remain active. Other routes still mask the route line.
            mask_route_line=not escape and not self.fixed_pond,
        )

    def need_margin(self, detected, check_margin):
        return self.look and (check_margin or not detected)

    def reach_water(self, frame, water):
        return water

    def ready_to_cast(self, fish, water):
        return lake.is_ready_to_cast_inland(
            fish,
            water_mask=water,
            at_shore=True,
            bank_aware=self.strategy.key == "adaptive_flick",
        )

    def cast_candidates(self, hits, reach):
        candidates = lake.filter_castable_inland_fishes(
            hits,
            target_quality=self.quality,
            skip_zones=self.skip,
            now=lake.task_time.monotonic(),
            water_mask=reach,
            bank_aware=self.strategy.key == "adaptive_flick",
        )
        return [f for f in candidates if self.ready_to_cast(f, reach)]

    def observe_school(self, frame, *, check_margin=False, water=None):
        if water is None:
            seg = self.segment(frame)
            water = seg.water_mask if seg is not None and seg.water_px >= 2500 else None
        self.observed_frame = frame
        self.observed_generation = self.adapter.generation
        self.observed_water = water
        if water is None:
            return [], 0
        detected = self.in_pond(self.detect(frame, water))
        extra = (
            self.in_pond(
                marginal(frame, water, detected, fixed_pond=True)
                if self.fixed_pond
                else marginal(frame, water, detected)
            )
            if self.need_margin(detected, check_margin)
            else []
        )
        if extra:
            self.route.event(
                f"edge_hints loc={[(int(d.cx), int(d.cy), round(d.confidence, 2)) for d in extra]}"
            )

        reach = self.reach_water(frame, water)

        ready = self.cast_candidates(detected, reach)
        # Only use a partially occluded fish after a second observation; never
        # include it in the reticle detector or in the escape classifier.
        if not ready and extra:
            ready = self.cast_candidates([shadow(d) for d in extra], reach)
        count = sum(
            self.quality != "gold_only" or d.is_gold for d in [*detected, *extra]
        )
        return ready, count

    def targets(self, frame):
        return self.observe_school(frame)[0]

    def preview(self, pond, frame):
        self.skip.clear()
        self.cached = None
        if self.view_ok(frame):
            self.cache_scan(pond, frame, "preview")

    def cache_scan(self, pond, frame, stage):
        at = time.monotonic()
        ready, n = self.observe_school(frame, check_margin=True)
        self.cached = (pond, at, ready, n)
        self.route.event(f"{stage} pond={pond} count={n} ready={len(ready)}")

    def preview_water(self, pond, frame, prior, now):
        return None

    def preview_radius(self, pond, prior, age, ready, n):
        if prior[0] == pond and 0 <= age < 0.55:
            return lake.FISH_CONFIRM_MATCH_PX
        return None

    def confirm(self, pond, frame):
        start = time.monotonic()
        prior, self.cached = self.cached, None
        water = self.preview_water(pond, frame, prior, start)
        ready, n = self.observe_school(frame, check_margin=not prior, water=water)
        self.remaining = max(self.remaining, n)
        radius = (
            self.preview_radius(pond, prior, start - prior[1], ready, n)
            if prior
            else None
        )
        if prior is not None and radius is not None:
            self.remaining = max(self.remaining, prior[3])
            if ready and prior[2]:
                first = ready[0]
                if (
                    lake.match_fish_shadow(
                        prior[2],
                        (first.cx, first.cy),
                        max_distance=radius,
                        is_gold=first.is_gold,
                    )
                    is not None
                ):
                    self.route.event(
                        f"preview_confirm pond={pond} count={self.remaining}"
                        f" age_ms={round((start - prior[1]) * 1000)} radius={radius:.0f}"
                    )
                    self.confirmed_at = start
                    return first, frame
        if not ready:
            return None
        # Beta.2 uses 45 ms between stationary samples with a 15 ms floor.
        # Count inference time and keep both frames independent.
        self.rt.sleep(max(0.015, 0.045 - (time.monotonic() - start)))
        if self.rt.stopped:
            return None
        second = self.rt.capture()
        self.confirmed_at = time.monotonic()
        water = self.observed_water
        if second is None or frame.shape != second.shape:
            return None
        if water is not None:
            delta = cv2.absdiff(
                frame[90:630:8, 140:1140:8], second[90:630:8, 140:1140:8]
            )
            if np.mean(delta > 16) > 0.08 or self.confirmed_at - start > 0.25:
                water = None
        live, count = self.observe_school(
            second, check_margin=ready[0].source == "edge_hint", water=water
        )
        self.remaining = max(self.remaining, count)
        target = lake.match_fish_shadow(
            live,
            (ready[0].cx, ready[0].cy),
            max_distance=lake.FISH_CONFIRM_MATCH_PX,
            is_gold=ready[0].is_gold,
        )
        return (target, second) if target else None

    def check_hud(self):
        # Includes the proactive hunger check and Z food recovery.
        for _ in range(18):
            status, frame = lake._guard_patrol_frame(
                self.rt,
                self.adapter,
                self.idle,
                self.route.capture(),
                f_vision=self.fv,
                fd_vision=self.food,
                detector=self.dialog,
                net_guard=self.guard,
                counters=self.count,
                skip_zones=self.skip,
                auto_eat=self.auto_eat,
                popup_state=self.popup,
                cast_strategy_key=self.strategy.key,
            )
            if status == "ok":
                return frame
            if status != "continue":
                if status == "stopped" or self.rt.stopped:
                    raise TaskStopped("手动停止")
                raise PondAborted(self.count.stop_reason or f"钓鱼界面检查未通过（{status}）")
            self.rt.sleep(0.1)
        raise Lost("钓鱼界面多次未能恢复")

    def bite_limit(self, target):
        return 20.0

    def cast_setup(self, frame):
        return self.adapter, aim_options(self, frame)

    def cast(self, target, frame, *, chained=False):
        # Includes escape detection, one retry, reactive eating, and catch statistics.
        adapter, options = self.cast_setup(frame)
        return lake._fish_confirmed_target(
            self.rt,
            adapter,
            self.cv,
            self.fv,
            self.dialog,
            self.food,
            self.adaptive,
            self.stop,
            self.guard,
            self.stats,
            self.harvest,
            self.count,
            self.skip,
            target=target,
            target_frame=frame,
            detect_fish=self.detect,
            segment_frame=self.segment,
            **options,
            at_shore=True,
            bank_aware=self.strategy.key == "adaptive_flick",
            chained_cast=chained,
            detect_fish_strict_with_water=self.detect,
            detect_fish_with_water=lambda img, wm: self.detect(img, wm, escape=True),
            detect_weak_fish=lambda img, wm: self.detect(
                img, wm, escape=True, weak=True
            ),
            target_quality=self.quality,
            verify_fish_before_release=self.strategy.verify_fish_before_release,
            predictive_lead=self.strategy.predictive_lead,
            direct_first_move=self.strategy.direct_first_move,
            bite_timeout=self.bite_limit(target),
            reel_timeout=45.0,
            auto_eat=self.auto_eat,
            record_harvest=self.record_harvest,
            footprints_vision=None,
            footprints_state=self.footprints,
            sampler=self.sampler,
            cast_strategy_key=self.strategy.key,
            screenshot_dir=self.screenshot_dir,
            mask_screenshot_uid=self.mask_screenshot_uid,
            radiant_route=self.patrol_name,
        )

    def visit(self, pond):
        """Return True only for a successful session-wide stop."""
        self.skip.clear()
        empty = failures = 0
        self.remaining = 0
        initial = self.count.catches
        while not self.rt.stopped:
            self.stop.patrol()
            frame = self.check_hud()
            if not self.view_ok(frame):
                self.route.top()
                self.route.stand(pond)
                frame = self.check_hud()
                if not self.view_ok(frame):
                    raise self.water_error("恢复钓鱼界面后未能确认水面")
            if failures >= 3 or (
                self.per_visit and self.count.catches - initial >= self.per_visit
            ):
                break
            # Previously confirmed school and two independent empty looks
            # after a catch: check the blind spot now instead of polling again.
            chain_empty = (
                self.look
                and self.count.catches > initial
                and self.remaining > 0
                and self.cached
                and not self.cached[2]
                and time.monotonic() - self.cached[1] < 0.55
            )
            previous_empty = self.empty_preview(pond)
            confirmed = self.confirm(pond, frame)
            if not confirmed:
                empty_pair = (
                    previous_empty
                    and not self.remaining
                    and self.observed_water is not None
                )
                empty = 3 if chain_empty or empty_pair else empty + 1
                if empty >= 3:
                    break
                self.rt.sleep(0.13)
                continue
            empty = 0
            fish, image = confirmed
            self.fv.hooked_at = None
            self.route.event(
                f"aim pond={pond} count={self.remaining} casts={self.count.casts}"
            )
            result = self.cast(
                fish, image, chained=self.count.catches > initial and failures == 0
            )
            self.route.event(
                f"fish pond={pond} xy={fish.cx:.0f},{fish.cy:.0f} {result.status} "
                f"reason={result.cancel_reason} casts={self.count.casts} caught={self.count.catches} eats={self.count.eats}"
            )
            if result.status == "stopped" or self.rt.stopped:
                raise TaskStopped("手动停止")
            if result.status in ("stop", "network_failed"):
                raise PondAborted(self.count.stop_reason or "钓鱼已停止")
            if result.status == "network_recovered":
                self.equip()
                self.skip.clear()
            elif result.status == "caught":
                failures = 0
                self.remaining = max(0, self.remaining - 1)
            else:
                failures += 1
                if result.status == "retry_route":
                    self.skip.append(
                        (
                            fish.cx,
                            fish.cy,
                            lake.task_time.monotonic()
                            + lake.SKIP_ZONE_OUT_OF_RANGE_TTL_S,
                        )
                    )
                self.rt.sleep(0.19)
            handoff = result.status == "caught" and self.leave_after_catch(pond)
            if not handoff and (result.status != "caught" or not self.cached):
                self.route.top()
            reason = self.stop.check(self.count.catches)
            if reason:
                self.count.stop_reason = reason
                return True
            if result.status == "caught":
                if handoff:
                    break
                if self.per_visit and self.count.catches - initial >= self.per_visit:
                    break
        if self.rt.stopped:
            raise TaskStopped("手动停止")
        self.route.event(f"leave pond={pond} catches={self.count.catches - initial}")

    def start_session(self):
        self.equip()
        self.stop.start(self.task_id)
        self.stats.try_detect_account(self.rt, frame=self.route.capture())
        self.rt.log(
            f"{self.label}，{self.strategy.label_zh}，自动进食{'开' if self.auto_eat else '关'}。"
        )

    def run(self):
        completed = False
        try:
            self.route.food_watch = self.food_watch
            completed = self.run_session()
            return completed
        except TaskStopped:
            self.count.stop_reason = "手动停止"
            raise
        except Exception as exc:
            self.count.stop_reason = self.count.stop_reason or str(exc)
            raise
        finally:
            self.route.food_watch = None
            try:
                self.idle.close(self.adapter)
            finally:
                self.adapter.release()
            if self.rt.stopped:
                self.count.stop_reason = "手动停止"
            lake._finish_inland_tracker(
                self.rt, self.stats, self.count, self.harvest, interrupted=not completed
            )
            self.rt.log(
                f"{self.label}结束，共抛竿 {self.count.casts} 次，钓获 {self.count.catches} 条，进食 {self.count.eats} 次。{self.count.stop_reason}",
                after_stop=True,
            )

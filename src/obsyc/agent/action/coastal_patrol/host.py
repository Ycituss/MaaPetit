from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from obsyc.agent.coastal_pier_pose import CoastalPierLocalizer, PierPose, PierVoAnchor
    from obsyc.agent.coastal_vision import CoastalAdaptiveTracker, FishShadow
    from obsyc.agent.daily.runtime import Runtime
    from obsyc.agent.img_types import Frame
    from obsyc.agent.navigation.controller import ForegroundInput
    from obsyc.agent.navigation.smooth_turn import SmoothTurnConfig


class CoastalPatrolHost(Protocol):
    """State and callbacks used by the patrol routines bound to the fishing action."""

    _cached_player_name: str | None
    _last_turnaround_found_coast: bool
    _last_pier_bypass_mode: str
    _last_smooth_turn_net_yaw_dx: int

    def _is_reachable_fish(self, fish: FishShadow) -> bool: ...

    def _hold_keys_timed(
        self, adapter: ForegroundInput, key_names: tuple[str, ...], duration_s: float
    ) -> None: ...

    def _unwind_yaw(self, runtime: Runtime, yaw_dx: int) -> None: ...

    def _walk_guarded(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        key_names: tuple[str, ...],
        max_duration_s: float,
        *,
        ocean_side: str | None = ...,
        tracker: CoastalAdaptiveTracker,
        stop_on_ocean: bool = ...,
        stop_on_front_ocean: bool = ...,
        stop_on_shore_lane: bool = ...,
        stop_on_patrol_ocean: bool = ...,
        stop_on_pier: bool = ...,
        desired_offset_px: float = ...,
        stop_if_ocean_lost: bool = ...,
        min_ocean_ratio: float = ...,
        stall_confirm_ticks: int = ...,
        step_s: float = ...,
    ) -> str: ...

    def _scan_360_in_place(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        *,
        scan_sign: int,
        fallback_side: str,
        raised: bool,
        tracker: CoastalAdaptiveTracker,
    ) -> tuple[str | None, bool, Frame | None]: ...

    def _backoff_before_smooth_turn(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        duration_s: float,
        tracker: CoastalAdaptiveTracker,
    ) -> str: ...

    def _smooth_turn_around(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        old_ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker,
        close_to_rock: bool,
        label: str,
        config: SmoothTurnConfig,
    ) -> tuple[str, bool]: ...

    def _bypass_pier_with_pose(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        init_pose: PierPose,
        pier_loc: CoastalPierLocalizer,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker,
        init_vo_anchor: PierVoAnchor | None,
    ) -> str: ...

    def _return_seaward_after_bypass(
        self,
        runtime: Runtime,
        adapter: ForegroundInput,
        ocean_side: str,
        *,
        desired_offset_px: float,
        tracker: CoastalAdaptiveTracker,
        max_duration_s: float = ...,
    ) -> None: ...

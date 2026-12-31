"""Four-pond aiming via Obsyc's native beta.2 inland detectors."""

import time

from obsyc.agent.action import inland_lake_fishing as lake


def aim_options(session, frame):
    """Use the same per-cast detector choices as the inland fishing loop."""
    key = session.strategy.key
    if key == "adaptive_flick":
        return {
            "aim_scan_factory": lambda: lake._make_pond_aim_scan(
                session.segment, session.detect
            )
        }
    if key == "flick_cast" and not session.route.params.get("fast_aim", True):
        # Let the stock aim loop call session.detect on each frame.
        return {}

    def locked(seed_frame, seed_water):
        # The stock loop clears the seed on recast. Never carry a previous
        # observation over a pause, a camera change, or a focus transition.
        if (
            seed_frame is not frame
            or session.adapter.generation != session.observed_generation
            or time.monotonic() - session.confirmed_at > 0.17
        ):
            seed_frame = seed_water = None
        return lake._make_locked_aim_fish_detector(
            session.segment,
            seed_frame=seed_frame,
            seed_water_mask=seed_water,
            include_lead_water=key == "predictive_flick",
        )

    def deferred(seed_frame, seed_water):
        # The client creates the detector before pressing LMB. Its exclusion
        # mask costs a full-frame scan and usually expires during camera zoom.
        # Build on demand, dropping stale water via the original checks.
        detector = None

        def scan(img):
            nonlocal detector
            if detector is None:
                detector = locked(seed_frame, seed_water)
            return detector(img)

        return scan

    factory = deferred if getattr(session, "fixed_pond", False) else locked
    options = {"make_locked_aim_detector": factory}
    if session.observed_frame is frame and session.observed_water is not None:
        options.update(
            target_water_mask=session.observed_water, target_water_frame=frame
        )
    return options

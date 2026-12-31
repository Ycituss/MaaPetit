from __future__ import annotations

import json
from pathlib import Path
import socket
import tempfile
import unittest

from obsyc.agent import debug_hud


class DebugHudTelemetryTests(unittest.TestCase):
    def setUp(self) -> None:
        debug_hud._reset_endpoint_cache()

    def tearDown(self) -> None:
        debug_hud._reset_endpoint_cache()

    def test_inactive_when_endpoint_missing_is_silent_noop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(debug_hud.is_active(root))
            with debug_hud.debug_hud_scope("Obsyc_CoastalFishing", root=root):
                debug_hud.update_fishing(
                    mode="coastal",
                    phase="patrolling",
                    phase_label="海岸巡逻",
                    patrol={"ocean_ratio": 0.4, "stall_streak": 0},
                )
                self.assertFalse(debug_hud.emit_log("测试明细日志", detail=True, root=root))

    def test_udp_streams_merged_fishing_state_critical_transitions_and_logs(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(1.5)
        port = sock.getsockname()[1]

        def drain_packets() -> list[dict]:
            items: list[dict] = []
            sock.settimeout(0.2)
            while True:
                try:
                    raw, _ = sock.recvfrom(8192)
                except socket.timeout:
                    break
                items.append(json.loads(raw.decode("utf-8")))
            return items

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ep = debug_hud.endpoint_path(root)
                ep.parent.mkdir(parents=True, exist_ok=True)
                ep.write_text(
                    json.dumps({"host": "127.0.0.1", "port": port}),
                    encoding="utf-8",
                )
                self.assertTrue(debug_hud.is_active(root))

                with debug_hud.debug_hud_scope("Obsyc_CoastalFishing", root=root, task_id=42):
                    debug_hud.update_fishing(
                        mode="coastal",
                        phase="patrolling",
                        phase_label="海岸巡逻 · 寻找鱼影",
                        detail="海面 38%",
                        cast_no=3,
                        catches=2,
                        patrol={"ocean_ratio": 0.38, "stall_streak": 1, "recovery": "内陆轻绕"},
                        fish_shadow={"state": "searching", "cooldown_s": 0.0},
                    )
                    # Critical reel state transition bypasses throttle immediately
                    debug_hud.update_fishing(
                        phase="reeling",
                        phase_label="收线控线中",
                        detail="检测到红线 · 立即松手泄压 #1",
                        timer_label="收线超时",
                        elapsed_s=4.5,
                        timeout_s=45.0,
                        reel={
                            "line_state": "red_danger",
                            "lmb_down": False,
                            "red_pauses": 1,
                            "line_locked": True,
                        },
                    )
                    self.assertTrue(
                        debug_hud.emit_log("第 3 竿检测到红线松手", detail=True, root=root)
                    )
                    debug_hud.finish_scope("completed")

                packets = drain_packets()
                state_pkts = [p for p in packets if p.get("kind") == "state"]
                log_pkts = [p for p in packets if p.get("kind") == "log"]

                self.assertGreaterEqual(len(state_pkts), 3)
                self.assertTrue(all(p["task_id"] == 42 for p in state_pkts + log_pkts))
                self.assertGreaterEqual(state_pkts[-1]["elapsed_ms"], state_pkts[0]["elapsed_ms"])
                self.assertEqual(log_pkts[0]["node"], "Obsyc_CoastalFishing")
                self.assertFalse(log_pkts[0]["truncated"])
                reel_pkt = next(p for p in state_pkts if p.get("phase") == "reeling")
                self.assertEqual(reel_pkt["mode"], "coastal")
                self.assertEqual(reel_pkt["fishing"]["cast_no"], 3)
                self.assertEqual(reel_pkt["fishing"]["patrol"]["stall_streak"], 1)
                self.assertEqual(reel_pkt["fishing"]["reel"]["line_state"], "red_danger")
                self.assertFalse(reel_pkt["fishing"]["reel"]["lmb_down"])
                self.assertTrue(reel_pkt["fishing"]["reel"]["line_locked"])
                self.assertEqual(reel_pkt["timer"]["timeout_s"], 45.0)

                final_pkt = state_pkts[-1]
                self.assertFalse(final_pkt["running"])
                self.assertEqual(final_pkt["outcome"], "completed")

                self.assertEqual(len(log_pkts), 1)
                self.assertTrue(log_pkts[0]["detail"])
                self.assertIn("红线松手", log_pkts[0]["message"])
        finally:
            sock.close()

    def test_malformed_endpoint_is_safely_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = debug_hud.endpoint_path(root)
            ep.parent.mkdir(parents=True, exist_ok=True)
            ep.write_text("{bad json", encoding="utf-8")
            self.assertFalse(debug_hud.is_active(root))
            self.assertFalse(debug_hud.emit_log("ignored", root=root))


if __name__ == "__main__":
    unittest.main()

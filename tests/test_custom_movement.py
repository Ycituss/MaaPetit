import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

from obsyc.agent.action import custom_movement
from obsyc.agent.action.custom_movement import CustomMovementAction
from obsyc.agent.action.movement_steps import parse_movement_steps, run_movement_steps


class MovementStepsTests(TestCase):
    def test_parses_json_or_list_steps_in_order_and_skips_disabled(self):
        steps = [["forward", "1.25"], ["off", "bad"], ["wait", "0.01"],
                 ["left", 30], ["right", 2.5], ["backward", 0.8]]
        expected = (("forward", 1.25), ("wait", 0.01), ("left", 30.0),
                    ("right", 2.5), ("backward", 0.8))
        self.assertEqual(parse_movement_steps({"movements": json.dumps(steps)}), expected)
        self.assertEqual(parse_movement_steps({"movements": steps}), expected)

    def test_returns_default_steps_only_when_movements_key_is_absent(self):
        default = (("forward", 1.0),)
        self.assertEqual(parse_movement_steps({}, default_steps=default), default)
        self.assertEqual(parse_movement_steps({"movements": "[]"}, default_steps=default), ())

    def test_rejects_invalid_steps_and_durations(self):
        invalid = [
            {"movements": "{"},
            {"movements": None},
            {"movements": {}},
            {"movements": [{}]},
            {"movements": [["Esc", "1"]]},
            {"movements": [["forward"]]},
            {"movements": [["forward", "0.001"]]},
            {"movements": [["forward", "30.01"]]},
            {"movements": [["forward", "nan"]]},
            {"movements": [["forward", True]]},
            {"movements": [["wait", -1]]},
        ]
        for params in invalid:
            with self.subTest(params=params), self.assertRaises(ValueError):
                parse_movement_steps(params)


class CustomMovementActionTests(TestCase):
    def make_runtime(self):
        return SimpleNamespace(
            stopped=False,
            hold_key=Mock(return_value=True),
            sleep=Mock(),
            log=Mock(),
        )

    def test_replays_steps_in_order_and_logs_completion(self):
        runtime = self.make_runtime()
        events = Mock()
        events.attach_mock(runtime.hold_key, "hold_key")
        events.attach_mock(runtime.sleep, "sleep")
        steps = [["forward", "1.25"], ["off", "bad"], ["wait", "0.01"], ["left", 30]]
        argv = SimpleNamespace(custom_action_param=json.dumps({"movements": json.dumps(steps)}))
        with patch.object(custom_movement, "Runtime", return_value=runtime):
            action = CustomMovementAction()
            self.assertTrue(action.run.__wrapped__(action, None, argv))
        self.assertEqual(events.mock_calls, [
            call.hold_key("forward", 1.25), call.sleep(0.01), call.hold_key("left", 30.0),
        ])
        runtime.log.assert_called_once_with("自定义移动：已完成配置的移动操作。")

    def test_empty_steps_is_a_no_op_success(self):
        runtime = self.make_runtime()
        argv = SimpleNamespace(custom_action_param={})
        with patch.object(custom_movement, "Runtime", return_value=runtime):
            action = CustomMovementAction()
            self.assertTrue(action.run.__wrapped__(action, None, argv))
        runtime.hold_key.assert_not_called()
        runtime.sleep.assert_not_called()
        runtime.log.assert_called_once_with("自定义移动：未配置移动步骤，未执行任何操作。")

    def test_stops_immediately_on_failed_movement(self):
        runtime = self.make_runtime()
        runtime.hold_key.side_effect = [True, False]
        steps = [["forward", "1"], ["left", "2"], ["backward", "3"]]
        argv = SimpleNamespace(custom_action_param=json.dumps({"movements": json.dumps(steps)}))
        with patch.object(custom_movement, "Runtime", return_value=runtime):
            action = CustomMovementAction()
            self.assertFalse(action.run.__wrapped__(action, None, argv))
        self.assertEqual(runtime.hold_key.call_args_list, [call("forward", 1.0), call("left", 2.0)])
        self.assertEqual(runtime.log.call_args.args[0], "自定义移动：移动失败，停止任务。")

    def test_stop_during_wait_skips_remaining_steps(self):
        runtime = self.make_runtime()
        runtime.sleep.side_effect = lambda _: setattr(runtime, "stopped", True)
        steps = [["wait", "0.2"], ["left", "1"]]
        argv = SimpleNamespace(custom_action_param={"movements": json.dumps(steps)})
        with patch.object(custom_movement, "Runtime", return_value=runtime):
            action = CustomMovementAction()
            self.assertFalse(action.run.__wrapped__(action, None, argv))
        runtime.hold_key.assert_not_called()
        runtime.log.assert_not_called()

    def test_invalid_params_rejected_before_any_input(self):
        runtime = self.make_runtime()
        with patch.object(custom_movement, "Runtime", return_value=runtime):
            action = CustomMovementAction()
            for params in ({"movements": "invalid"}, {"movements": [["forward", "0"]]},
                           {"movements": [["Esc", "1"]]}, "{"):
                with self.subTest(params=params):
                    argv = SimpleNamespace(custom_action_param=params)
                    self.assertFalse(action.run.__wrapped__(action, None, argv))
        runtime.hold_key.assert_not_called()
        runtime.sleep.assert_not_called()
        self.assertEqual(runtime.log.call_count, 4)

    def test_run_movement_steps_respects_deadline(self):
        runtime = self.make_runtime()
        runtime.hold_key.side_effect = lambda *_args: False
        steps = parse_movement_steps({"movements": [["forward", "1"]]})
        self.assertFalse(run_movement_steps(runtime, steps))
        self.assertTrue(run_movement_steps(runtime, ()))

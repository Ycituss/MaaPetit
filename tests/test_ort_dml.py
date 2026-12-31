"""DirectML 可选开关的离线单测（不依赖真实显卡/DLL）。"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from weakref import WeakKeyDictionary

from obsyc.agent import ort_ctypes


class TestDmlGating(unittest.TestCase):
    def test_dml_disabled_by_default(self):
        with patch.dict(os.environ, {"OBSYC_ORT_DML": ""}):
            os.environ.pop("OBSYC_ORT_DML", None)
            self.assertFalse(ort_ctypes._dml_enabled())

    def test_dml_enabled_by_env(self):
        with patch.dict(os.environ, {"OBSYC_ORT_DML": "1"}):
            self.assertTrue(ort_ctypes._dml_enabled())

    def test_dml_explicit_disable(self):
        with patch.dict(os.environ, {"OBSYC_ORT_DML": "0"}):
            self.assertFalse(ort_ctypes._dml_enabled())

    def test_ui_switch_supplies_task_setting_and_env_can_override(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "options/Runtime.json").read_text(encoding="utf-8"))
        self.assertIn("DirectMLAcceleration", config["global_option"])
        self.assertIn("DirectMLAcceleration", config["setting"][0]["option"])
        option = config["option"]["DirectMLAcceleration"]
        self.assertEqual(option["default_case"], "No")
        from obsyc.agent import task_control

        carriers = json.loads((root / "resource/pipeline/runtime_options.json").read_text(encoding="utf-8"))
        self.assertFalse(carriers["Obsyc_DirectMLAcceleration"]["custom_action_param"]["enabled"])
        for case in option["cases"]:
            params = case["pipeline_override"]["Obsyc_DirectMLAcceleration"]["custom_action_param"]
            context = SimpleNamespace(get_node_data=lambda _name: {"action": {"param": {"custom_action_param": params}}})
            foreground = task_control.ForegroundSession(context)
            with patch.object(task_control, "active_session", return_value=foreground), patch.dict(os.environ, {"OBSYC_ORT_DML": ""}):
                self.assertEqual(ort_ctypes._dml_enabled(), case["name"] == "Yes")
                with patch.dict(os.environ, {"OBSYC_ORT_DML": "0"}):
                    self.assertFalse(ort_ctypes._dml_enabled())

    def test_switch_does_not_reuse_model_from_other_backend(self):
        from obsyc.agent import coastal_ai

        cpu = SimpleNamespace(ready=True)
        gpu = SimpleNamespace(ready=True)
        with patch.object(coastal_ai, "_FISH_DETECTORS", {}), patch.object(
            coastal_ai, "FishDetectorAI", side_effect=(cpu, gpu),
        ) as load, patch.object(coastal_ai, "_dml_enabled", side_effect=(False, True, False)):
            self.assertIs(coastal_ai.get_fish_detector(), cpu)
            self.assertIs(coastal_ai.get_fish_detector(), gpu)
            self.assertIs(coastal_ai.get_fish_detector(), cpu)
            self.assertEqual(load.call_count, 2)

    def test_pnp_identity_matches_host_and_never_persists_a_luid(self):
        desc = SimpleNamespace(AdapterLuid=123, VendorId=0x10de, DeviceId=0x1234, SubSysId=5)
        with patch.object(ctypes, "windll", create=True) as dll:
            query = dll.user32.DisplayConfigGetDeviceInfo
            query.return_value = 1
            self.assertIsNone(ort_ctypes._adapter_id(desc))
            query.return_value = 0
            self.assertIsNone(ort_ctypes._adapter_id(desc))

            def resolve(packet):
                packet._obj.path = "PCI#TEST"
                return 0

            query.side_effect = resolve
            self.assertEqual(ort_ctypes._adapter_id(desc),
                             "aff85b8472b8a0acf8e4e5571f5d4890091a73f30e8e34f23ce033fe7d946690")

    def test_failed_pnp_query_keeps_adapter_for_auto_selection_only(self):
        with patch.object(ctypes, "windll", create=True) as dll, patch.dict(os.environ, {"OBSYC_DML_DEVICE": ""}):
            dll.user32.DisplayConfigGetDeviceInfo.side_effect = OSError("PCI#PRIVATE")
            with self.assertLogs(ort_ctypes._LOG, level="DEBUG") as logs:
                identity = ort_ctypes._adapter_id(SimpleNamespace(AdapterLuid=123))
            self.assertIsNone(identity)
            self.assertNotIn("PCI#PRIVATE", " ".join(logs.output))
            adapters = [ort_ctypes._Adapter(2, "GPU", identity)]
            self.assertEqual(ort_ctypes._dml_device_candidates(adapters), [2])
            self.assertEqual(ort_ctypes._matching_indices(adapters, "selected"), [])

    def test_indirect_display_uses_display_driver_and_closes_handle(self):
        luid = (1 << 32) + 42
        driver = "GameViewer Virtual Display Adapter"
        with patch.object(ctypes, "windll", create=True) as dll:
            gdi = dll.gdi32

            def open_adapter(packet):
                self.assertEqual(packet._obj.luid[:], [42, 1])
                packet._obj.handle = 17
                return status

            def query(packet):
                request = packet._obj
                self.assertEqual(request.handle, 17)
                if request.type == 15:
                    self.assertEqual(request.size, ctypes.sizeof(ctypes.c_uint32))
                    ctypes.c_uint32.from_address(request.data).value = flags
                    return status
                self.assertEqual(request.type, 65)
                self.assertEqual(request.size, 4096 * ctypes.sizeof(ctypes.c_wchar))
                if isinstance(name_status, Exception):
                    raise name_status
                (ctypes.c_wchar * 4096).from_address(request.data).value = driver
                return name_status

            gdi.D3DKMTOpenAdapterFromLuid.side_effect = open_adapter
            gdi.D3DKMTQueryAdapterInfo.side_effect = query
            for flags, status, name_status, expected in [
                (0x342, 0, 0, driver),
                (0x342, 1, 1, driver),  # NT_SUCCESS includes informational statuses.
                (0x343, 0, 0, None),
                (0x231b, 0, 0, None),
                (0, 0, 0, None),
                (0x342, 0, -1, ""),
                (0x342, 0, OSError("unavailable"), ""),
                (0x342, 0, ctypes.ArgumentError(), ""),
            ]:
                with self.subTest(flags=flags, status=status, name_status=name_status):
                    gdi.D3DKMTCloseAdapter.reset_mock()
                    self.assertEqual(ort_ctypes._indirect_display_driver(luid), expected)
                    gdi.D3DKMTCloseAdapter.assert_called_once()
                    self.assertEqual(gdi.D3DKMTCloseAdapter.call_args.args[0]._obj.value, 17)

    def test_display_probe_failure_preserves_dxgi_fallback(self):
        with patch.object(ctypes, "windll", create=True) as dll:
            gdi = dll.gdi32
            gdi.D3DKMTOpenAdapterFromLuid.return_value = -1
            self.assertIsNone(ort_ctypes._indirect_display_driver(42))
            gdi.D3DKMTCloseAdapter.assert_not_called()

            gdi.D3DKMTOpenAdapterFromLuid.return_value = 0
            for failure in (-1, OSError(), ctypes.ArgumentError()):
                with self.subTest(failure=failure):
                    gdi.D3DKMTCloseAdapter.reset_mock()
                    gdi.D3DKMTQueryAdapterInfo.side_effect = [failure]
                    self.assertIsNone(ort_ctypes._indirect_display_driver(42))
                    gdi.D3DKMTCloseAdapter.assert_called_once()

    def test_multiple_indirect_displays_keep_dxgi_indices_and_explicit_selections(self):
        intel = "Intel(R) UHD Graphics"
        adapters = [
            ort_ctypes._Adapter(0, intel, "remote", indirect_display=True),
            ort_ctypes._Adapter(1, intel, "physical"),
            ort_ctypes._Adapter(3, intel, "second-remote", indirect_display=True),
            ort_ctypes._Adapter(4, intel, "second-physical"),
            ort_ctypes._Adapter(5, "Unknown", None),
        ]
        with patch.dict(os.environ, {"OBSYC_DML_DEVICE": ""}):
            self.assertEqual(ort_ctypes._dml_device_candidates(adapters), [1, 4, 5, 0, 3])
            self.assertEqual(ort_ctypes._dml_device_candidates(adapters[:1]), [0])
            self.assertEqual(ort_ctypes._dml_device_candidates([]), [0, 1, 2, 3])
        with patch.dict(os.environ, {"OBSYC_DML_DEVICE": "3"}):
            self.assertEqual(ort_ctypes._dml_device_candidates(adapters), [3, 1, 4, 5, 0])
            self.assertEqual(ort_ctypes._matching_indices(adapters, "remote"), [0])

    def test_device_candidates_respects_env(self):
        with patch.dict(os.environ, {"OBSYC_DML_DEVICE": "2"}):
            cands = ort_ctypes._dml_device_candidates()
        self.assertEqual(cands[0], 2)

    def test_device_candidates_excludes_software_fallback_when_dxgi_succeeds(self):
        with (
            patch.dict(os.environ, {"OBSYC_DML_DEVICE": ""}),
            patch.object(ort_ctypes, "_dxgi_hardware_adapters", return_value=[ort_ctypes._Adapter(0, "GPU", "a")]),
        ):
            os.environ.pop("OBSYC_DML_DEVICE", None)
            self.assertEqual(ort_ctypes._dml_device_candidates(), [0])

    def test_append_dml_dxgi_fatal_sets_dml_fatal(self):
        fake_rt = Mock()
        fake_rt._lib = SimpleNamespace(
            _name="",
            OrtSessionOptionsAppendExecutionProvider_DML=Mock(return_value=123),
        )
        fake_rt.check_status.side_effect = ort_ctypes.OrtCtypesError("DXGI_ERROR_DEVICE_REMOVED")
        with (
            patch.object(ort_ctypes, "_DML_FATAL", {"reason": None}),
            patch.object(ort_ctypes, "os", SimpleNamespace(name="nt")),
        ):
            ok = ort_ctypes._append_dml(fake_rt, ctypes.c_void_p(1), 0)
            self.assertFalse(ok)
            self.assertTrue(ort_ctypes._DML_FATAL["reason"])
            # Subsequent call must short-circuit without invoking the C symbol again.
            self.assertFalse(ort_ctypes._append_dml(fake_rt, ctypes.c_void_p(1), 1))
            fake_rt._lib.OrtSessionOptionsAppendExecutionProvider_DML.assert_called_once()


class TestDmlRuntimeFallback(unittest.TestCase):
    def setUp(self):
        self.rt = Mock(version="1.19.2")
        self.handles = []

        def create(_env, buf, size, _opts, out):
            self.assertEqual(ctypes.string_at(buf, size), b"model")
            self.handles.append(len(self.handles) + 1)
            out._obj.value = self.handles[-1]

        def count(_session, out):
            out._obj.value = 1

        self.rt.CreateSessionFromArray.side_effect = create
        self.rt.SessionGetInputCount.side_effect = count
        self.rt.SessionGetOutputCount.side_effect = count
        self.enterContext(patch.object(ort_ctypes, "_BACKEND_LOGGED", set()))
        self.enterContext(patch.object(ort_ctypes, "_ACTIVE_BACKENDS", WeakKeyDictionary()))
        self.enterContext(patch.object(ort_ctypes, "_DML_FATAL", {"reason": None}))
        self.enterContext(patch.object(ort_ctypes, "_dml_enabled", return_value=True))
        self.adapters = self.enterContext(patch.object(ort_ctypes, "_dxgi_hardware_adapters", return_value=[
            ort_ctypes._Adapter(0, "Twin", "other"), ort_ctypes._Adapter(2, "Twin", "selected"),
        ]))
        self.enterContext(patch.object(ort_ctypes, "_dml_device_candidates", return_value=[0]))
        self.append_dml = self.enterContext(patch.object(ort_ctypes, "_append_dml", return_value=True))
        self.enterContext(patch.object(ort_ctypes.OrtCtypesSession, "_query_io_name", return_value=b"io"))
        self.hung = ort_ctypes.OrtCtypesError("ORT status 6: DmlFusedNode_0_0 failed, 887A0006")

    def session(self, **kwargs):
        session = ort_ctypes.OrtCtypesSession(self.rt, b"model", intra_op_threads=3, **kwargs)
        self.addCleanup(session.close)
        return session

    def manual_task(self):
        from obsyc.agent import task_control

        params = {"enabled": True, "device": "selected"}
        context = SimpleNamespace(get_node_data=lambda _: {"action": {"param": {"custom_action_param": params}}})
        task = task_control.ForegroundSession(context)
        self.enterContext(patch.object(task_control, "active_session", return_value=task))
        return task

    def test_manual_tracks_identity_not_name_index_or_env_and_logs_device(self):
        self.manual_task()
        with patch.dict(os.environ, {"OBSYC_DML_DEVICE": "0"}), self.assertLogs(ort_ctypes._LOG) as logs:
            session = self.session(model_id="fish")
        self.assertEqual(session.backend_device, "dml:2")
        self.assertIn("fish · 手动指定 · 当前设备：DirectML GPU 2 - Twin", " ".join(logs.output))
        self.assertEqual(self.append_dml.call_args.args[-1], 2)
        self.adapters.return_value = [ort_ctypes._Adapter(1, "Twin", "selected")]
        self.assertEqual(self.session().backend_device, "dml:1")

    def test_manual_indirect_display_is_identified_in_logs_even_without_driver_name(self):
        self.manual_task()
        intel = "Intel(R) UHD Graphics"
        self.adapters.return_value = [
            ort_ctypes._Adapter(1, intel, "physical"),
            ort_ctypes._Adapter(3, intel, "selected", indirect_display=True),
        ]
        with self.assertLogs(ort_ctypes._LOG) as logs:
            self.assertEqual(self.session().backend_device, "dml:3")
        self.assertIn(f"DirectML GPU 3 - 虚拟/间接显示 · {intel}", " ".join(logs.output))

    def test_missing_or_ambiguous_manual_device_never_probes_another_gpu(self):
        for devices in ([], [ort_ctypes._Adapter(2, "Twin", "other")],
                        [ort_ctypes._Adapter(i, "Twin", "selected") for i in (0, 1)]):
            with self.subTest(devices=devices):
                self.manual_task()
                self.adapters.return_value = devices
                self.assertEqual(self.session().backend_device, "cpu")
                self.assertEqual(self.session().backend_device, "cpu")
                self.append_dml.assert_not_called()
        self.assertEqual(self.adapters.call_count, 3)

    def test_manual_initialization_failure_is_suppressed_only_for_this_task(self):
        from obsyc.agent import coastal_ai

        self.manual_task()
        self.append_dml.side_effect = [False, True]
        cache = {}
        first = coastal_ai._get_model(cache, self.session)
        self.assertEqual(first.backend_device, "cpu")
        self.assertIs(coastal_ai._get_model(cache, self.session), first)
        self.assertEqual(self.session().backend_device, "cpu")
        self.append_dml.assert_called_once()
        self.manual_task()
        self.assertEqual(coastal_ai._get_model(cache, self.session).backend_device, "dml:2")
        self.assertEqual(len(cache), 1)
        self.assertEqual(ort_ctypes.current_ort_provider(), "dml")

    def test_manual_avoids_reprobe_even_if_cpu_session_also_fails(self):
        self.manual_task()
        self.append_dml.return_value = False
        with patch.object(self.rt, "CreateSessionFromArray", side_effect=ort_ctypes.OrtCtypesError("CPU failed")):
            with self.assertRaisesRegex(ort_ctypes.OrtCtypesError, "CPU failed"):
                self.session()
        self.assertEqual(self.session().backend_device, "cpu")
        self.adapters.assert_called_once()
        self.append_dml.assert_called_once()

    def test_auto_does_not_log_stale_adapter_name_after_reorder(self):
        self.adapters.side_effect = [self.adapters.return_value, [ort_ctypes._Adapter(0, "New", "new")]]
        with self.assertLogs(ort_ctypes._LOG) as logs:
            self.assertEqual(self.session().backend_device, "dml:0")
        self.assertIn("无法确认 GPU 0", " ".join(logs.output))
        self.assertNotIn("Twin", " ".join(logs.output))

    def test_coreml_log_is_independent_of_dml_and_deduplicated(self):
        with patch.object(ort_ctypes, "_dml_enabled", return_value=False), self.assertLogs(ort_ctypes._LOG, "INFO") as logs:
            for _ in range(2):
                self.assertEqual(self.session(use_coreml=True).backend_device, "coreml")
        self.assertEqual(" ".join(logs.output).count("CoreML 推理已启用"), 1)
        self.adapters.assert_not_called()

    def test_manual_skips_dxgi_after_process_fatal_and_keeps_ort_cpu(self):
        self.manual_task()
        ort_ctypes._DML_FATAL["reason"] = "symbol"
        with self.assertLogs(ort_ctypes._LOG) as logs:
            for model in ("fish", "ocr/rec"):
                session = self.session(model_id=model)
                self.assertEqual(session.execution_provider, "CPUExecutionProvider")
                self.assertTrue(session.ready)
        self.assertIn("ocr/rec · 手动指定 · 当前设备：CPU", " ".join(logs.output))
        self.adapters.assert_not_called()
        self.append_dml.assert_not_called()

    def test_manual_rejects_reordered_adapter_during_provider_binding(self):
        self.manual_task()
        self.adapters.side_effect = [self.adapters.return_value, [ort_ctypes._Adapter(2, "Twin", "other")]]
        session = self.session()
        self.assertEqual(session.backend_device, "cpu")
        self.append_dml.assert_called_once()
        self.rt.CreateSessionFromArray.assert_called_once()  # only CPU, no GPU warmup
        self.assertEqual(self.session().backend_device, "cpu")
        self.assertEqual(self.adapters.call_count, 2)

    def test_manual_suppresses_followup_probes_after_warmup_or_runtime_error(self):
        error = ort_ctypes.OrtCtypesError("DmlFusedNode_0_0 unsupported attribute")
        for warmup in (True, False):
            self.manual_task()
            self.append_dml.reset_mock()
            if warmup:
                with patch.object(ort_ctypes.OrtCtypesSession, "_run_impl", side_effect=error):
                    session = self.session(warmup_shape=(1, 3, 4, 4))
            else:
                session = self.session()
                session._run_impl = Mock(side_effect=[error, 1])
                self.assertEqual(session.run([1], record=False), 1)
            self.assertFalse(ort_ctypes._dml_is_fatal())
            self.assertEqual(session.backend_device, "cpu")
            self.assertEqual(self.session().backend_device, "cpu")
            self.append_dml.assert_called_once()

    def test_cv_fallback_logs_actual_use_once_and_does_not_leak_to_other_actions(self):
        from obsyc.agent.coastal_ai import _Cv2ModelNet

        self.manual_task()
        model = _Cv2ModelNet("fish", Mock())
        with ort_ctypes.ort_provider_scope(), self.assertLogs(ort_ctypes._LOG) as logs:
            model.run([1])
            model.run([2])
            self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")
        self.assertEqual(" ".join(logs.output).count("OpenCV DNN / CPU"), 1)
        with ort_ctypes.ort_provider_scope():
            self.assertEqual(ort_ctypes.current_ort_provider(), "dml_requested")

    def test_late_failure_retries_same_frame_and_stays_on_cpu(self):
        session = self.session()
        session._run_impl = Mock(side_effect=[1, self.hung, 2, 3])
        attempts = []

        def record(_model, backend, fn, *, cold):
            attempts.append((backend, cold))
            return fn()

        frame = object()
        with patch.object(ort_ctypes, "run_with_metrics", record):
            self.assertEqual(session.run(object()), 1)
            with self.assertLogs(ort_ctypes._LOG, "WARNING"):
                self.assertEqual(session.run(frame), 2)
            self.assertEqual(session.run(object()), 3)
        self.assertEqual(attempts, [("ort:dml:0", True), ("ort:dml:0", False), ("ort:cpu", True), ("ort:cpu", False)])
        for call in session._run_impl.call_args_list[1:3]:
            self.assertIs(call.args[0], frame)
        self.assertEqual(session.execution_provider, "CPUExecutionProvider")
        self.assertIsNone(session._fallback_model)
        self.append_dml.assert_called_once()
        self.assertEqual(self.rt.SetIntraOpNumThreads.call_args.args[1], 3)
        session.close()
        session.close()
        self.assertEqual([c.args[0].value for c in self.rt.ReleaseSession.call_args_list], [1, 2])

    def test_cpu_error_is_propagated_without_another_retry(self):
        session = self.session()
        failure = ort_ctypes.OrtCtypesError("CPU failed")
        session._run_impl = Mock(side_effect=[self.hung, failure])
        with self.assertRaises(ort_ctypes.OrtCtypesError) as raised:
            session.run(object(), record=False)
        self.assertIs(raised.exception, failure)
        self.assertIs(raised.exception.__context__, self.hung)
        self.assertEqual(session._run_impl.call_count, 2)

    def test_failed_cpu_rebuild_does_not_reuse_released_session(self):
        session = self.session()
        self.rt.CreateSessionFromArray.side_effect = ort_ctypes.OrtCtypesError("CPU unavailable")
        with patch.object(session, "_run_impl", side_effect=self.hung):
            with self.assertRaisesRegex(ort_ctypes.OrtCtypesError, "CPU unavailable"):
                session.run(object(), record=False)
        self.assertTrue(session._closed)
        self.assertIsNone(session._session)
        self.assertEqual(session.backend_device, "closed")
        self.assertFalse(session.execution_provider)
        with self.assertRaisesRegex(ort_ctypes.OrtCtypesError, "closed"):
            session.run([1], record=False)
        session.close()
        self.rt.ReleaseSession.assert_called_once()

    def test_cache_replaces_failed_rebuild_only_on_next_lookup(self):
        from obsyc.agent import coastal_ai

        failed = self.session()
        replacement = self.session()
        with (
            patch.object(coastal_ai, "_COASTAL_SEGMENTERS", {}),
            patch.object(coastal_ai, "_dml_enabled", return_value=True),
            patch.object(coastal_ai, "_load_onnx_net", side_effect=[failed, replacement]) as load,
        ):
            old = coastal_ai.get_coastal_segmenter()
            self.assertTrue(old.ready)
            with (
                patch.object(failed, "_run_impl", side_effect=self.hung),
                patch.object(failed, "_create_session", side_effect=ort_ctypes.OrtCtypesError("CPU unavailable")),
                self.assertRaisesRegex(ort_ctypes.OrtCtypesError, "CPU unavailable"),
            ):
                failed.run([1], record=False)
            self.assertFalse(old.ready)
            self.assertEqual(old.backend, "none")
            load.assert_called_once()
            fresh = coastal_ai.get_coastal_segmenter()
            self.assertIsNot(fresh, old)
            self.assertTrue(fresh.ready)
            self.assertIs(coastal_ai.get_coastal_segmenter(), fresh)
            self.assertEqual(load.call_count, 2)

    def test_cache_preserves_successful_fallback_and_missing_model(self):
        from obsyc.agent import coastal_ai

        session = self.session()
        session._run_impl = Mock(side_effect=[self.hung, 1])
        with (
            patch.object(coastal_ai, "_FISH_DETECTORS", {}),
            patch.object(coastal_ai, "_dml_enabled", return_value=True) as enabled,
            patch.object(coastal_ai, "_load_onnx_net", side_effect=[session, None]) as load,
        ):
            original = coastal_ai.get_fish_detector()
            self.assertEqual(session.run([1], record=False), 1)
            self.assertIs(coastal_ai.get_fish_detector(), original)
            enabled.return_value = False
            self.assertIsNone(coastal_ai.get_fish_detector())
            self.assertIsNone(coastal_ai.get_fish_detector())
            self.assertEqual(load.call_count, 2)

    def test_other_segmenters_reload_closed_sessions_and_keep_settings_separate(self):
        from obsyc.agent import coastal_ai, inland_ai
        from obsyc.agent.tree_chopping import tile_ai as chop_tile_ai, viewgen_ai as chop_viewgen_ai

        for module, cache, getter, empty in (
            (chop_tile_ai, "_chop_tile_seg_singletons", chop_tile_ai.get_chop_tile_segmenter, {}),
            (chop_viewgen_ai, "_viewgen_singletons", chop_viewgen_ai.get_chop_viewgen_segmenter, {}),
            (inland_ai, "_inland_seg_singletons", inland_ai.get_inland_segmenter,
             {key: {} for key in inland_ai.INLAND_LINE_MODEL_KEYS}),
        ):
            with (
                self.subTest(module=module.__name__),
                patch.object(module, cache, empty),
                patch.object(module, "_load_onnx_net", side_effect=lambda *a, **kw: self.session()) as load,
                patch.object(coastal_ai, "_dml_enabled", return_value=True) as enabled,
            ):
                original = getter()
                original._net.close()
                self.assertFalse(original.ready)
                replacement = getter()
                self.assertTrue(replacement.ready)
                self.assertIsNot(original, replacement)
                enabled.return_value = False
                self.assertIsNot(getter(), replacement)
                enabled.return_value = True
                self.assertIs(getter(), replacement)
                self.assertEqual(load.call_count, 3)

    def test_task_provider_ignores_idle_models_and_tracks_fallback(self):
        idle_gpu = self.session()
        gpu = self.session()
        gpu._run_impl = Mock(side_effect=[1, self.hung, 2])
        with patch.object(ort_ctypes, "_dml_enabled", return_value=False):
            cpu = self.session()
            cpu._run_impl = Mock(return_value=3)
            self.assertEqual(ort_ctypes.current_ort_provider(), "cpu")
        with ort_ctypes.ort_provider_scope():
            self.assertEqual(ort_ctypes.current_ort_provider(), "dml_requested")
            gpu.run([1], record=False)
            self.assertEqual(ort_ctypes.current_ort_provider(), "dml")
            gpu.run([2], record=False)
            self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")
            with ort_ctypes.ort_provider_scope():
                cpu.run([3], record=False)
                self.assertEqual(ort_ctypes.current_ort_provider(), "cpu")
            self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")
        self.assertTrue(idle_gpu.ready)
        self.assertEqual(ort_ctypes.current_ort_provider(), "dml")

    def test_unrelated_error_does_not_replace_dml_session(self):
        session = self.session()
        session._run_impl = Mock(side_effect=ort_ctypes.OrtCtypesError("ORT status 2: invalid dimensions"))
        with self.assertRaisesRegex(ort_ctypes.OrtCtypesError, "invalid dimensions"):
            session.run(object(), record=False)
        self.assertEqual(session.backend_device, "dml:0")
        self.rt.ReleaseSession.assert_not_called()

    def test_warmup_failure_still_rebuilds_once(self):
        with patch.object(ort_ctypes.OrtCtypesSession, "_run_impl", side_effect=self.hung) as run:
            session = self.session(warmup_shape=(1, 3, 4, 4))
        run.assert_called_once()
        self.assertEqual(session.backend_device, "cpu")
        self.assertTrue(session._cold.consume())
        self.assertEqual(self.handles, [1, 2])
        self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")

    def test_fallback_is_local_and_summary_tracks_remaining_gpu_model(self):
        first, second = self.session(), self.session()
        first._run_impl = Mock(side_effect=[self.hung, 1])
        self.assertEqual(first.run([1], record=False), 1)
        self.assertEqual(second.backend_device, "dml:0")
        self.assertEqual(second._session.value, 2)
        self.assertEqual(ort_ctypes.current_ort_provider(), "dml")
        second.close()
        self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")
        with self.assertRaisesRegex(ort_ctypes.OrtCtypesError, "closed"):
            second.run([2], record=False)
        self.rt.Run.assert_not_called()

    def test_native_run_releases_failed_input_before_retry_on_new_handle(self):
        session = self.session()
        events = []

        def create_input(*args):
            args[-1]._obj.value = 100 + session._session.value

        def run(handle, *_args):
            events.append(("run", handle.value))
            return 963 if handle.value == 1 else 964

        def check_status(status):
            # Only Run returns a non-null status in this fake runtime.
            if isinstance(status, int):
                ort_ctypes._OrtRuntime.check_status(self.rt, status)

        self.rt.check_status.side_effect = check_status
        self.rt.CreateTensorWithDataAsOrtValue.side_effect = create_input
        self.rt.Run.side_effect = run
        self.rt.GetErrorCode.return_value = 6
        self.rt.GetErrorMessage.side_effect = [b"DmlFusedNode_0_0 887A0006", b"CPU failed"]
        self.rt.ReleaseStatus.side_effect = lambda h: events.append(("status", h.value))
        self.rt.ReleaseValue.side_effect = lambda h: events.append(("input", h.value))
        self.rt.ReleaseSession.side_effect = lambda h: events.append(("session", h.value))
        with self.assertRaisesRegex(ort_ctypes.OrtCtypesError, "CPU failed"):
            session.run([1], record=False)
        session.close()
        self.assertEqual(events, [
            ("run", 1), ("status", 963), ("input", 101), ("session", 1),
            ("run", 2), ("status", 964), ("input", 102), ("session", 2),
        ])

    def test_device_error_markers_and_cpu_guard(self):
        for marker in ("887A0005", "0x887A0006", "887a0007", "DXGI_ERROR_DEVICE_REMOVED", "DmlFusedNode_0_0"):
            with self.subTest(marker=marker):
                self.assertTrue(ort_ctypes._is_dml_failure(ort_ctypes.OrtCtypesError(marker)))
        with patch.object(ort_ctypes, "_dml_enabled", return_value=False):
            cpu = self.session()
        cpu._run_impl = Mock(side_effect=self.hung)
        with self.assertRaises(ort_ctypes.OrtCtypesError):
            cpu.run([1], record=False)
        cpu._run_impl.assert_called_once()
        self.rt.ReleaseSession.assert_not_called()

    def test_close_during_fallback_waits_for_retry(self):
        session = self.session()
        retry_started = threading.Event()
        closing = threading.Event()

        def infer(frame):
            if session.backend_device == "dml:0":
                raise self.hung
            retry_started.set()
            self.assertTrue(closing.wait(timeout=5))
            self.assertEqual(session._session.value, 2)
            return frame

        def close():
            self.assertTrue(retry_started.wait(timeout=5))
            closing.set()
            session.close()

        session._run_impl = infer
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = pool.submit(session.run, 1, record=False)
            pool.submit(close).result(timeout=10)
            self.assertEqual(result.result(), 1)
        self.assertTrue(session._closed)
        self.assertEqual([c.args[0].value for c in self.rt.ReleaseSession.call_args_list], [1, 2])

    def test_concurrent_callers_share_one_replacement(self):
        session = self.session()
        barrier = threading.Barrier(2, timeout=5)

        def infer(frame):
            if session.backend_device == "dml:0":
                raise self.hung
            return frame

        def run(frame):
            barrier.wait()
            return session.run(frame, record=False)

        session._run_impl = infer
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(run, [1, 2])), [1, 2])
        self.assertEqual(self.handles, [1, 2])
        self.rt.ReleaseSession.assert_called_once()

    def test_runtime_dxgi_fatal_sets_dml_fatal_and_skips_gpu_for_new_sessions(self):
        session = self.session()
        session._run_impl = Mock(side_effect=[self.hung, 42])
        self.assertEqual(session.run([1], record=False), 42)
        self.assertTrue(ort_ctypes._DML_FATAL["reason"])
        self.assertEqual(session.backend_device, "cpu")
        self.append_dml.assert_called_once()

        # Subsequent sessions created with DirectML enabled must go straight to CPU.
        with patch.object(ort_ctypes, "_dml_device_candidates", side_effect=AssertionError("should not probe DXGI")):
            subsequent = self.session()
        self.assertEqual(subsequent.backend_device, "cpu")
        self.assertEqual(subsequent.execution_provider, "CPUExecutionProvider")
        self.append_dml.assert_called_once()
        self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")
        with ort_ctypes.ort_provider_scope():
            self.assertEqual(ort_ctypes.current_ort_provider(), "dml_fallback_cpu")

    def test_create_session_dxgi_fatal_short_circuits_remaining_dml_devices(self):
        attempts = []

        def create(_env, _buf, _size, _opts, out):
            attempts.append(len(attempts))
            if len(attempts) == 1:
                raise ort_ctypes.OrtCtypesError("ORT status 6: DXGI_ERROR_DEVICE_REMOVED (0x887A0005)")
            self.handles.append(len(self.handles) + 1)
            out._obj.value = self.handles[-1]

        self.rt.CreateSessionFromArray.side_effect = create
        with patch.object(ort_ctypes, "_dml_device_candidates", return_value=[0, 1]):
            session = self.session()
        self.assertEqual(session.backend_device, "cpu")
        self.assertTrue(ort_ctypes._DML_FATAL["reason"])
        # Device 0 tripped _DML_FATAL so device 1 was skipped before calling _append_dml again.
        self.append_dml.assert_called_once()

    def test_warmup_dxgi_fatal_sets_dml_fatal_for_subsequent_sessions(self):
        reset_err = ort_ctypes.OrtCtypesError("ORT status 6: DXGI_ERROR_DEVICE_RESET (0x887A0007)")
        with patch.object(ort_ctypes.OrtCtypesSession, "_run_impl", side_effect=reset_err):
            session = self.session(warmup_shape=(1, 3, 4, 4))
        self.assertEqual(session.backend_device, "cpu")
        self.assertTrue(ort_ctypes._DML_FATAL["reason"])
        self.append_dml.assert_called_once()

        subsequent = self.session()
        self.assertEqual(subsequent.backend_device, "cpu")
        self.append_dml.assert_called_once()

    def test_non_fatal_dml_op_error_falls_back_locally_without_setting_dml_fatal(self):
        op_err = ort_ctypes.OrtCtypesError("ORT status 6: DmlFusedNode_0_0 unsupported attribute")
        session = self.session()
        session._run_impl = Mock(side_effect=[op_err, 7])
        self.assertEqual(session.run([1], record=False), 7)
        self.assertEqual(session.backend_device, "cpu")
        self.assertIsNone(ort_ctypes._DML_FATAL["reason"])

        second = self.session()
        self.assertEqual(second.backend_device, "dml:0")
        self.assertEqual(self.append_dml.call_count, 2)

    def test_current_ort_provider_reports_coreml_in_and_out_of_scope(self):
        self.rt.AppendExecutionProvider_CoreML = Mock(return_value=0)
        with patch.object(ort_ctypes, "_dml_enabled", return_value=False):
            session = self.session(use_coreml=True)
            session._run_impl = Mock(return_value=1)
            self.assertEqual(session.backend_device, "coreml")
            self.assertEqual(session.execution_provider, "CoreMLExecutionProvider")
            self.assertEqual(ort_ctypes.current_ort_provider(), "coreml")
            with ort_ctypes.ort_provider_scope():
                self.assertEqual(ort_ctypes.current_ort_provider(), "cpu_default")
                self.assertEqual(session.run([1], record=False), 1)
                self.assertEqual(ort_ctypes.current_ort_provider(), "coreml")
            session.close()
            self.assertEqual(ort_ctypes.current_ort_provider(), "cpu_default")


if __name__ == "__main__":
    unittest.main()

class TestOrtPublicDeviceLabel(unittest.TestCase):
    def test_cpu_fallback_does_not_keep_stale_directml_label(self):
        session = object.__new__(ort_ctypes.OrtCtypesSession)
        session.backend_device = "cpu"
        session._device_label = "DirectML GPU 0 - Test GPU"
        self.assertEqual(session.device_label, "CPU")

        session.backend_device = "dml:1"
        session._device_label = "DirectML GPU 1 - Test GPU"
        self.assertEqual(session.device_label, "DirectML GPU 1 - Test GPU")

    def test_find_onnxruntime_dll_accepts_explicit_root(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obsycfw = root / "obsycfw"
            obsycfw.mkdir()
            name = ort_ctypes._onnxruntime_library_names()[0]
            dll = obsycfw / name
            dll.write_bytes(b"placeholder")
            with patch.dict(os.environ, {"OBSYCFW_BINARY_PATH": ""}):
                self.assertEqual(ort_ctypes.find_onnxruntime_dll(root=root), dll)

class TestEnvManualDeviceSelection(unittest.TestCase):
    def test_env_device_id_uses_manual_identity_matching(self):
        from obsyc.agent import task_control

        with (
            patch.object(task_control, "active_session", return_value=None),
            patch.object(ort_ctypes, "_ENV_MANUAL_DEVICES", {}),
            patch.dict(os.environ, {"OBSYC_DML_DEVICE_ID": "gpu-id-xyz"}),
        ):
            first = ort_ctypes.dml_cache_key(True)
            second = ort_ctypes.dml_cache_key(True)
            self.assertIsInstance(first, ort_ctypes.ManualDevice)
            self.assertEqual(first.id, "gpu-id-xyz")
            self.assertIs(first, second)
            adapters = [ort_ctypes._Adapter(0, "iGPU", "other"), ort_ctypes._Adapter(1, "dGPU", "gpu-id-xyz")]
            self.assertEqual(ort_ctypes._matching_indices(adapters, first.id), [1])

    def test_task_manual_device_takes_precedence_over_env(self):
        from obsyc.agent import task_control

        task_device = ort_ctypes.ManualDevice("task-gpu")
        task = SimpleNamespace(directml_device=task_device)
        with (
            patch.object(task_control, "active_session", return_value=task),
            patch.dict(os.environ, {"OBSYC_DML_DEVICE_ID": "env-gpu"}),
        ):
            self.assertIs(ort_ctypes.dml_cache_key(True), task_device)

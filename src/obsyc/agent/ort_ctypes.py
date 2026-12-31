"""Minimal zero-dependency ctypes wrapper around ObsycFramework's bundled ONNX Runtime.

Reuses the ONNX Runtime shared library already shipped by ObsycFramework
(`onnxruntime_obs.dll` on Windows, `libonnxruntime.so.1` or
`libonnxruntime_obs.so` on Linux, dylibs on macOS) so pure-CPU ONNX inference
(`fish_det.onnx`, `coastal_seg.onnx`) runs natively on ORT CPU without adding
the `onnxruntime` Python wheel or bloating the package.

Every C object allocated via the ONNX Runtime C API (`OrtSessionOptions`,
`OrtSession`, `OrtValue`, `OrtTensorTypeAndShapeInfo`, allocator-owned names,
`OrtStatus`) is deterministically released on both success and error paths.
Callers can safely fall back to `cv2.dnn` whenever the library is absent or
fails initialization.
"""
from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
from dataclasses import dataclass
import hashlib
import importlib.util
import logging
import os
from pathlib import Path
import sys
import threading
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
from obsyc.agent.img_types import F32Array, Frame
from obsyc.agent.model_metrics import ColdOnce, run_with_metrics


_LOG = logging.getLogger(__name__)

# ONNX Runtime C API enum constants (ABI-stable across ORT 1.10+ / API v10..v19+).
_ORT_LOGGING_LEVEL_ERROR = 3
_ORT_SEQUENTIAL = 0
_ORT_ENABLE_ALL = 99
_ORT_ARENA_ALLOCATOR = 1
_ORT_MEM_TYPE_DEFAULT = 0
_ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1

# Exact 0-based function-pointer slot indices in `struct OrtApi` (verified against
# official microsoft/onnxruntime v1.19.2 `include/onnxruntime/core/session/onnxruntime_c_api.h`;
# OrtApi is strictly append-only across ORT API versions).
_SLOT_GET_ERROR_CODE = 1
_SLOT_GET_ERROR_MESSAGE = 2
_SLOT_CREATE_ENV = 3
_SLOT_CREATE_SESSION_FROM_ARRAY = 8
_SLOT_RUN = 9
_SLOT_CREATE_SESSION_OPTIONS = 10
_SLOT_SET_SESSION_EXECUTION_MODE = 13
_SLOT_DISABLE_MEM_PATTERN = 17
_SLOT_SET_SESSION_GRAPH_OPT_LEVEL = 23
_SLOT_SET_INTRA_OP_NUM_THREADS = 24
_SLOT_SET_INTER_OP_NUM_THREADS = 25
_SLOT_SESSION_GET_INPUT_COUNT = 30
_SLOT_SESSION_GET_OUTPUT_COUNT = 31
_SLOT_SESSION_GET_INPUT_NAME = 36
_SLOT_SESSION_GET_OUTPUT_NAME = 37
_SLOT_CREATE_TENSOR_WITH_DATA = 49
_SLOT_GET_TENSOR_MUTABLE_DATA = 51
_SLOT_GET_TENSOR_ELEMENT_TYPE = 60
_SLOT_GET_DIMENSIONS_COUNT = 61
_SLOT_GET_DIMENSIONS = 62
_SLOT_GET_TENSOR_TYPE_AND_SHAPE = 65
_SLOT_CREATE_CPU_MEMORY_INFO = 69
_SLOT_ALLOCATOR_FREE = 76
_SLOT_GET_ALLOCATOR_WITH_DEFAULT_OPTIONS = 78
_SLOT_RELEASE_ENV = 92
_SLOT_RELEASE_STATUS = 93
_SLOT_RELEASE_MEMORY_INFO = 94
_SLOT_RELEASE_SESSION = 95
_SLOT_RELEASE_VALUE = 96
_SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO = 99
_SLOT_RELEASE_SESSION_OPTIONS = 100
_SLOT_ADD_SESSION_CONFIG_ENTRY = 130

_API_VERSIONS_TO_TRY = (17, 14, 10)
_FUNCTYPE = ctypes.WINFUNCTYPE if os.name == "nt" else ctypes.CFUNCTYPE


class OrtCtypesError(RuntimeError):
    """Raised when an ONNX Runtime C API call returns a non-NULL OrtStatus."""


def _onnxruntime_library_names() -> tuple[str, ...]:
    """Return platform-specific ONNX Runtime shared-library filenames."""
    if os.name == "nt":
        return ("onnxruntime_obs.dll",)
    if sys.platform == "darwin":
        return ("libonnxruntime_obs.dylib", "libonnxruntime.dylib")
    # ObsycFramework 5.14.2 Linux 包实际附带 libonnxruntime.so.1（导出 VERS_1.19.2）。
    return ("libonnxruntime_obs.so", "libonnxruntime.so.1", "libonnxruntime.so")


def find_onnxruntime_dll(
    explicit_path: str | Path | None = None,
    *,
    root: str | Path | None = None,
) -> Path | None:
    """Locate ObsycFramework's bundled ONNX Runtime shared library."""
    names = _onnxruntime_library_names()
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    else:
        directories: list[Path] = []
        env_dir = os.environ.get("OBSYCFW_BINARY_PATH")
        if env_dir:
            directories.append(Path(env_dir))
        if root is not None:
            directories.append(Path(root) / "obsycfw")
        else:
            from obsyc.paths import app_root

            repo_root = app_root()
            directories.append(repo_root / "obsycfw")
        directories.append(Path.cwd() / "obsycfw")
        try:
            py_parent_root = Path(sys.executable).resolve().parents[1]
            directories.append(py_parent_root / "obsycfw")
        except Exception:
            pass
        try:
            spec = importlib.util.find_spec("obsyc")
        except (ImportError, ValueError):
            spec = None
        if spec is not None:
            obsyc_root = None
            if spec.origin:
                obsyc_root = Path(spec.origin).resolve().parent
            elif spec.submodule_search_locations:
                obsyc_root = Path(next(iter(spec.submodule_search_locations))).resolve()
            if obsyc_root is not None:
                directories.append(obsyc_root / "bin")
        for directory in directories:
            candidates.extend(directory / name for name in names)

    if sys.platform == "darwin" and explicit_path is None:
        # ObsycFramework v5.14.2 ships libonnxruntime.1.19.2.dylib.
        for directory in dict.fromkeys(path.parent for path in candidates):
            candidates.extend(sorted(directory.glob("libonnxruntime.*.dylib")))
    seen: set[str] = set()
    for path in candidates:
        # Windows 路径大小写不敏感；Linux/macOS 必须保持区分大小写的真实文件名。
        key = str(path).lower() if os.name == "nt" else str(path)
        if key in seen:
            continue
        seen.add(key)
        if path.is_file():
            return path
    return None


class _OrtApiBase(ctypes.Structure):
    GetApi: Callable[[int], int | None]
    GetVersionString: Callable[[], bytes | None]
    _fields_ = [
        ("GetApi", _FUNCTYPE(ctypes.c_void_p, ctypes.c_uint32)),
        ("GetVersionString", _FUNCTYPE(ctypes.c_char_p)),
    ]


class _OrtRuntime:
    """Process-wide shared ONNX Runtime C API binding (`OrtEnv` + CPU `OrtMemoryInfo`)."""

    def __init__(self, dll_path: Path) -> None:
        self.dll_path = Path(dll_path).resolve()
        self._dll_dir_handle = (
            os.add_dll_directory(str(self.dll_path.parent))
            if os.name == "nt" and hasattr(os, "add_dll_directory")
            else None
        )
        self.env = ctypes.c_void_p(0)
        try:
            loader = ctypes.WinDLL if os.name == "nt" else ctypes.CDLL
            self._lib = loader(str(self.dll_path))
            self._lib.OrtGetApiBase.argtypes = []
            self._lib.OrtGetApiBase.restype = ctypes.POINTER(_OrtApiBase)

            base_ptr = self._lib.OrtGetApiBase()
            if not base_ptr:
                raise OrtCtypesError("OrtGetApiBase returned NULL")
            base = base_ptr.contents
            raw_ver = base.GetVersionString()
            self.version: str = raw_ver.decode("utf-8", errors="replace") if isinstance(raw_ver, bytes) else "unknown"

            api_addr = 0
            for api_ver in _API_VERSIONS_TO_TRY:
                ptr = base.GetApi(api_ver)
                if ptr:
                    api_addr = int(ptr)
                    self.api_version = api_ver
                    break
            if not api_addr:
                raise OrtCtypesError(f"GetApi failed for versions {_API_VERSIONS_TO_TRY} (ORT {self.version})")

            self._vtable = ctypes.cast(api_addr, ctypes.POINTER(ctypes.c_void_p))

            # Bind every required OrtApi function pointer once.
            self.GetErrorCode = self._bind(_SLOT_GET_ERROR_CODE, ctypes.c_int, ctypes.c_void_p)
            self.GetErrorMessage = self._bind(_SLOT_GET_ERROR_MESSAGE, ctypes.c_char_p, ctypes.c_void_p)
            self.CreateEnv = self._bind(
                _SLOT_CREATE_ENV, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)
            )
            self.CreateSessionFromArray = self._bind(
                _SLOT_CREATE_SESSION_FROM_ARRAY,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )
            self.Run = self._bind(
                _SLOT_RUN,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            )
            self.CreateSessionOptions = self._bind(
                _SLOT_CREATE_SESSION_OPTIONS, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )
            self.SetSessionExecutionMode = self._bind(
                _SLOT_SET_SESSION_EXECUTION_MODE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
            )
            self.DisableMemPattern = self._bind(
                _SLOT_DISABLE_MEM_PATTERN, ctypes.c_void_p, ctypes.c_void_p
            )
            self.SetSessionGraphOptimizationLevel = self._bind(
                _SLOT_SET_SESSION_GRAPH_OPT_LEVEL, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
            )
            self.SetIntraOpNumThreads = self._bind(
                _SLOT_SET_INTRA_OP_NUM_THREADS, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
            )
            self.SetInterOpNumThreads = self._bind(
                _SLOT_SET_INTER_OP_NUM_THREADS, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
            )
            self.SessionGetInputCount = self._bind(
                _SLOT_SESSION_GET_INPUT_COUNT, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)
            )
            self.SessionGetOutputCount = self._bind(
                _SLOT_SESSION_GET_OUTPUT_COUNT, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)
            )
            self.SessionGetInputName = self._bind(
                _SLOT_SESSION_GET_INPUT_NAME,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )
            self.SessionGetOutputName = self._bind(
                _SLOT_SESSION_GET_OUTPUT_NAME,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )
            self.CreateTensorWithDataAsOrtValue = self._bind(
                _SLOT_CREATE_TENSOR_WITH_DATA,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
            )
            self.GetTensorMutableData = self._bind(
                _SLOT_GET_TENSOR_MUTABLE_DATA, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )
            self.GetTensorElementType = self._bind(
                _SLOT_GET_TENSOR_ELEMENT_TYPE, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
            )
            self.GetDimensionsCount = self._bind(
                _SLOT_GET_DIMENSIONS_COUNT, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)
            )
            self.GetDimensions = self._bind(
                _SLOT_GET_DIMENSIONS,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_size_t,
            )
            self.GetTensorTypeAndShape = self._bind(
                _SLOT_GET_TENSOR_TYPE_AND_SHAPE, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )
            self.CreateCpuMemoryInfo = self._bind(
                _SLOT_CREATE_CPU_MEMORY_INFO,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
            )
            self.AllocatorFree = self._bind(_SLOT_ALLOCATOR_FREE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
            self.GetAllocatorWithDefaultOptions = self._bind(
                _SLOT_GET_ALLOCATOR_WITH_DEFAULT_OPTIONS, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )
            self.ReleaseEnv = self._bind(_SLOT_RELEASE_ENV, None, ctypes.c_void_p)
            self.ReleaseStatus = self._bind(_SLOT_RELEASE_STATUS, None, ctypes.c_void_p)
            self.ReleaseMemoryInfo = self._bind(_SLOT_RELEASE_MEMORY_INFO, None, ctypes.c_void_p)
            self.ReleaseSession = self._bind(_SLOT_RELEASE_SESSION, None, ctypes.c_void_p)
            self.ReleaseValue = self._bind(_SLOT_RELEASE_VALUE, None, ctypes.c_void_p)
            self.ReleaseTensorTypeAndShapeInfo = self._bind(
                _SLOT_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO, None, ctypes.c_void_p
            )
            self.ReleaseSessionOptions = self._bind(_SLOT_RELEASE_SESSION_OPTIONS, None, ctypes.c_void_p)
            self.AddSessionConfigEntry = self._bind(
                _SLOT_ADD_SESSION_CONFIG_ENTRY,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            )
            self.AppendExecutionProvider_CoreML = None
            if sys.platform == "darwin":
                coreml_fn = getattr(self._lib, "OrtSessionOptionsAppendExecutionProvider_CoreML", None)
                if coreml_fn is not None:
                    coreml_fn.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                    coreml_fn.restype = ctypes.c_void_p
                    self.AppendExecutionProvider_CoreML = coreml_fn

            # Create process-wide OrtEnv, default allocator, and CPU memory info.
            env_ptr = ctypes.c_void_p(0)
            self.check_status(self.CreateEnv(_ORT_LOGGING_LEVEL_ERROR, b"Obsyc", ctypes.byref(env_ptr)))
            self.env = env_ptr

            alloc_ptr = ctypes.c_void_p(0)
            try:
                self.check_status(self.GetAllocatorWithDefaultOptions(ctypes.byref(alloc_ptr)))
                self.allocator = alloc_ptr

                mem_ptr = ctypes.c_void_p(0)
                self.check_status(
                    self.CreateCpuMemoryInfo(_ORT_ARENA_ALLOCATOR, _ORT_MEM_TYPE_DEFAULT, ctypes.byref(mem_ptr))
                )
                self.cpu_mem_info = mem_ptr
            except Exception:
                if self.env.value:
                    self.ReleaseEnv(self.env)
                    self.env = ctypes.c_void_p(0)
                raise
        except Exception:
            if self.env.value and hasattr(self, "ReleaseEnv"):
                try:
                    self.ReleaseEnv(self.env)
                except Exception:
                    pass
                self.env = ctypes.c_void_p(0)
            if self._dll_dir_handle is not None:
                self._dll_dir_handle.close()
                self._dll_dir_handle = None
            raise

    def _bind(self, slot: int, restype, *argtypes):
        fn_addr = self._vtable[slot]
        if not fn_addr:
            raise OrtCtypesError(f"OrtApi slot {slot} is NULL (ORT {self.version})")
        return _FUNCTYPE(restype, *argtypes)(fn_addr)

    def check_status(self, status_ptr: int | ctypes.c_void_p | None) -> None:
        if not status_ptr:
            return
        st = status_ptr if isinstance(status_ptr, ctypes.c_void_p) else ctypes.c_void_p(status_ptr)
        if not st.value:
            return
        try:
            code = int(self.GetErrorCode(st))
            raw_msg = self.GetErrorMessage(st)
            msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else "unknown error"
        finally:
            self.ReleaseStatus(st)
        raise OrtCtypesError(f"ORT status {code}: {msg}")


_DML_DEVICE_FATAL_MARKERS = (
    "dxgi_error_device_",
    "dxgi_error_driver_internal_error",
    "887a0005",  # DXGI_ERROR_DEVICE_REMOVED
    "887a0006",  # DXGI_ERROR_DEVICE_HUNG
    "887a0007",  # DXGI_ERROR_DEVICE_RESET
    "887a0020",  # DXGI_ERROR_DRIVER_INTERNAL_ERROR
    "device removed",
    "device hung",
    "device reset",
)
_DML_FAILURE_MARKERS = (
    "dmlfusednode",
    "dmlexecutionprovider",
    "directml",
    *_DML_DEVICE_FATAL_MARKERS,
)


def _is_dml_fatal_error(exc: BaseException) -> bool:
    """Return True for process-wide GPU/driver faults (DXGI device removed/hung/reset)."""
    message = str(exc).lower()
    return any(marker in message for marker in _DML_DEVICE_FATAL_MARKERS)


def _is_dml_failure(exc: OrtCtypesError) -> bool:
    """Exclude unrelated ORT errors such as invalid inputs and output shapes."""
    message = str(exc).lower()
    return any(marker in message for marker in _DML_FAILURE_MARKERS)


class OrtCtypesSession:
    """Thread-safe single-input / single-output float32 inference session via `onnxruntime_obs.dll`."""

    def __init__(
        self,
        runtime: _OrtRuntime,
        model_bytes: bytes,
        *,
        intra_op_threads: int = 0,
        inter_op_threads: int = 1,
        allow_spinning: bool = False,
        warmup_shape: tuple[int, ...] | None = None,
        use_coreml: bool = False,
        model_id: str = "unattributed",
    ) -> None:
        if not model_bytes:
            raise ValueError("model_bytes must be non-empty")
        self.model_id = model_id
        self._cold = ColdOnce()
        self._rt = runtime
        self._lock = threading.Lock()
        self._session: ctypes.c_void_p | None = None
        self._closed = True
        self._intra_op_threads = intra_op_threads
        self._inter_op_threads = inter_op_threads
        self._allow_spinning = allow_spinning
        self._fallback_model: bytes | None = None
        self.execution_provider = ""
        self.backend_device = "closed"
        # 候选顺序：macOS CoreML（如启用）→ Windows DirectML（按设备号逐个探测）→ CPU（最后兜底）
        coreml_requested = bool(use_coreml and runtime.AppendExecutionProvider_CoreML is not None)
        self._dml_requested = _dml_enabled()
        self._selection = dml_cache_key(self._dml_requested)
        adapters: list[_Adapter] = []
        dml_devices: list[int] = []
        if self._dml_requested and not _dml_is_fatal():
            if isinstance(self._selection, ManualDevice):
                if not self._selection.failed:
                    adapters = _dxgi_hardware_adapters()
                    dml_devices = _matching_indices(adapters, self._selection.id)
                    if not dml_devices:
                        _LOG.warning("DirectML 指定设备不存在或无法唯一识别，回退 CPU")
            else:
                adapters = _dxgi_hardware_adapters()
                dml_devices = _dml_device_candidates(adapters)
        self._create_session(model_bytes, dml_devices, use_coreml=coreml_requested)
        self._device_label = self.backend_device
        if self.backend_device.startswith("dml:"):
            index = int(self.backend_device.split(":")[1])
            adapter = next((a for a in adapters if a.index == index), None)
            if not isinstance(self._selection, ManualDevice) and adapter is not None:
                if adapter not in _dxgi_hardware_adapters():
                    _LOG.warning("DirectML 绑定期间设备列表已变化，无法确认 GPU %d 的名称", index)
                    adapter = None
            self._device_label = f"DirectML GPU {index}"
            if adapter is not None:
                prefix = "虚拟/间接显示 · " if adapter.indirect_display else ""
                self._device_label += f" - {prefix}{adapter.name}"
        elif self.backend_device == "cpu" and dml_devices:
            _LOG.warning("DirectML 初始化失败（%s，候选 GPU %s），回退 CPU", model_id, dml_devices)
        with _DML_LOCK:
            _ACTIVE_BACKENDS[self] = (self._dml_requested, self.backend_device)

        try:
            in_cnt = ctypes.c_size_t(0)
            out_cnt = ctypes.c_size_t(0)
            runtime.check_status(runtime.SessionGetInputCount(self._session, ctypes.byref(in_cnt)))
            runtime.check_status(runtime.SessionGetOutputCount(self._session, ctypes.byref(out_cnt)))
            if in_cnt.value < 1 or out_cnt.value < 1:
                raise OrtCtypesError(
                    f"Unexpected model I/O count: inputs={in_cnt.value}, outputs={out_cnt.value}"
                )

            self.input_name = self._query_io_name(is_input=True, index=0)
            self.output_name = self._query_io_name(is_input=False, index=0)
            self._in_names = (ctypes.c_char_p * 1)(self.input_name)
            self._out_names = (ctypes.c_char_p * 1)(self.output_name)
        except Exception:
            self.close()
            raise

        # Only a live DirectML session needs the weights for a possible CPU rebuild.
        if self.backend_device.startswith("dml:"):
            self._fallback_model = model_bytes
            if warmup_shape:
                try:
                    shape = tuple(int(v) for v in warmup_shape)
                    self._run_once(np.zeros(shape, dtype=np.float32), record=False)
                except Exception as exc:
                    _LOG.warning("DirectML 首次推理失败，释放会话并回退 CPU: %s", exc)
                    self._fallback_to_cpu(exc)

        self._log_backend()

    def _log_backend(self) -> None:
        if self.backend_device == "coreml":
            with _DML_LOCK:
                key = ("coreml", self._rt.version)
                if key not in _BACKEND_LOGGED:
                    _BACKEND_LOGGED.add(key)
                    _LOG.info("CoreML 推理已启用（ORT %s）", self._rt.version)
            return
        if not self._dml_requested:
            return
        _log_device(self.model_id, self._selection, f"{self.device_label}（ORT {self._rt.version}）")

    def _create_session(self, model_bytes: bytes, dml_devices: list[int], *, use_coreml: bool = False) -> None:
        runtime = self._rt
        attempts: list[int | str | None] = []
        if use_coreml:
            attempts.append("coreml")
        attempts.extend(dml_devices)
        attempts.append(None)
        buf = (ctypes.c_ubyte * len(model_bytes)).from_buffer_copy(model_bytes)
        last_error: Exception | None = None
        for dev in attempts:
            if dev is None and isinstance(self._selection, ManualDevice):
                # Do this before CPU initialization: ORT itself may fail and hand off to OpenCV.
                self._selection.failed = True
            sess_ptr = ctypes.c_void_p(0)
            opts = ctypes.c_void_p(0)
            try:
                runtime.check_status(runtime.CreateSessionOptions(ctypes.byref(opts)))
                runtime.check_status(runtime.SetIntraOpNumThreads(opts, int(self._intra_op_threads)))
                runtime.check_status(runtime.SetInterOpNumThreads(opts, int(self._inter_op_threads)))
                runtime.check_status(runtime.SetSessionExecutionMode(opts, _ORT_SEQUENTIAL))
                runtime.check_status(runtime.SetSessionGraphOptimizationLevel(opts, _ORT_ENABLE_ALL))
                spin_val = b"1" if self._allow_spinning else b"0"
                runtime.check_status(runtime.AddSessionConfigEntry(opts, b"session.intra_op.allow_spinning", spin_val))
                runtime.check_status(runtime.AddSessionConfigEntry(opts, b"session.inter_op.allow_spinning", spin_val))
                if dev == "coreml":
                    assert runtime.AppendExecutionProvider_CoreML is not None
                    try:
                        runtime.check_status(runtime.AppendExecutionProvider_CoreML(opts, 0))
                    except Exception as exc:
                        last_error = exc
                        continue
                elif isinstance(dev, int):
                    if _dml_is_fatal() or not _append_dml(runtime, opts, int(dev)):
                        continue
                    # ORT resolves the ordinal using its own factory. Revalidate after binding,
                    # before creating a GPU session or running even a warmup frame.
                    if isinstance(self._selection, ManualDevice):
                        if _matching_indices(_dxgi_hardware_adapters(), self._selection.id) != [dev]:
                            _LOG.warning("DirectML GPU %d 绑定期间设备列表已变化，放弃该设备并回退 CPU", dev)
                            continue
                    # ORT 官方要求：启用 DirectML EP 时必须禁用内存复用，否则部分显卡会显存异常/D3D12 崩溃
                    try:
                        runtime.check_status(runtime.DisableMemPattern(opts))
                    except Exception as exc:
                        _LOG.debug("DisableMemPattern 调用失败: %s", exc)
                try:
                    runtime.check_status(
                        runtime.CreateSessionFromArray(
                            runtime.env,
                            ctypes.c_void_p(ctypes.addressof(buf)),
                            len(model_bytes),
                            opts,
                            ctypes.byref(sess_ptr),
                        )
                    )
                except Exception as exc:
                    if isinstance(dev, int):
                        _LOG.warning("DirectML GPU %d 创建 %s 会话失败: %s", dev, self.model_id, exc)
                        if _is_dml_fatal_error(exc):
                            _mark_dml_fatal(exc)
                    last_error = exc
                    continue
                if not sess_ptr.value:
                    continue
                self._session = sess_ptr
                self._closed = False
                if dev == "coreml":
                    self.backend_device = "coreml"
                    self.execution_provider = "CoreMLExecutionProvider"
                elif isinstance(dev, int):
                    self.backend_device = f"dml:{int(dev)}"
                    self.execution_provider = "DmlExecutionProvider"
                else:
                    self.backend_device = "cpu"
                    self.execution_provider = "CPUExecutionProvider"
                return
            finally:
                if opts.value:
                    runtime.ReleaseSessionOptions(opts)
        detail = f"; last error: {last_error}" if last_error else ""
        raise OrtCtypesError(f"ONNX session creation failed (DML devices: {dml_devices}, CPU unavailable){detail}")

    def _fallback_to_cpu(self, exc: Exception | None = None) -> None:
        if isinstance(self._selection, ManualDevice):
            self._selection.failed = True
        if exc is not None and _is_dml_fatal_error(exc):
            _mark_dml_fatal(exc)
        # I/O names are owned Python bytes and remain valid for the same model.
        model_bytes = self._fallback_model
        assert model_bytes is not None
        self._release_session()
        self._create_session(model_bytes, dml_devices=[])
        with _DML_LOCK:
            _ACTIVE_BACKENDS[self] = (True, self.backend_device)
        self._cold.reset()
        self._log_backend()

    def _query_io_name(self, *, is_input: bool, index: int) -> bytes:
        name_ptr = ctypes.c_void_p(0)
        fn = self._rt.SessionGetInputName if is_input else self._rt.SessionGetOutputName
        self._rt.check_status(fn(self._session, index, self._rt.allocator, ctypes.byref(name_ptr)))
        try:
            if not name_ptr.value:
                raise OrtCtypesError("SessionGet*Name returned NULL")
            return ctypes.string_at(name_ptr.value)
        finally:
            if name_ptr.value:
                self._rt.check_status(self._rt.AllocatorFree(self._rt.allocator, name_ptr))

    @property
    def ready(self) -> bool:
        # Wait for a concurrent CPU rebuild before deciding to replace the cache entry.
        with self._lock:
            return not self._closed

    @property
    def device_label(self) -> str:
        """User-facing device label that stays accurate after a CPU fallback."""
        if self.backend_device == "cpu":
            return "CPU"
        if self.backend_device == "closed":
            return "Closed"
        return self._device_label

    def run(self, blob: Frame, *, record: bool = True) -> F32Array:
        """Serialize inference, session replacement and one retry of the same frame."""
        with self._lock:
            used = _ACTION_SESSIONS.get()
            if used is not None and self not in used:
                used.add(self)
                self._log_backend()
            try:
                return self._run_once(blob, record=record)
            except OrtCtypesError as exc:
                if self._fallback_model is None or not _is_dml_failure(exc):
                    raise
                _LOG.warning(
                    "DirectML 推理失败（%s，%s），切换到 CPU 重试当前帧: %s",
                    self.model_id, self.backend_device, exc,
                )
                self._fallback_to_cpu(exc)
                return self._run_once(blob, record=record)

    def _run_once(self, blob: Frame, *, record: bool) -> F32Array:
        cold = self._cold.consume()
        if not record:
            return self._run_impl(blob)
        backend = f"ort:{self.backend_device}"
        return run_with_metrics(self.model_id, backend, lambda: self._run_impl(blob), cold=cold)

    def _run_impl(self, blob: Frame) -> F32Array:
        """Execute float32 inference on a contiguous NCHW blob and return a float32 ndarray."""
        arr = np.ascontiguousarray(blob, dtype=np.float32)
        dims = (ctypes.c_int64 * arr.ndim)(*arr.shape)
        rt = self._rt

        session = self._session
        if self._closed or session is None or not session.value:
            raise OrtCtypesError("OrtCtypesSession is closed")
        in_val = ctypes.c_void_p(0)
        out_vals = (ctypes.c_void_p * 1)(ctypes.c_void_p(0))
        type_info = ctypes.c_void_p(0)
        try:
            rt.check_status(
                rt.CreateTensorWithDataAsOrtValue(
                    rt.cpu_mem_info,
                    ctypes.c_void_p(arr.ctypes.data),
                    arr.nbytes,
                    dims,
                    arr.ndim,
                    _ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                    ctypes.byref(in_val),
                )
            )
            in_vals = (ctypes.c_void_p * 1)(in_val)
            rt.check_status(
                rt.Run(
                    session,
                    None,
                    self._in_names,
                    in_vals,
                    1,
                    self._out_names,
                    1,
                    out_vals,
                )
            )
            if not out_vals[0]:
                raise OrtCtypesError("ORT Run returned NULL output tensor")
            out_val = ctypes.c_void_p(out_vals[0])

            rt.check_status(rt.GetTensorTypeAndShape(out_val, ctypes.byref(type_info)))
            elem_type = ctypes.c_int(0)
            rt.check_status(rt.GetTensorElementType(type_info, ctypes.byref(elem_type)))
            if elem_type.value != _ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                raise OrtCtypesError(f"Unsupported ORT output element type: {elem_type.value}")

            ndim = ctypes.c_size_t(0)
            rt.check_status(rt.GetDimensionsCount(type_info, ctypes.byref(ndim)))
            out_dims = (ctypes.c_int64 * ndim.value)()
            if ndim.value > 0:
                rt.check_status(rt.GetDimensions(type_info, out_dims, ndim.value))
            shape = tuple(int(out_dims[i]) for i in range(ndim.value))
            if any(d < 0 for d in shape):
                raise OrtCtypesError(f"Invalid negative output shape: {shape}")

            data_ptr = ctypes.c_void_p(0)
            rt.check_status(rt.GetTensorMutableData(out_val, ctypes.byref(data_ptr)))
            result = np.empty(shape, dtype=np.float32)
            if result.nbytes > 0:
                if not data_ptr.value:
                    raise OrtCtypesError("GetTensorMutableData returned NULL for non-empty tensor")
                ctypes.memmove(result.ctypes.data, data_ptr.value, result.nbytes)
            return result
        finally:
            if type_info.value:
                rt.ReleaseTensorTypeAndShapeInfo(type_info)
            if out_vals[0]:
                rt.ReleaseValue(ctypes.c_void_p(out_vals[0]))
            if in_val.value:
                rt.ReleaseValue(in_val)

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if self._closed:
                return
            self._release_session()

    def _release_session(self) -> None:
        # A failed CPU rebuild must leave the old GPU session fully closed.
        self._closed = True
        self.backend_device = "closed"
        self.execution_provider = ""
        self._fallback_model = None
        with _DML_LOCK:
            _ACTIVE_BACKENDS.pop(self, None)
        session = self._session
        self._session = None
        if session is not None and session.value:
            try:
                self._rt.ReleaseSession(session)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_RUNTIME_LOCK = threading.Lock()
_RUNTIME_INIT = False
_RUNTIME_INSTANCE: _OrtRuntime | None = None
_RUNTIMES_BY_PATH: dict[str, _OrtRuntime] = {}


def _get_or_create_runtime(resolved: Path) -> _OrtRuntime | None:
    key = str(resolved.resolve())
    if os.name == "nt":
        key = key.lower()
    with _RUNTIME_LOCK:
        cached = _RUNTIMES_BY_PATH.get(key)
        if cached is not None:
            return cached
        try:
            runtime = _OrtRuntime(resolved)
        except Exception as exc:
            _LOG.debug("Failed to initialize ONNX Runtime from %s: %s", resolved, exc)
            return None
        _RUNTIMES_BY_PATH[key] = runtime
        return runtime


def get_ort_runtime(dll_path: str | Path | None = None) -> _OrtRuntime | None:
    """Return shared `_OrtRuntime` singleton, or `None` if unavailable/incompatible."""
    global _RUNTIME_INIT, _RUNTIME_INSTANCE
    if dll_path is not None:
        resolved = find_onnxruntime_dll(dll_path)
        return _get_or_create_runtime(resolved) if resolved is not None else None

    if _RUNTIME_INIT:
        return _RUNTIME_INSTANCE
    with _RUNTIME_LOCK:
        if _RUNTIME_INIT:
            return _RUNTIME_INSTANCE
    resolved = find_onnxruntime_dll()
    runtime = _get_or_create_runtime(resolved) if resolved is not None else None
    with _RUNTIME_LOCK:
        if not _RUNTIME_INIT:
            _RUNTIME_INSTANCE = runtime
            _RUNTIME_INIT = True
    return _RUNTIME_INSTANCE


def _default_intra_op_threads() -> int:
    """Choose a balanced default intra-op thread count without E-core contention on macOS."""
    if sys.platform == "darwin":
        cpus = os.cpu_count() or 4
        return min(6, max(4, cpus - 2))
    return 0


def _default_use_coreml() -> bool:
    """Use Apple CoreML EP on macOS by default so ONNX vision runs on ANE/GPU without starving Wine CPU."""
    if sys.platform != "darwin":
        return False
    return os.environ.get("OBSYC_ORT_DISABLE_COREML", "").strip().lower() not in ("1", "true", "yes")


def create_ort_session(
    model_bytes: bytes,
    *,
    dll_path: str | Path | None = None,
    intra_op_threads: int = 0,
    inter_op_threads: int = 1,
    allow_spinning: bool = False,
    warmup_shape: tuple[int, ...] | None = None,
    use_coreml: bool | None = None,
    model_id: str = "unattributed",
) -> OrtCtypesSession | None:
    """Create an `OrtCtypesSession` from in-memory ONNX bytes, returning `None` on any failure."""
    rt = get_ort_runtime(dll_path=dll_path)
    if rt is None:
        if _dml_enabled():
            _LOG.warning("[推理加速] %s：ONNX Runtime 不可用，无法启用 DirectML", model_id)
        return None
    effective_threads = intra_op_threads if intra_op_threads > 0 else _default_intra_op_threads()
    want_coreml = _default_use_coreml() if use_coreml is None else bool(use_coreml)
    try:
        return OrtCtypesSession(
            rt,
            model_bytes,
            intra_op_threads=effective_threads,
            inter_op_threads=inter_op_threads,
            allow_spinning=allow_spinning,
            warmup_shape=warmup_shape,
            use_coreml=want_coreml,
            model_id=model_id,
        )
    except Exception as exc:
        if _dml_enabled():
            _LOG.warning("[推理加速] %s：ONNX Runtime 初始化失败：%s", model_id, exc)
        else:
            _LOG.debug("Failed to create ONNX Runtime session: %s", exc)
        return None


# --- [gpu patch] DirectML GPU 推理（可选，默认关闭） ---
# Session finalization may unregister a backend during a registry allocation.
_DML_LOCK = threading.RLock()
_BACKEND_LOGGED: set[tuple[str, str]] = set()
# Log deduplication is historical. Provider diagnostics must follow live sessions.
_ACTIVE_BACKENDS: WeakKeyDictionary[OrtCtypesSession, tuple[bool, str]] = WeakKeyDictionary()
_DML_FATAL: dict[str, str | None] = {"reason": None}
_ACTION_SESSIONS: ContextVar[WeakSet[OrtCtypesSession] | None] = ContextVar("ort_action_sessions", default=None)
_ACTION_CV_FALLBACK: ContextVar[bool] = ContextVar("ort_cv_fallback", default=False)


@contextmanager
def ort_provider_scope() -> Generator[None]:
    """Keep idle cached models out of the current action's provider summary."""
    token = _ACTION_SESSIONS.set(WeakSet())
    cv_token = _ACTION_CV_FALLBACK.set(False)
    try:
        yield
    finally:
        _ACTION_CV_FALLBACK.reset(cv_token)
        _ACTION_SESSIONS.reset(token)


def _dml_enabled() -> bool:
    """Use the task option unless the legacy launch-time override is set."""
    override = os.environ.get("OBSYC_ORT_DML", "").strip().lower()
    if override:
        return override in ("1", "true", "yes", "on")
    from obsyc.agent.task_control import active_session

    session = active_session()
    return session is not None and session.directml_enabled


@dataclass(eq=False)
class ManualDevice:
    """Task-owned identity token, shared by its models without retaining the task context."""
    id: str
    failed: bool = False


type DmlCacheKey = bool | ManualDevice

# Standalone hosts (for example the inference benchmark worker) can request a
# manual device by identity without constructing a full task session.
_ENV_MANUAL_DEVICES: dict[str, ManualDevice] = {}


def dml_cache_key(enabled: bool) -> DmlCacheKey:
    """Preserve CPU/auto caches; a manual model belongs only to its task."""
    if not enabled:
        return False
    from obsyc.agent.task_control import active_session

    task = active_session()
    if task is not None and task.directml_device is not None:
        return task.directml_device
    raw = os.environ.get("OBSYC_DML_DEVICE_ID", "").strip()
    if not raw:
        return True
    with _DML_LOCK:
        token = _ENV_MANUAL_DEVICES.get(raw)
        if token is None:
            token = ManualDevice(raw)
            _ENV_MANUAL_DEVICES[raw] = token
        return token


def _log_device(model_id: str, selection: DmlCacheKey, device: str) -> None:
    from obsyc.agent.task_control import active_session

    task = active_session()
    key = (model_id, device)
    with _DML_LOCK:
        logged = task.directml_logged if task is not None else _BACKEND_LOGGED
        if key in logged:
            return
        logged.add(key)
    strategy = "手动指定" if isinstance(selection, ManualDevice) else "自动选择"
    _LOG.warning("[推理加速] %s · %s · 当前设备：%s", model_id, strategy, device)


def record_cv_fallback(model_id: str) -> None:
    """Report only actual OpenCV use, including models reused from another action."""
    if not _dml_enabled():
        return
    if _ACTION_SESSIONS.get() is not None:
        _ACTION_CV_FALLBACK.set(True)
    _log_device(model_id, dml_cache_key(True), "OpenCV DNN / CPU（未使用 ORT 会话）")


def _dml_is_fatal() -> bool:
    with _DML_LOCK:
        return bool(_DML_FATAL["reason"])


def _mark_dml_fatal(exc: BaseException, *, reason: str = "device_error") -> None:
    """Disable DirectML for subsequent sessions in this process after a GPU/driver fault."""
    with _DML_LOCK:
        if _DML_FATAL["reason"]:
            return
        _DML_FATAL["reason"] = reason
    _LOG.warning("检测到 DirectML 驱动/设备致命异常，后续新建会话将直接使用 CPU: %s", exc)


def current_ort_provider() -> str:
    """Return a compact, PII-free summary of the active ORT execution provider without loading DLLs."""
    used = _ACTION_SESSIONS.get()
    requested = _dml_enabled()
    with _DML_LOCK:
        if used is None:
            selection = dml_cache_key(requested)
            active = [entry for session, entry in _ACTIVE_BACKENDS.items() if session._selection == selection]
        else:
            active = [_ACTIVE_BACKENDS[session] for session in used if session in _ACTIVE_BACKENDS]
        dml_fatal = bool(_DML_FATAL["reason"])
    if any(dev.startswith("dml") for _, dev in active):
        return "dml"
    if any(dev == "coreml" for _, dev in active):
        return "coreml"
    if (True, "cpu") in active or _ACTION_CV_FALLBACK.get():
        return "dml_fallback_cpu"
    if (False, "cpu") in active:
        return "cpu"
    if requested:
        return "dml_fallback_cpu" if dml_fatal else "dml_requested"
    return "cpu_default"


@dataclass(frozen=True)
class _Adapter:
    index: int
    name: str
    id: str | None
    indirect_display: bool = False


def _matching_indices(adapters: list[_Adapter], identity: str) -> list[int]:
    matches = [a.index for a in adapters if a.id == identity]
    return matches if len(matches) == 1 else []


def _adapter_id(desc) -> str | None:
    """Same PnP fingerprint as obsyc-core/directml.rs. Never persist a boot-local LUID."""
    class AdapterName(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_uint32), ("size", ctypes.c_uint32),
            ("luid", ctypes.c_uint32 * 2), ("id", ctypes.c_uint32),
            ("path", ctypes.c_wchar * 128),
        ]

    try:
        info = AdapterName(type=4, size=ctypes.sizeof(AdapterName))  # GET_ADAPTER_NAME
        info.luid[:] = desc.AdapterLuid & 0xffffffff, desc.AdapterLuid >> 32
        if ctypes.windll.user32.DisplayConfigGetDeviceInfo(ctypes.byref(info)) != 0 or not info.path:
            return None
        prefix = f"{desc.VendorId:08x}:{desc.DeviceId:08x}:{desc.SubSysId:08x}:"
        return hashlib.sha256(prefix.encode() + info.path.encode().lower()).hexdigest()
    except Exception as exc:
        # Keep the adapter available for automatic selection without logging its PnP path.
        _LOG.debug("读取 DirectML 适配器指纹失败: %s", type(exc).__name__)
        return None


def _indirect_display_driver(luid: int) -> str | None:
    """Match directml.rs. An empty string means a confirmed display with no driver name."""
    class OpenAdapter(ctypes.Structure):
        _fields_ = [("luid", ctypes.c_uint32 * 2), ("handle", ctypes.c_uint32)]

    class QueryAdapterInfo(ctypes.Structure):
        _fields_ = [
            ("handle", ctypes.c_uint32), ("type", ctypes.c_uint32),
            ("data", ctypes.c_void_p), ("size", ctypes.c_uint32),
        ]

    # D3DKMT_ADAPTERTYPE bitfields. Query the display side, since DXGI can
    # repeat the backing GPU's description for several indirect displays.
    render_supported = 1 << 0
    indirect_display_device = 1 << 6
    adapter_type = 15  # KMTQAITYPE_ADAPTERTYPE
    driver_description = 65  # KMTQAITYPE_DRIVER_DESCRIPTION
    adapter = OpenAdapter()
    adapter.luid[:] = luid & 0xffffffff, luid >> 32
    driver: str | None = None
    try:
        gdi = ctypes.windll.gdi32
        # These calls return signed NTSTATUS. Match windows-rs NTSTATUS::is_ok.
        if gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(adapter)) < 0:
            return None
        try:
            flags = ctypes.c_uint32()
            query = QueryAdapterInfo(adapter.handle, adapter_type, ctypes.addressof(flags), ctypes.sizeof(flags))
            if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(query)) < 0:
                return None
            if not flags.value & indirect_display_device or flags.value & render_supported:
                return None
            # The optional name lookup must not undo the confirmed classification.
            driver = ""
            name = ctypes.create_unicode_buffer(4096)  # D3DKMT_DRIVER_DESCRIPTION (WDDM 2.6+)
            query = QueryAdapterInfo(adapter.handle, driver_description, ctypes.addressof(name), ctypes.sizeof(name))
            if gdi.D3DKMTQueryAdapterInfo(ctypes.byref(query)) >= 0:
                driver = str(name.value)
        finally:
            gdi.D3DKMTCloseAdapter(ctypes.byref(ctypes.c_uint32(adapter.handle)))
    except (AttributeError, ctypes.ArgumentError, OSError, ValueError) as exc:
        _LOG.debug("读取 DirectML 显示设备信息失败: %s", type(exc).__name__)
    return driver


def _dxgi_hardware_adapters() -> list[_Adapter]:
    """用 DXGI 枚举真实硬件适配器序号（排除 WARP / Basic Render Driver 软件适配器）。"""
    if os.name != "nt":
        return []
    factory = ctypes.c_void_p(0)
    try:
        dxgi = ctypes.WinDLL("dxgi")
        from ctypes import wintypes

        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wintypes.DWORD),
                ("Data2", wintypes.WORD),
                ("Data3", wintypes.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wintypes.WCHAR * 128),
                ("VendorId", wintypes.UINT),
                ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT),
                ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", ctypes.c_uint64),
                ("Flags", wintypes.UINT),
            ]

        # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
        iid = _GUID(
            0x770AAE78, 0xF26F, 0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0 or not factory:
            return []
        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0],
                           ctypes.POINTER(ctypes.c_void_p))
        enum_adapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT,
                                            ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        out: list[_Adapter] = []
        idx = 0
        while True:
            adapter = ctypes.c_void_p(0)
            if enum_adapters1(factory, idx, ctypes.byref(adapter)) != 0 or not adapter:
                break
            release_adapter = None
            try:
                avtbl = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0],
                                    ctypes.POINTER(ctypes.c_void_p))
                get_desc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p,
                                               ctypes.POINTER(_DXGI_ADAPTER_DESC1))(avtbl[10])
                release_adapter = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(avtbl[2])
                desc = _DXGI_ADAPTER_DESC1()
                if get_desc1(adapter, ctypes.byref(desc)) == 0:
                    is_software = (int(desc.Flags) & 0x2) != 0 or "Basic Render" in desc.Description
                    if not is_software:
                        driver = _indirect_display_driver(desc.AdapterLuid)
                        out.append(_Adapter(idx, driver or desc.Description, _adapter_id(desc), driver is not None))
            except Exception:
                pass
            finally:
                if release_adapter is not None and adapter.value:
                    try:
                        release_adapter(adapter)
                    except Exception:
                        pass
            idx += 1
        return out
    except Exception as exc:
        _LOG.debug("DXGI 枚举失败，回退默认设备顺序: %s", exc)
        return []
    finally:
        if factory.value:
            try:
                vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0],
                                   ctypes.POINTER(ctypes.c_void_p))
                ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])(factory)
            except Exception:
                pass


def _dml_device_candidates(adapters: list[_Adapter] | None = None) -> list[int]:
    """环境变量优先，确认无渲染能力的间接显示设备最后尝试。组内保留 DXGI 顺序和编号。"""
    raw = os.environ.get("OBSYC_DML_DEVICE", "").strip()
    out: list[int] = []
    try:
        if raw:
            out.append(int(raw))
    except ValueError:
        pass
    if adapters is None:
        adapters = _dxgi_hardware_adapters()
    hw = [adapter.index for adapter in sorted(adapters, key=lambda a: a.indirect_display)]
    for d in (hw if hw else (0, 1, 2, 3)):
        if d not in out:
            out.append(d)
    return out


def _append_dml(runtime, opts, device_id: int) -> bool:
    """尝试给会话选项挂上 DirectML EP（指定 device_id）；失败返回 False，不抛异常。"""
    if os.name != "nt":
        return False
    with _DML_LOCK:
        if _DML_FATAL["reason"]:
            return False
    try:
        dml = Path(getattr(runtime._lib, "_name", "")).parent / "DirectML.dll"
        if dml.is_file():
            ctypes.WinDLL(str(dml))
        fn = getattr(runtime._lib, "OrtSessionOptionsAppendExecutionProvider_DML", None)
        if fn is None:
            with _DML_LOCK:
                _DML_FATAL["reason"] = "symbol"
            _LOG.warning("onnxruntime_obs.dll 不含 DirectML EP，跳过全部 DML 设备，直接使用 CPU。")
            return False
        with _DML_LOCK:
            fn.restype = ctypes.c_void_p
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
        status = fn(opts, ctypes.c_int(int(device_id)))
        if status:
            runtime.check_status(status)
        return True
    except Exception as exc:
        if _is_dml_fatal_error(exc):
            _mark_dml_fatal(exc)
        _LOG.warning("DirectML 设备 %d 不可用: %s", int(device_id), exc)
        return False

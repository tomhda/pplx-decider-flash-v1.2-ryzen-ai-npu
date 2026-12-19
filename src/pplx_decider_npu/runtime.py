"""RyzenAILight sessions, typed tensors and zero-state prefill execution."""

from __future__ import annotations
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
import time
import atexit
import threading

from .vision_pad import copy_index

_NPU_LOCK = threading.RLock()
_DLL_DIRS = []
_SESSION_ACTIVE = False
_SESSIONS = []
_EXIT_CODE = 0

_original_excepthook = sys.excepthook


def _record_exit_exception(kind, value, tb):
    global _EXIT_CODE
    _EXIT_CODE = 130 if issubclass(kind, KeyboardInterrupt) else 1
    _original_excepthook(kind, value, tb)


sys.excepthook = _record_exit_exception

DEPLOYMENT = Path(os.environ.get("ProgramFiles", "")) / "RyzenAI/1.9.0/deployment"
ELEM = {
    "tensor(float)": 1,
    "tensor(float16)": 10,
    "tensor(bfloat16)": 16,
    "tensor(int64)": 7,
    "tensor(int32)": 6,
    "tensor(bool)": 9,
}


def leave(code=0):
    sys.stdout.flush()
    sys.stderr.flush()
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    k.TerminateProcess(k.GetCurrentProcess(), code)


class Mutex:
    """One NPU process, including session creation; a busy device is never queued."""

    def __init__(self):
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k.CreateMutexW.argtypes = [
            ctypes.c_void_p,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        ]
        self.k.CreateMutexW.restype = wintypes.HANDLE
        self.k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.handle = self.k.CreateMutexW(None, False, r"Global\RyzenAI.NPU.Exclusive")
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        result = self.k.WaitForSingleObject(self.handle, 0)
        if result not in (0, 0x80):
            raise RuntimeError(f"NPU mutex is busy or inaccessible: {result}")


def as_type(a, elem):
    import numpy as np

    if elem == 16:
        if a.dtype == np.uint16:
            return np.ascontiguousarray(a)
        u = np.ascontiguousarray(a, np.float32).view(np.uint32)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.ascontiguousarray(
        a,
        dtype={1: np.float32, 10: np.float16, 7: np.int64, 6: np.int32, 9: np.bool_}[
            elem
        ],
    )


def to_float(v):
    import numpy as np

    if v.data_type() != "tensor(bfloat16)":
        return v.numpy().astype(np.float32)
    n = int(np.prod(v.shape()))
    u = np.ctypeslib.as_array((ctypes.c_uint16 * n).from_address(v.data_ptr())).copy()
    return (u.astype(np.uint32) << 16).view(np.float32).reshape(v.shape())


def npu_session(model, threads=8, deployment=None, *, tiled_attention=False, fast_prefill=False):
    model = Path(model).resolve()
    from .fusion import configure, DESCRIPTOR

    # Standalone language sessions also run during conversion and verification.
    if fast_prefill and (not tiled_attention or model.name != "model.onnx"):
        raise ValueError("Fast prefill requires tiled attention and the standard NPU graph")
    fused = configure(model)
    if fused and not model.with_name(DESCRIPTOR).is_file():
        raise FileNotFoundError(model.with_name(DESCRIPTOR))
    import onnxruntime as ort

    global _SESSION_ACTIVE
    _SESSION_ACTIVE = True
    devices, dll = devices_for(deployment or DEPLOYMENT)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    options = json.loads(
        (model.parent / "genai_config.json").read_text(encoding="utf-8")
    )["model"]["decoder"]["session_options"]
    rai = {}
    for entry in options.get("provider_options") or []:
        rai.update(entry.get("RyzenAI") or {})
    config = {
        k: v
        for k, v in options.items()
        if k not in ("provider_options", "custom_ops_library", "log_id")
    }
    config.update(rai)
    if fused:
        config["external_data_file"] = DESCRIPTOR
    config["hybrid_opt_max_seq_length"] = "4096"

    so.add_provider_for_devices(
        devices,
        {
            k: str(v)
            for k, v in config.items()
            if k in rai or k.startswith("hybrid_opt") or k == "external_data_file"
        },
    )
    for k, v in config.items():
        so.add_session_config_entry(k, str(v))
    for k in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
        so.add_session_config_entry(k, "0")
    so.add_session_config_entry("dd_cache", "cache")
    so.register_custom_ops_library(str(dll))
    source = model.name
    old = Path.cwd()
    try:
        os.chdir(model.parent)
        if tiled_attention:
            from .attention import prepare

            source = prepare(model, so, fast_prefill=fast_prefill)
        session = ort.InferenceSession(source, so)
    finally:
        os.chdir(old)
    _SESSIONS.append(session)
    return session, devices[0], config


class Runner:
    def __init__(self, session, device, folder=None):
        self.session = session
        self.device = device
        self.folder = Path(folder).resolve() if folder is not None else None

    def run(self, arrays):
        old = Path.cwd()
        try:
            if self.folder is not None:
                os.chdir(self.folder)
            return self._run(arrays)
        finally:
            if self.folder is not None:
                os.chdir(old)

    def _run(self, arrays):
        import numpy as np
        import onnxruntime as ort

        binding = self.session.io_binding()
        hold = []
        for v in self.session.get_inputs():
            elem = ELEM[v.type]
            if v.name in arrays:
                data = as_type(arrays[v.name], elem)
            elif v.name.startswith(("past_key_values.", "past.")):
                kv = v.name.endswith((".key", ".value"))
                shape = [
                    1 if i == 0 else 0 if kv and i == 2 else d
                    for i, d in enumerate(v.shape)
                ]
                if not all(isinstance(d, int) for d in shape):
                    raise ValueError(f"Unknown state shape {v.name}: {shape}")
                dtype = (
                    np.uint16 if elem == 16 else {1: np.float32, 10: np.float16}[elem]
                )
                data = np.zeros(shape, dtype=dtype)
            else:
                raise ValueError(f"Unknown input {v.name}")
            value = ort.OrtValue.ortvalue_from_numpy_with_onnx_type(data, elem)
            hold.extend((data, value))
            binding.bind_ortvalue_input(v.name, value)
        output_names = []
        for v in self.session.get_outputs():
            binding.bind_output(v.name)
            output_names.append(v.name)
        start = time.perf_counter()
        self.session.run_with_iobinding(binding)
        elapsed = time.perf_counter() - start
        outputs = binding.get_outputs()
        hidden = to_float(outputs[output_names.index("hidden_states")])
        return hidden, elapsed


def devices_for(deployment):
    import onnxruntime as ort

    deployment = Path(deployment).resolve()
    _DLL_DIRS.append(os.add_dll_directory(str(deployment)))
    os.environ["PATH"] = str(deployment) + os.pathsep + os.environ["PATH"]
    os.environ["RYZEN_AI_INSTALLATION_PATH"] = str(deployment.parent)
    dll = deployment / "onnxruntime_providers_ryzenai.dll"
    # LM and vision share the registered library in a single process.
    if not any(
        d.ep_name == "RyzenAILightExecutionProvider" for d in ort.get_ep_devices()
    ):
        ort.register_execution_provider_library(
            "RyzenAILightExecutionProvider", str(dll)
        )
    found = [
        d
        for d in ort.get_ep_devices()
        if d.ep_name == "RyzenAILightExecutionProvider"
        and d.device.type == ort.OrtHardwareDeviceType.NPU
    ]
    if not found:
        raise RuntimeError("Ryzen AI NPU execution provider unavailable: no NPU device")
    return found, dll


class Vision:
    def __init__(self, folder, deployment=None, threads=8):
        import onnxruntime as ort

        global _SESSION_ACTIVE
        _SESSION_ACTIVE = True
        self.folder = Path(folder).resolve()
        dev, dll = devices_for(deployment or DEPLOYMENT)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.add_provider_for_devices(dev, {"model_name": "LLM_VISION"})
        so.add_session_config_entry("model_name", "LLM_VISION")
        so.add_session_config_entry("dd_cache", "cache")
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        so.register_custom_ops_library(str(dll))
        old = Path.cwd()
        try:
            os.chdir(self.folder)
            self.session = ort.InferenceSession("replaced.onnx", so)
        finally:
            os.chdir(old)
        _SESSIONS.append(self.session)
        assert "pad_index" in {i.name for i in self.session.get_inputs()}

    def run(self, pixels, grid):
        import numpy as np

        start = time.perf_counter()
        pad = copy_index(len(pixels))
        self.last_shape = len(pad)
        old = Path.cwd()
        try:
            os.chdir(self.folder)
            result = self.session.run(
                None,
                {
                    "pixel_values": np.ascontiguousarray(pixels, np.float32),
                    "image_grid_thw": np.ascontiguousarray(grid, np.int64),
                    "pad_index": pad,
                },
            )[0]
        finally:
            os.chdir(old)
        elapsed = time.perf_counter() - start
        if not np.isfinite(result).all() or result.shape != (len(pixels) // 4, 2560):
            raise RuntimeError(f"Invalid vision output: {result.shape}")
        return np.asarray(result, np.float32), elapsed


def _exit_with_sessions():
    if _SESSION_ACTIVE and os.name == "nt":
        leave(_EXIT_CODE)


atexit.register(_exit_with_sessions)

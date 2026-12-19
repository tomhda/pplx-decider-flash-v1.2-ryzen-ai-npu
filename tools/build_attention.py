"""Rebuild the bundled x64 CPU attention and gate operators in the SDK environment."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from onnx import helper as h, TensorProto
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pplx_decider_npu.attention import LIBRARY


def tile_graph():
    """Output a small single-threaded CPU graph to embed in the DLL."""
    def matrix(name, rows):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, [rows, 256])

    graph = h.make_graph(
        [
            h.make_node("Gemm", ["q", "k"], ["scores"], alpha=0.0625, transB=1),
            h.make_node("Softmax", ["scores"], ["prob"], axis=-1),
            h.make_node("MatMul", ["prob", "v"], ["out"]),
        ],
        "attention",
        [matrix("q", "rows"), matrix("k", "length"), matrix("v", "length")],
        [matrix("out", "rows")],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 21)], ir_version=10)


def compiler_environment():
    if os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64" and shutil.which("cl.exe"):
        return dict(os.environ)
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not finder.is_file():
        raise RuntimeError("Install Visual Studio C++ x64 Build Tools with a Windows SDK")
    vs = subprocess.check_output(
        [finder, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath", "-utf8"], encoding="utf-8",
    ).strip()
    setup = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
    if not vs or not setup.is_file():
        raise RuntimeError("Visual Studio x64 C++ tools not found")
    # Capture the compiler environment only for the build subprocess.
    out = subprocess.check_output(
        'cmd.exe /d /u /c call "%PPLX_VCVARS%" >nul && set',
        env=dict(os.environ, PPLX_VCVARS=str(setup)),
    ).decode("utf-16le")
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("="))


def build():
    headers = Path(ort.__file__).resolve().parent / "include/onnxruntime/core/session"
    if not (headers / "onnxruntime_cxx_api.h").is_file():
        raise RuntimeError("Run this script with the Ryzen AI 1.9.0 SDK Python")
    env = compiler_environment()
    path = next(value for key, value in env.items() if key.upper() == "PATH")
    compiler = shutil.which("cl.exe", path=path)
    if not compiler:
        raise RuntimeError("Cannot find the MSVC compiler")
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LIBRARY.parent) as tmp:
        work = Path(tmp)
        data = tile_graph().SerializeToString()
        (work / "tile_model.inc").write_text(",".join(map(str, data)), encoding="ascii")
        subprocess.run(
            [compiler, "/nologo", "/utf-8", "/std:c++17", "/EHsc", "/arch:AVX2", "/O2",
             "/LD", "/MD", f"/I{headers}", f"/I{work}", str(ROOT / "native/tiled_gqa.cpp"),
             f"/Fe:{LIBRARY.name}", "/link", "/Brepro"],
            env=env, cwd=work, check=True,
        )
        (work / LIBRARY.name).replace(LIBRARY)
    print(f"Built {LIBRARY} for ONNX Runtime {ort.__version__}")


if __name__ == "__main__":
    build()

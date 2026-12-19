"""CPU regressions for vision completion, provider setup and the direct example."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pplx_decider_npu import runtime


class RuntimeTest(unittest.TestCase):
    def test_completed_vision_and_invalid_outputs(self):
        vision = runtime.Vision.__new__(runtime.Vision)
        vision.folder = ROOT
        vision.session = Mock()
        pixels = np.zeros((4, 8), np.float32)
        grid = np.array([[1, 2, 2]], np.int64)
        vision.session.run.return_value = [np.ones((1, 2560), np.float32)]
        with patch.object(runtime.time, "perf_counter", side_effect=[0.0, 4.0]):
            result, seconds = vision.run(pixels, grid)
        self.assertEqual(seconds, 4.0)
        self.assertEqual(result.shape, (1, 2560))
        self.assertEqual(vision.last_shape, 1024)
        for invalid in (np.zeros((2, 2560)), np.full((1, 2560), np.nan)):
            with self.subTest(shape=invalid.shape):
                vision.session.run.return_value = [invalid]
                with self.assertRaisesRegex(RuntimeError, "Invalid vision output"):
                    vision.run(pixels, grid)

    def test_shared_provider_registration_retains_directory_handles(self):
        device = SimpleNamespace(
            ep_name="RyzenAILightExecutionProvider", device=SimpleNamespace(type="npu")
        )
        ort = Mock()
        ort.OrtHardwareDeviceType.NPU = "npu"
        ort.get_ep_devices.side_effect = [[], [device], [device], [device]]
        handles = [Mock(), Mock()]
        with patch.dict(sys.modules, onnxruntime=ort), patch.dict(os.environ), patch.object(
            runtime, "_DLL_DIRS", []
        ), patch.object(os, "add_dll_directory", side_effect=handles):
            first = runtime.devices_for(ROOT)
            second = runtime.devices_for(ROOT)
            self.assertEqual(first, second)
            self.assertEqual(first[0], [device])
            self.assertEqual(runtime._DLL_DIRS, handles)
            ort.register_execution_provider_library.assert_called_once_with(
                "RyzenAILightExecutionProvider",
                str(ROOT / "onnxruntime_providers_ryzenai.dll"),
            )
            self.assertEqual(os.environ["RYZEN_AI_INSTALLATION_PATH"], str(ROOT.parent))


class ExampleTest(unittest.TestCase):
    def test_direct_decide_and_logits_with_local_images(self):
        spec = importlib.util.spec_from_file_location("direct_example", ROOT / "examples/decide.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = {"model_path": "checkpoint", "parts_path": "parts", "deployment": "deployment"}
        response = {"answers": {"q": 0.25}}
        for logits, fast in ((False, False), (True, False), (False, True), (True, True)):
            decider = Mock()
            decider.decide.return_value = response
            decider.logits.return_value = [{"q": [0.0, 1.0]}]
            arguments = ["decide.py", "request.json", "--image", "first.png", "--image", "second.png"]
            if logits:
                arguments.append("--logits")
            if fast:
                arguments.append("--fast-prefill")
            with patch.object(sys, "argv", arguments), patch.object(
                Path, "read_text", side_effect=[json.dumps(config), '{"questions":{}}']
            ), patch.object(module.NpuDecider, "from_pretrained", return_value=decider) as create:
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    module.main()
            request = {"questions": {}, "images": ["first.png", "second.png"]}
            create.assert_called_once_with("checkpoint", parts="parts", deployment="deployment", fast_prefill=fast)
            if logits:
                decider.logits.assert_called_once_with([request])
                decider.decide.assert_not_called()
                self.assertEqual(json.loads(output.getvalue()), [{"q": [0.0, 1.0]}])
            else:
                decider.decide.assert_called_once_with(request)
                decider.logits.assert_not_called()
                self.assertEqual(json.loads(output.getvalue()), response)


if __name__ == "__main__":
    unittest.main()

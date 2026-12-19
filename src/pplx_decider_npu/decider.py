"""Official Decider request/response protocol backed by Ryzen AI 1.9.0."""

from __future__ import annotations
from collections import OrderedDict
import hashlib
import json
import math
import string
from pathlib import Path
import time
import types

from .fusion import language_model
from .protocol_loader import protocol
from .runtime import _NPU_LOCK


class NpuDecider:
    @classmethod
    def from_pretrained(
        cls,
        checkpoint,
        *,
        parts,
        deployment=None,
        max_length=4096,
        max_pixels=None,
        cpu_threads=8,
        cache_size=8,
        tiled_attention=True,
        partial_fusion=False,
        fast_prefill=False,
    ):
        return cls(
            checkpoint,
            parts=parts,
            deployment=deployment,
            max_length=max_length,
            max_pixels=max_pixels,
            cpu_threads=cpu_threads,
            cache_size=cache_size,
            tiled_attention=tiled_attention,
            partial_fusion=partial_fusion,
            fast_prefill=fast_prefill,
        )

    @staticmethod
    def validate_limits(max_length, max_pixels):
        if (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or not 1 <= max_length <= 4096
        ):
            raise ValueError("max_length must be an integer between 1 and 4096")
        if max_pixels is not None and (
            isinstance(max_pixels, bool)
            or not isinstance(max_pixels, int)
            or not 1 <= max_pixels <= 2097152
        ):
            raise ValueError(
                "max_pixels must be an integer between 1 and 2097152 (8192 patches)"
            )

    def __init__(
        self,
        checkpoint,
        *,
        parts,
        deployment=None,
        max_length=4096,
        max_pixels=None,
        cpu_threads=8,
        cache_size=8,
        tiled_attention=True,
        partial_fusion=False,
        fast_prefill=False,
    ):
        self.validate_limits(max_length, max_pixels)
        if not isinstance(tiled_attention, bool) or not isinstance(partial_fusion, bool):
            raise ValueError("tiled_attention and partial_fusion must be booleans")
        if not isinstance(fast_prefill, bool):
            raise ValueError("fast_prefill must be a boolean")
        if fast_prefill and (partial_fusion or not tiled_attention):
            raise ValueError("Fast prefill requires tiled attention and the standard NPU graph")
        self.fast_prefill = fast_prefill
        if (
            isinstance(cache_size, bool)
            or not isinstance(cache_size, int)
            or cache_size < 0
        ):
            raise ValueError("cache_size must be a nonnegative integer")
        if (
            isinstance(cpu_threads, bool)
            or not isinstance(cpu_threads, int)
            or cpu_threads < 1
        ):
            raise ValueError("cpu_threads must be a positive integer")
        threads = cpu_threads
        lm_folder = Path(parts).resolve() / "language-npu"
        vision_folder = Path(parts).resolve() / "vision-npu"
        lm_model = language_model(lm_folder, partial_fusion)
        import torch
        from transformers import AutoProcessor, AutoConfig, Qwen3_5Model
        from safetensors import safe_open
        from . import runtime
        from .runtime import Vision

        self.deployment = Path(deployment or runtime.DEPLOYMENT).resolve()
        self.lock = _NPU_LOCK
        torch.set_num_threads(threads)
        self.threads = threads
        self.checkpoint = Path(checkpoint)
        self.max_length = max_length
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.protocol = protocol(checkpoint)
        self.config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True)
        self.decision = json.loads(
            (self.checkpoint / "decision_config.json").read_text(encoding="utf-8")
        )
        self.temperature = float(self.decision["temperature"])
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid saved temperature")
        if (
            self.decision.get("attention_mode") != "noncausal_full_attention"
            or self.decision.get("pooling", "last") != "last"
        ):
            raise ValueError("Expected noncausal full attention and last pooling")
        if (
            json.loads((self.checkpoint / "joint_config.json").read_text())
            != self.protocol.PROTOCOL
        ):
            raise ValueError("Unsupported joint readout protocol")
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), local_files_only=True
        )
        self.processor.tokenizer.padding_side = "left"
        self.max_pixels = (
            max_pixels
            if max_pixels is not None
            else int(self.decision.get("max_pixels") or self.protocol.LEGACY_MAX_PIXELS)
        )
        self.validate_limits(max_length, self.max_pixels)
        self.processor.image_processor.size = {
            "shortest_edge": self.protocol.MIN_PIXELS,
            "longest_edge": self.max_pixels,
        }
        self.encoder = self.protocol.Encoder(self.processor, self.decision["codes"])
        if len(self.decision["codes"]) != self.protocol.MAX_OPTIONS or any(
            self.processor.tokenizer.encode(code, add_special_tokens=False) != [token]
            for code, token in zip(
                self.decision["codes"], self.decision["token_ids"], strict=True
            )
        ):
            raise ValueError("Answer codes differ from the tokenizer")
        if any(
            not set(code) <= set(string.ascii_uppercase)
            for code in self.decision["codes"]
        ):
            raise ValueError("Unexpected answer codes")
        # Only position-index methods are used; no torch backbone is constructed.
        self.rope = types.SimpleNamespace(config=self.config)
        self.rope.get_vision_position_ids = types.MethodType(
            Qwen3_5Model.get_vision_position_ids, self.rope
        )
        self.get_rope_index = Qwen3_5Model.get_rope_index
        index = json.loads(
            (self.checkpoint / "model.safetensors.index.json").read_text()
        )["weight_map"]
        key = "language_model.embed_tokens.weight"
        with safe_open(
            str(self.checkpoint / index[key]), framework="pt", device="cpu"
        ) as f:
            self.embedding = f.get_tensor(key)
        with safe_open(
            str(self.checkpoint / "readout.safetensors"), framework="pt", device="cpu"
        ) as f:
            self.readout = f.get_tensor("weight").float()
        with self.lock:
            self.mutex = runtime.Mutex()
            # Configure and validate the language graph before either session
            # registers the shared execution provider.
            session, device, self.lm_config = runtime.npu_session(
                lm_model, threads, deployment=self.deployment,
                tiled_attention=tiled_attention, fast_prefill=fast_prefill,
            )
            self.vision = Vision(vision_folder, self.deployment, threads)
            self.runner = runtime.Runner(session, device, folder=lm_folder)
        self.last = []

    def clear_image_cache(self):
        with self.lock:
            self.cache.clear()

    def plan(self, request):
        chunks = self.encoder.plan(request, self.max_length)
        for chunk in chunks:
            if chunk.image_grid_thw is not None:
                for grid in chunk.image_grid_thw.tolist():
                    patches = math.prod(grid)
                    if patches > 8192:
                        raise ValueError(
                            f"Processed image needs {patches} patches; the NPU limit is 8192"
                        )
        return chunks

    def warmup(self):
        from PIL import Image

        request = {"state": "Warmup.", "questions": {"visible": {"type": "noul"}}}
        self.decide(request)
        self.decide({**request, "images": [Image.new("RGB", (256, 256), "white")]})

    def _features(self, chunk):
        import numpy as np

        pieces = []
        elapsed = 0.0
        hits = []
        shapes = []
        cursor = 0
        for grid in chunk.image_grid_thw.numpy():
            n = int(np.prod(grid))
            pixel = chunk.pixel_values[cursor : cursor + n].numpy()
            cursor += n
            key = hashlib.sha256(np.ascontiguousarray(pixel).tobytes()).hexdigest()
            # Include grid in the key: identical patches with another layout have other positions.
            key = (key, tuple(grid.tolist()))
            if key in self.cache:
                result = self.cache.pop(key)
                self.cache[key] = result
                hits.append(True)
            else:
                result, seconds = self.vision.run(pixel, grid.reshape(1, 3))
                elapsed += seconds
                hits.append(False)
                if self.cache_size:
                    self.cache[key] = result
                    while len(self.cache) > self.cache_size:
                        self.cache.popitem(last=False)
            pieces.append(result)
            shapes.append(next(s for s in (1024, 4096, 8192) if s >= n))
        return np.concatenate(pieces), elapsed, hits, shapes

    def _execute(self, requests):
        import numpy as np
        import torch

        batch = list(requests)
        records = []
        # Validate/plan every request before forwarding, as the official implementation does.
        plans = []
        preps = []
        for request in batch:
            start = time.perf_counter()
            plans.append(self.plan(request))
            preps.append(time.perf_counter() - start)
        for request, chunks, prep in zip(batch, plans, preps, strict=True):
            start = time.perf_counter()
            logits = {}
            details = []
            vision_seconds = language_seconds = 0.0
            for chunk in chunks:
                ids = chunk.input_ids.reshape(1, -1)
                with torch.no_grad():
                    embeds = torch.nn.functional.embedding(ids, self.embedding).float()
                cache_hits = []
                shapes = []
                if chunk.pixel_values is not None:
                    features, seconds, cache_hits, shapes = self._features(chunk)
                    vision_seconds += seconds
                    image_mask = ids == self.config.image_token_id
                    if int(image_mask.sum()) != len(features):
                        raise ValueError("Image token/feature count mismatch")
                    embeds[image_mask] = torch.from_numpy(features)
                    positions, _ = self.get_rope_index(
                        self.rope,
                        ids,
                        mm_token_type_ids=chunk.mm_token_type_ids.reshape(1, -1),
                        image_grid_thw=chunk.image_grid_thw,
                        attention_mask=torch.ones_like(ids),
                    )
                else:
                    positions = (
                        torch.arange(chunk.length).reshape(1, 1, -1).expand(3, 1, -1)
                    )
                arrays = {
                    "inputs_embeds": embeds.numpy(),
                    "position_ids": positions.numpy(),
                    "attention_mask": np.ones((1, chunk.length), np.int64),
                }
                markers = chunk.markers.numpy()
                if self.fast_prefill:
                    from .fast_prefill import marker_rows

                    arrays["marker_rows"] = marker_rows(markers, chunk.length)
                hidden, seconds = self.runner.run(arrays)
                language_seconds += seconds
                rows = len(arrays["marker_rows"]) if self.fast_prefill else chunk.length
                if (
                    hidden.shape != (1, rows, 2560)
                    or not np.isfinite(hidden).all()
                ):
                    raise RuntimeError("Invalid LM output")
                marker_hidden = hidden[0, :len(markers)] if self.fast_prefill else hidden[0, markers]
                with torch.inference_mode():
                    raw = (torch.from_numpy(marker_hidden) @ self.readout.T).numpy()
                for i, (key, count) in enumerate(
                    zip(chunk.keys, chunk.counts, strict=True)
                ):
                    logits[key] = raw[i, :count].tolist()
                details.append(
                    {
                        "chunk": chunk,
                        "position_ids": positions.numpy(),
                        "marker_hidden": marker_hidden,
                        "cache_hits": cache_hits,
                        "npu_shapes": shapes,
                    }
                )
            total = time.perf_counter() - start + prep
            records.append(
                {
                    "request": request,
                    "chunks": chunks,
                    "logits": logits,
                    "details": details,
                    "seconds": {
                        "preprocess": prep,
                        "vision": vision_seconds,
                        "language": language_seconds,
                        "other": total - prep - vision_seconds - language_seconds,
                        "forward": total - prep,
                        "total": total,
                    },
                }
            )
        return records

    def _respond(self, record, temperature=None):
        import torch

        scale = self.temperature if temperature is None else float(temperature)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Temperature must be positive and finite")
        probabilities = {
            k: (torch.tensor(v, dtype=torch.float32) / scale).softmax(-1).tolist()
            for k, v in record["logits"].items()
        }
        response = {
            "answers": {
                k: self.protocol.answer(record["request"]["questions"][k], p)
                for k in record["request"]["questions"]
                for p in [probabilities[k]]
            },
            "usage": {
                "input_tokens": sum(c.length for c in record["chunks"]),
                "output_tokens": 0,
                "sequences": len(record["chunks"]),
            },
        }
        record["probabilities"] = probabilities
        record["response"] = response
        return response

    def decide(self, requests, *, temperature=None):
        scale = self.temperature if temperature is None else float(temperature)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Temperature must be positive and finite")
        single = isinstance(requests, dict)
        with self.lock:
            self.last = self._execute([requests] if single else requests)
            result = [self._respond(r, scale) for r in self.last]
        return result[0] if single else result

    def logits(self, requests):
        with self.lock:
            self.last = self._execute(requests)
            return [r["logits"] for r in self.last]

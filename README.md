# pplx-decider-flash-v1.2 on the AMD Ryzen AI NPU

AMD Ryzen AI NPU (XDNA 2) port of [perplexity-ai/pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2), Perplexity's 4B decision model for typed questions (choice, yes/no and score) about text and images. It takes the official request format on Windows, through a Python class with the official `decide` and `logits` methods and through a local HTTP server. The language model and the vision encoder run on the NPU with Ryzen AI Software 1.9.0; the attention of the eight full-attention layers runs on the CPU.

This repository holds the setup, conversion and serving scripts. `setup.ps1` downloads the official model, and `convert.ps1` builds the NPU parts from it and from the vision encoder export in [amd/Qwen3.5_4B_rai_1.9.0_npu](https://huggingface.co/amd/Qwen3.5_4B_rai_1.9.0_npu).

## What runs where

| Stage | Runs on | Precision and shape |
|---|---|---|
| Request encoding | CPU | The official `Encoder` and `answer` from the checkpoint's `source/src/pplx_decider/protocol.py`: validation, prompt, image preprocessing and question splitting |
| Vision encoder | NPU and CPU | The first convolution, 24 blocks and merger run as one NPU node with bfp16 weights. Position interpolation and rotary cos/sin run on the CPU. Images are padded to 1,024, 4,096 or 8,192 patches with copies of their own 2×2 patch groups |
| Language model | NPU and CPU | int4, blocks of 128, k_quant. The NPU runs the projections, MLPs, Gated DeltaNet convolution and linear attention, and most normalizations. The CPU runs the attention of the eight full-attention layers (ONNX Runtime `GroupQueryAttention`, noncausal), the first normalization and the decay calculations. Up to 4,096 tokens per sequence |
| Embeddings and readout | CPU | The official BF16 token embeddings. The official readout (255 × 2,560) in float32 at each `<|fim_suffix|>` marker, then the saved temperature and a softmax over the question's valid options |

Full attention is noncausal over the whole sequence and the Gated DeltaNet layers stay causal, as the checkpoint specifies. Every sequence is one prefill from zero convolution and recurrent state, with no KV cache. The language model graph ends at the final normalization; it has no vocabulary head and no decode branch.

The features of the last eight images are kept, keyed by the SHA256 of the pixel values and the patch grid. Several requests about one image run the vision encoder once.

## Verified configuration

| | |
|---|---|
| Processor | AMD Ryzen AI 7 PRO 350, 8 cores and 16 logical processors |
| Memory | 32 GB |
| OS | Windows 11 Home, build 26300 |
| NPU driver | 32.0.20102.4480 |
| Ryzen AI Software | 1.9.0 |
| NPU power mode | Default |
| Power source | AC |

## Install

- [Ryzen AI Software 1.9.0 and its NPU driver](https://ryzenai.docs.amd.com/en/latest/inst.html). The installer creates a Python venv, whose default location is `C:\Program Files\RyzenAI\ryzen-ai-1.9.0`. The server and the Python class run in that venv.
- Miniforge or another conda installation, for the conversion environment.
- About 20 GB of free SSD space. See [Disk](#disk).

In a copy of this repository:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -WithConvert
powershell -NoProfile -ExecutionPolicy Bypass -File .\convert.ps1
```

`setup.ps1 -WithConvert` performs four steps.

1. Checks the packages of the Ryzen AI 1.9.0 venv (PyTorch, Transformers, ONNX Runtime with the Ryzen AI provider 1.9.0 and their dependencies) and the SDK's `deployment` folder. Setup installs nothing into the SDK venv. The default Python is `C:\Program Files\RyzenAI\ryzen-ai-1.9.0\Scripts\python.exe`; the default deployment folder is `C:\Program Files\RyzenAI\1.9.0\deployment`.
2. Downloads the official model at the full commit in `configs/example.json` into `models\pplx-decider-flash-v1.2` and verifies file sizes and SHA256 hashes against the model's `release-manifest.json`. That manifest lists outdated hashes for `README.md` and `tokenizer.json`; `configs/example.json` pins the hashes of the two files at that commit.
3. Creates the conversion environment in `.envs\pplx-npu-convert`: Python 3.12.16, CPU PyTorch 2.15.0, torchvision 0.29.2 and `environments/convert.txt`, which includes the PyPI `onnxruntime-genai==0.14.1` model builder.
4. Writes `configs/local.json`.

`convert.ps1` builds the NPU parts in `parts\`. It takes 20 minutes on the verified machine. See [Conversion](#conversion).

| Option of `setup.ps1` | Effect |
|---|---|
| `-ModelPath`, `-PartsPath` | Folders for the official model and the parts. An existing model folder is checked and completed |
| `-RyzenPython`, `-Deployment` | The SDK venv's `Scripts\python.exe` and the SDK's `deployment` folder in another location |
| `-WithConvert` | Creates the conversion environment |

### Disk

| | Size |
|---|---:|
| Official model (perplexity-ai/pplx-decider-flash-v1.2) | 9.10 GB |
| NPU parts | 2.66 GB |
| Conversion environment | 1.15 GB |

The repository folder takes up to 19.1 GB while `convert.ps1` runs and 13.1 GB afterwards.

## Start the server

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1
```

`serve.ps1` starts one process in the SDK venv. It loads the language model and the vision encoder, sends a text and an image warm-up, and prints `pplx-decider-flash-v1.2 ready on http://127.0.0.1:8742/v1/decide` 16 to 17 seconds after the start. The server listens on 127.0.0.1 only and answers one request at a time. Ctrl-C stops it. The environment variable `PORT` selects another port.

## Requests

The request and response formats are the official ones. See [Request schema](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2#request-schema).

| Route | Body | Response |
|---|---|---|
| `POST /v1/decide` | One request, or an array of requests | One response, or an array in the same order. `?temperature=<t>` replaces the saved temperature |
| `POST /v1/logits` | An array of requests | For each request, the readout logits of each question's valid options, before temperature |
| `GET /health` | | `{"status": "ok", ...}` |

```powershell
Invoke-RestMethod -Method Post -ContentType 'application/json' -InFile .\examples\text.json http://127.0.0.1:8742/v1/decide | ConvertTo-Json -Depth 8
python examples\request.py examples\screen.json --image C:\path\to\screenshot.png
```

[examples/text.json](examples/text.json) is the request of the official model card: one choice, one yes/no and one score question about a message.

```json
"answers": {
  "team": {"type": "choice", "choice": "support",
           "probabilities": {"billing": 0.003, "support": 0.995, "sales": 0.003}, "confidence": 0.992},
  "urgent": {"type": "noul", "noul": 0.813},
  "frustration": {"type": "score", "score": 1.215, "legend": {"0": "calm", "1": "mildly annoyed", "2": "frustrated", "3": "angry"},
                  "probabilities": {"0": 0.174, "1": 0.458, "2": 0.346, "3": 0.022}, "confidence": 0.437}
},
"usage": {"input_tokens": 181, "output_tokens": 0, "sequences": 1}
```

The answers above are rounded. The request took 0.7 seconds.

`examples/request.py` uses only the Python standard library, encodes image files as data URIs and prints the status, time and response.

Invalid JSON is answered with 400. A request that does not follow the schema, a question that does not fit one sequence and a temperature that is not positive and finite are answered with 422. The body is `{"error": {"type": ..., "message": ...}}`.

### Python

```powershell
& 'C:\Program Files\RyzenAI\ryzen-ai-1.9.0\Scripts\python.exe' examples\decide.py examples\text.json
```

[examples/decide.py](examples/decide.py) reads `configs/local.json` and calls the class directly:

```python
from pplx_decider_npu import NpuDecider

decider = NpuDecider.from_pretrained(model_path, parts=parts_path, deployment=deployment)
response = decider.decide(request)             # one request, or a list of requests
logits = decider.logits([request])
```

| Argument of `from_pretrained` | Default | |
|---|---|---|
| `checkpoint` | | The folder of the official model |
| `parts` | | The folder that holds `language-npu` and `vision-npu` |
| `deployment` | `C:\Program Files\RyzenAI\1.9.0\deployment` | The SDK's `deployment` folder |
| `max_length` | 4,096 | Tokens per sequence, 1 to 4,096 |
| `max_pixels` | 1,638,400, as saved in the checkpoint | Pixels per image after resizing, up to 2,097,152 |
| `cpu_threads` | 8 | Threads of PyTorch and ONNX Runtime |
| `cache_size` | 8 | Images whose features are kept; 0 keeps none |

`decide`, `logits` and `warmup` take and return what the official `Decider` methods do. Invalid requests raise the official `RequestError` and `LengthError`. One process holds the NPU: a second process that creates an `NpuDecider` stops with an error.

A process that holds an NPU session crashes in the NPU runtime during normal interpreter shutdown, so the package flushes stdout and stderr and ends the process with `TerminateProcess` at exit.

### Sequence length

A sequence takes up to 4,096 tokens. A request that needs more is split by the official rule: its questions are halved, recursively, and every sequence keeps the full state and images. `usage.sequences` reports the number of sequences. A single question that does not fit raises `LengthError`; inputs are never truncated. A 1280×800 screenshot with 12 questions takes 1,545 tokens, and a 1920×1080 screenshot 2,135.

### Images

An image takes up to 8,192 patches after resizing, which is 2,097,152 pixels. The default `max_pixels` of 1,638,400 stays within it.

## Measured

On the verified machine, one request at a time, by calling `NpuDecider.decide` in one process with `KMP_BLOCKTIME=0`, as `serve.ps1` and `examples/decide.py` set it. The reference is the official `Decider` on the CPU with BF16 weights (PyTorch 2.15.0, transformers 5.19.0, 8 threads).

The test set has 100 screenshots with 12 questions each: 11 public web pages at 1280×800 and 1920×1080, and 78 office and IT tool screens that are not published. 1,105 of the 1,200 questions have a defined correct answer. Four text requests add 12 questions. A joint request holds the 12 questions of a screenshot; one question per request sends each question alone with the screenshot, which the [official model card](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2#when-to-group-questions) recommends as the default.

| Correct answers | 1280×800 | 1920×1080 | Office and IT tools | Total |
|---|---:|---:|---:|---:|
| Reference, joint requests | 126/126 | 126/126 | 822/853 | 1,074/1,105 |
| NPU, joint requests | 124/126 | 126/126 | 808/853 | 1,058/1,105 |
| NPU, one question per request | 125/126 | 123/126 | 828/853 | 1,076/1,105 |

- In joint requests, the NPU chooses the same option as the reference in 196 of 205 choice questions and gives a probability on the same side of 0.5 in 958 of 1,004 yes/no questions. The yes/no probabilities differ by 0.016 at the median and by 0.169 at the 90th percentile.
- With the reference's image features given to the NPU language model, joint requests get 1,056 correct. The difference from the reference comes from the int4 language model on the NPU; the NPU vision encoder does not lower the total.
- 23 questions are correct in the reference and wrong in the NPU's joint requests. All are yes/no questions, the reference's probability is between 0.2 and 0.8 in 22 of them, and 20 are correct on the NPU with one question per request.
- The reference ran the full set as joint requests.

| Time per request, median | Text | 1280×800 | 1920×1080 | Office and IT tools |
|---|---:|---:|---:|---:|
| Tokens in a joint request | 142–679 | 1,545 | 2,135 | 1,649–1,697 |
| Reference, joint request | 3.4 s | 28.9 s | 52.1 s | 43.0 s |
| NPU, joint request | 0.98 s | 3.4 s | 6.0 s | 4.8 s |
| NPU, one question per request | 0.40 s | 2.3 s | 3.6 s | 2.4 s |
| NPU, the 12 requests of one screenshot | | 28.3 s | 45.3 s | 30.3 s |

- A joint request at 1280×800 spends 0.61 s in the vision encoder and 2.75 s in the language model; at 1920×1080, 1.78 s and 4.10 s. With one question per request, the vision encoder runs for the first of the 12 requests of a screenshot.
- The language model takes 0.58 s for 181 tokens, 2.20 s for 1,108, 3.02 s for 1,545, 4.65 s for 2,135 and 11.2 s for 4,087. In an ONNX Runtime profile of the 1,545-token sequence, the CPU attention is about a fifth of the operator time.
- These measurements use the Default NPU power mode.

| Memory, working set | |
|---|---:|
| NPU, joint requests, highest | 5.65 GiB |
| NPU, one question per request, highest | 5.40 GiB |
| Reference, highest | 9.93 GiB |

With parts built by `convert.ps1`, 46 requests of the test set (10 joint requests and 36 with one question) gave the same logits as in the runs above. A second build, from a fresh clone of this repository with a new conversion environment, gave the same responses as the first, to the last digit, for `examples/text.json` and for `examples/screen.json` with a 1280×800 screenshot.

## Differences from the official implementation

- **Runtime.** ONNX Runtime with the Ryzen AI execution provider in place of the PyTorch backbone, in one process and one sequence at a time. The official `device`, `fast` and batching options do not apply. The HTTP server belongs to this repository.
- **Precision.** int4 k_quant, blocks of 128, for the linear weights of the language model. Export uses the PyPI ONNX Runtime GenAI 0.14.1 builder, with 129 normalization and decay tensors restored in float32 before export. The official weights are BF16.
- **Attention.** The full-attention layers are noncausal, as in the official implementation, and run on the CPU. The NPU attention operator of Ryzen AI 1.9.0 computes causal attention whatever its `causal` attribute says, so the conversion leaves attention out of the NPU operators.
- **Sequence length.** 4,096 tokens per sequence, against the official default of 262,144. Requests are split at that length.
- **Images.** Up to 8,192 patches per image.
- **Vision encoder.** Converted from `vision.onnx` of [amd/Qwen3.5_4B_rai_1.9.0_npu](https://huggingface.co/amd/Qwen3.5_4B_rai_1.9.0_npu), with its 297 weight tensors replaced by the checkpoint's; 230 of them differ from AMD's export. Copy padding reduces the effect of unmasked padding; rotary frequencies use the reference float32 values.
- **Image features.** Kept for the last eight images. The official implementation encodes the image of every request.

## Conversion

`convert.ps1` runs these stages in order, in the conversion environment and the SDK venv.

| Stage | Time | Highest working set |
|---|---:|---:|
| Language model export (int4, blocks of 128, k_quant, no vocabulary head) | 13.5 min | 13.5 GiB |
| `model_generate --npu --eager`, then noncausal attention | 1.8 min | 5.7 GiB |
| Vision weights replaced and read back | 0.2 min | 5.3 GiB |
| `onnx_utils optimize ... vit`, then copy padding | 0.8 min | 4.1 GiB |
| First NPU sessions, cache constants removed, sessions reloaded with one text and one image request | 0.9 min | 3.7 GiB |
| Path check of every file | 2.3 min | |

The script downloads the pinned `vision.onnx` and checks its SHA256. It exports the language model with `exclude_lm_head=true exclude_embeds=true int4_block_size=128 int4_algo_config=k_quant` and converts it with Ryzen AI 1.9.0 `model_generate --npu --eager --extra_options exclude=gqo no_prune_logits max_seq_len=4096`. Its temporary output path contains `qwen3_5`, which selects the matching NPU kernels. The eight `GroupQueryAttention` nodes that stay on the CPU get `causal=0`. The final folders are `language-npu` and `vision-npu`, 2.66 GB in 22 files with a SHA256 manifest.

`tools/convert/rai_patch190/` applies two process-local fixes: absorb the casts around the CPU convolution and normalization, and disable BiasGelu fusion in vision preprocessing. Installed SDK files are unchanged. The export uses the PyPI 0.14.1 builder; `-Builder` accepts another `models` folder of that builder.

The export runs ONNX Runtime's k_quant in chunks of 16,384 groups of 128 weights. Each group is quantized on its own, so the result is bit-identical to the unchunked function.

The script creates the first NPU session of the language model and of the vision encoder with relative model and cache paths, so the `dd_metastate_*` files that the NPU runtime writes do not hold the path of the machine. `tools/check_paths.py` scans every file, including binary state files and ZIP members, for absolute paths.

Two runs of the script gave 21 files of the same sizes, 15 of them with the same SHA256, among them every weight file and compiled constant file. `language-npu/model.onnx` held the same nodes and initializers, with its value information in another order. The vision cache's description and the four `dd_metastate_*.state` and `.meta` files differ because the NPU runtime writes them differently in every first session.

`-Out` selects another destination folder; the script does not write into an existing folder. `-ConvertPython`, `-RyzenPython`, `-Deployment`, `-ModelPath` and `-VisionSource` replace the values of `configs/local.json`. To serve parts in another folder, run setup with `-PartsPath <folder>`.

## Repository layout

| Path | Contents |
|---|---|
| `setup.ps1`, `convert.ps1`, `serve.ps1` | PowerShell entry points |
| `src/pplx_decider_npu/` | `NpuDecider`, the NPU sessions, vision padding and the HTTP server |
| `tools/convert/` | Language export, 1.9.0 conversion, noncausal attention, vision weights and graph fixes, cache creation and runtime file selection |
| `tools/download.py`, `tools/make_manifest.py`, `tools/check_paths.py` | Pinned downloads and hashes, manifests and machine-path checks |
| `tools/reference.py` | The official `Decider` on the CPU with BF16 weights, for comparison |
| `configs/example.json` | Runtime version and pinned revisions |
| `environments/convert.txt` | Pinned conversion packages |
| `examples/` | Request files, an HTTP client and a Python example |
| `tests/` | CPU tests of the request handling, limits, state handling, image cache, server routes and path check |
| `LICENSE`, `LICENSE-Apache-2.0.txt`, `NOTICE` | Script license, model license and sources |

## License

The scripts use the MIT License ([LICENSE](LICENSE)). The NPU parts that `convert.ps1` builds derive from perplexity-ai/pplx-decider-flash-v1.2 under the Apache License 2.0, which derives from Qwen/Qwen3.5-4B, Copyright 2026 Alibaba Cloud. The vision encoder also derives from AMD's Qwen3.5 export; AMD's modifications are under the MIT License, Copyright (c) 2025 Advanced Micro Devices, Inc. The Apache text is in [LICENSE-Apache-2.0.txt](LICENSE-Apache-2.0.txt). The official model files, including the request protocol code that this port imports, are downloaded from Perplexity.

This port is unofficial. See [NOTICE](NOTICE) for sources and licenses. AMD and Ryzen are trademarks of Advanced Micro Devices, Inc.

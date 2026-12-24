# pplx-decider-flash-v1.2 on the AMD Ryzen AI NPU

AMD Ryzen AI NPU (XDNA 2) port of [perplexity-ai/pplx-decider-flash-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2), Perplexity's 4B decision model for typed questions (choice, yes/no and score) about text and images. It takes the official request format on Windows, through a Python class with the official `decide` and `logits` methods and through a local HTTP server. The language model and the vision encoder run on the NPU with Ryzen AI Software 1.9.0; the attention of the eight full-attention layers runs on the CPU.

This repository contains the runtime, a prebuilt Windows x64 DLL for CPU attention and optional parallel gates, and conversion scripts. `setup.ps1` installs **3.96 GB** of model files by default, including the [ready-to-use NPU graphs](https://huggingface.co/Tomoali/pplx-decider-flash-v1.2-ryzen-ai-npu) from Hugging Face.

## What runs where

| Stage | Runs on | Precision and shape |
|---|---|---|
| Request encoding | CPU | The official `Encoder` and `answer` from the checkpoint's `source/src/pplx_decider/protocol.py`: validation, prompt, image preprocessing and question splitting |
| Vision encoder | NPU and CPU | The first convolution, 24 blocks and merger run as one NPU node with bfp16 weights. Position interpolation and rotary cos/sin run on the CPU. Images are padded to 1,024, 4,096 or 8,192 patches with copies of their own 2×2 patch groups |
| Language model | NPU and CPU | int4, blocks of 128, k_quant. The NPU runs the projections, MLPs, Gated DeltaNet convolution and linear attention, and most normalizations. The CPU runs the attention of the eight full-attention layers (tiled, noncausal), the first normalization and the decay calculations. Up to 4,096 tokens per sequence |
| Embeddings and readout | CPU | The official BF16 token embeddings. The official readout (255 × 2,560) in float32 at each `<|fim_suffix|>` marker, then the saved temperature and a softmax over the question's valid options |

Full attention is noncausal over the whole sequence and the Gated DeltaNet layers stay causal, as the checkpoint specifies. Every sequence is one prefill from zero convolution and recurrent state, with no KV cache. The language model graph ends at the final normalization and omits the vocabulary head and decode branch.

For full attention, the runtime replaces the eight CPU `GroupQueryAttention` operators in memory. Each worker processes up to 192 query rows against **all** keys and values. The first token can attend to the last. The kernel uses the original rotary tables, FP32 matrix products and softmax, and FP16 outputs. It accepts one unpadded sequence with empty past state. The ONNX files stay unchanged.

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
- About 4 GB of SSD space for inference files, plus temporary download space. See [Disk](#disk).

Extract the [Windows x64 ZIP](https://github.com/tomhda/pplx-decider-flash-v1.2-ryzen-ai-npu/releases/latest) or clone the repository. Run setup in PowerShell from that folder.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
```

Setup checks the SDK venv and deployment folder, downloads the following two pinned revisions, and writes `configs/local.json`. It uses the installed SDK environment as it is. You can then [start the server](#start-the-server).

1. The compact model in `models/pplx-decider-flash-v1.2-npu-runtime` combines the tokenizer, request protocol, configuration and readout from [Perplexity](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) with the [standalone BF16 embedding and its index](https://huggingface.co/Tomoali/pplx-decider-flash-v1.2-ryzen-ai-npu/tree/main/runtime). Setup skips both original weight shards. The embedding tensor is a byte-for-byte copy of `language_model.embed_tokens.weight` (248,320 × 2,560).
2. The [converted language model and vision encoder](https://huggingface.co/Tomoali/pplx-decider-flash-v1.2-ryzen-ai-npu) go in `parts/`. Setup verifies the pinned manifest and file hashes. Existing parts, including local conversions, are verified against their own manifest and reused.

`configs/example.json` pins the compact files and the upstream release manifest, including corrected hashes for two stale entries (`README.md` and `tokenizer.json`). The original manifest describes the **full** checkpoint. For compact installs, setup checks the standalone embedding and index in place of the original shards and index.

| Option of `setup.ps1` | Effect |
|---|---|
| `-ModelPath`, `-PartsPath` | Choose model and parts folders. A verified compact or full model can be reused offline with existing parts |
| `-RyzenPython`, `-Deployment` | The SDK venv's `Scripts\python.exe` and the SDK's `deployment` folder in another location |
| `-FullModel` | Download the full Perplexity checkpoint to `models/pplx-decider-flash-v1.2` and install or reuse the NPU parts |
| `-WithConvert` | Use the full checkpoint, prepare the conversion environment and skip downloading NPU parts. Existing parts are checked and kept |

### Upgrading an existing install

Existing configurations keep working. To use less disk space, run the new `setup.ps1` with the default model path and reuse your `parts` folder (pass `-PartsPath` if it is elsewhere). Allow 1.30 GB plus temporary space for the new folder. Check `configs/local.json` and try a request before archiving the old checkpoint. Setup never removes it. Keep the full checkpoint for [conversion](#conversion) or the official BF16 CPU reference. To keep using it for inference, pass its folder to `-ModelPath`.

### Disk

| Files | Size |
|---|---:|
| Compact model, including the BF16 embedding | 1.29 GB |
| [NPU parts](https://huggingface.co/Tomoali/pplx-decider-flash-v1.2-ryzen-ai-npu/tree/main) | 2.66 GB |
| **Default total for inference** | **3.96 GB** |
| Full checkpoint and NPU parts (`-FullModel`) | 11.76 GB |
| Optional conversion environment | 1.15 GB |

Totals use unrounded byte counts in decimal GB. The compact install saves 7.81 GB (66%) on disk. The NPU graphs and inference settings are unchanged.

On a Ryzen AI 7 PRO 350, we tested a fresh compact install with 84 questions in each mode (standard and fast prefill). The sample included 12 text questions and 12 questions per screenshot on four 1280×800 and two 1920×1080 screens. All responses, logits and probabilities matched the [recorded full-checkpoint NPU results](docs/fast-prefill.csv) for the corresponding mode (`reverse` rows). This measures output agreement, not task accuracy.

A separate synthetic 4,526-token request split into two sequences and produced identical results in both compact modes. That split test had no full-checkpoint baseline.

When rebuilding locally, the repository folder takes up to 19.1 GB during conversion and 13.1 GB afterwards. Allow about 2.1 GB of additional temporary space if you also build the experimental graph. Only 1.56 MB of additional files remain.

## Start the server

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1
```

`serve.ps1` starts one process in the SDK venv. It loads both models, warms them up with text and an image, and prints `pplx-decider-flash-v1.2 ready on http://127.0.0.1:8742/v1/decide`. The server listens on 127.0.0.1 only and answers one request at a time. Ctrl-C stops it. The environment variable `PORT` selects another port.

The default uses tiled CPU attention, the standard NPU graph and the checkpoint's image resolution limit.

| Option of `serve.ps1` | Effect for this process |
|---|---|
| `-FastPrefill` | Use [parallel CPU gates and final-layer marker queries](#fast-prefill). Requires the standard NPU graph, tiled attention and AVX-512F/BW |
| `-StandardAttention` | Use ONNX Runtime's original CPU `GroupQueryAttention` without the bundled DLL |
| `-MaxPixels 1048576` | Lower the limit from 1,638,400 pixels per image. Resizing can change answers, especially for small text |
| `-PartsPath <folder>` | Select another parts folder |
| `-PartialFusion` | Select the [experimental language graph](#experimental-partial-fusion). It can silently change results |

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
| `checkpoint` | | The compact model folder or the full official checkpoint |
| `parts` | | The folder that holds `language-npu` and `vision-npu` |
| `deployment` | `C:\Program Files\RyzenAI\1.9.0\deployment` | The SDK's `deployment` folder |
| `max_length` | 4,096 | Tokens per sequence, 1 to 4,096 |
| `max_pixels` | 1,638,400, as saved in the checkpoint | Pixels per image after resizing, up to 2,097,152 |
| `cpu_threads` | 8 | Threads of PyTorch and ONNX Runtime |
| `cache_size` | 8 | Images whose features are kept. Set to 0 to disable the cache |
| `tiled_attention` | `True` | Set to `False` for the original CPU attention operator |
| `partial_fusion` | `False` | Select the experimental graph from the same parts folder |
| `fast_prefill` | `False` | Enable the same optimizations as `serve.ps1 -FastPrefill` |

`decide`, `logits` and `warmup` take and return what the official `Decider` methods do. Invalid requests raise the official `RequestError` and `LengthError`. One process holds the NPU: a second process that creates an `NpuDecider` stops with an error.

A process that holds an NPU session crashes in the NPU runtime during normal interpreter shutdown, so the package flushes stdout and stderr and ends the process with `TerminateProcess` at exit.

### Sequence length

A sequence takes up to 4,096 tokens. A request that needs more is split by the official rule: its questions are halved, recursively, and every sequence keeps the full state and images. `usage.sequences` reports the number of sequences. A single question that does not fit raises `LengthError`; inputs are never truncated. A 1280×800 screenshot with 12 questions takes 1,545 tokens, and a 1920×1080 screenshot 2,135.

### Images

An image takes up to 8,192 patches after resizing, which is 2,097,152 pixels. The default `max_pixels` of 1,638,400 stays within it.

## Fast prefill

Use the standard 1.9.0 parts with the bundled Windows x64 DLL. No model download or conversion is needed if the parts are already installed.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1 -FastPrefill
```

For direct inference, add `--fast-prefill` to [examples/decide.py](examples/decide.py) or pass `fast_prefill=True` to [`NpuDecider.from_pretrained`](src/pplx_decider_npu/decider.py). Leave `tiled_attention=True` and `partial_fusion=False`. The runtime checks the language graph and the activation tables before inference. Omit the option to restore the default path.

* **Parallel gates.** At startup the [runtime](src/pplx_decider_npu/fast_prefill.py) evaluates the Ryzen AI SiLU and sigmoid operators on all 65,280 finite BF16 bit patterns. The [CPU kernel](native/fast_gate.h) uses the input bits to look up an activation, multiplies it by the attention output in FP32 and rounds once to BF16. The 24 SiLU gates and 8 sigmoid gates use the existing ONNX Runtime thread pool. The 32-channel beta gates stay on the NPU.
* **Final-layer attention.** The checkpoint reads one position per question. After rotary embedding in the last layer, [attention](native/tiled_gqa.cpp) uses only the queries at those markers. Every query still sees every key and value, including later tokens. The gate, output projection and final MLP use the same selected rows. For fewer than 16 markers the runtime repeats the last selected row to keep a matrix operation and discards the extra results. The input sequence, positions and question grouping stay unchanged.

### Response time with fast prefill

Each request sent 12 questions about a public screenshot to `NpuDecider.decide`. The measurements include preprocessing, vision, language inference and the answer calculations. The image cache was cleared for each request. The Ryzen AI 7 PRO 350 used AC power, Default NPU mode and eight CPU threads on Windows 11 with Ryzen AI Software 1.9.0 (2026-12-19).

| Median per screenshot | Default | Fast prefill | Change | Faster screens |
|---|---:|---:|---:|---:|
| 1280×800, separate processes | 3.224 s | 3.305 s | +2.5% | 4/11 |
| 1280×800, alternating order | 3.350 s | 3.120 s | -6.9% | 10/11 |
| 1280×800, reversed order | 3.329 s | 3.099 s | -6.9% | 11/11 |
| 1920×1080, reversed order | 6.039 s | 5.458 s | -9.6% | 11/11 |

The separate processes ran the default build at `d0721d2` and then the fast path, each after the usual warm-up. The paired tests kept both language sessions in one process and ran them one at a time on each screen, alternating which ran first. The first paired test warmed up on a 1280×800 image. The repeat warmed up on both sizes, reversed the order of the screens and swapped which configuration ran first on each 1280×800 screen. Only the repeat covered all 11 screens at 1920×1080.

[Per-request timings and output hashes](docs/fast-prefill.csv) cover all three comparisons, including the smaller 1920×1080 samples and four text requests per comparison. Answers, probabilities and logits matched for all 612 question comparisons, including repeats. A separate replay of 47 saved inputs through 4,087 tokens matched the default hidden states at every readout marker bit for bit.

## Measured

We measured one `NpuDecider.decide` call at a time with eight CPU threads, `KMP_BLOCKTIME=0`, AC power and the Default NPU power mode. The reference is the official `Decider` on the CPU with BF16 weights (PyTorch 2.15.0, transformers 5.19.0).

The test uses 11 public pages at each of two sizes and 78 unpublished office and IT tool screens. Each of the 100 screenshots has 12 questions. Of the 1,200 questions, 1,105 have a defined correct answer. Four text requests add 12 questions.

A joint request sends all 12 questions about a screenshot together. We compared the default tiled kernel and the original CPU operator on the same joint requests. Both used the standard NPU graph and the checkpoint's 1,638,400-pixel limit. We warmed up each process, cleared the image cache before each request, and reversed the run order for the second half of each group. Timings include preprocessing and inference and exclude startup and warm-up.

The reference and single-question rows are from earlier measurements. The [model card](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2#when-to-group-questions) recommends sending questions separately by default. For those runs the original CPU attention operator processed one question at a time, reusing image features after the first request for each screenshot.

| Correct answers | 1280×800 | 1920×1080 | Office and IT tools | Total |
|---|---:|---:|---:|---:|
| Reference, joint requests | 126/126 | 126/126 | 822/853 | 1,074/1,105 |
| NPU, tiled attention (default), joint | 124/126 | 126/126 | 808/853 | 1,058/1,105 |
| NPU, original attention, joint | 124/126 | 126/126 | 808/853 | 1,058/1,105 |
| NPU, one question per request | 125/126 | 123/126 | 828/853 | 1,076/1,105 |

The two CPU attention implementations returned identical logits for all 1,200 screenshot questions and all 12 text questions. Compared with an earlier NPU run, both implementations produced different logits on one screenshot. The number of correct answers on that screenshot stayed at 10.

Across all 100 screenshots, tiled attention reduced total time from **496.25 s to 462.20 s (6.9%)**. The median fell from **4.91 s to 4.59 s**. Every screenshot took less time in this comparison. Total language inference time fell from 334.17 s to 300.29 s (10.1%).

| Time per request, median | Text | 1280×800 | 1920×1080 | Office and IT tools |
|---|---:|---:|---:|---:|
| Tokens in a joint request | 142–679 | 1,545 | 2,135 | 1,649–1,697 |
| Reference, joint request | 3.4 s | 28.9 s | 52.1 s | 43.0 s |
| NPU, tiled attention (default), joint | 0.72 s | 3.25 s | 5.68 s | 4.58 s |
| NPU, original attention, joint | 0.73 s | 3.56 s | 6.17 s | 4.90 s |
| NPU, one question per request | 0.40 s | 2.3 s | 3.6 s | 2.4 s |
| NPU, the 12 requests of one screenshot | | 28.3 s | 45.3 s | 30.3 s |

With tiled attention, the median times for vision and language inference were 0.58 s and 2.61 s at 1280×800, and 1.68 s and 3.92 s at 1920×1080. With original attention, language inference took 2.93 s and 4.36 s respectively.

| Memory, working set | |
|---|---:|
| NPU, tiled attention (default), joint requests, highest | 5.18 GiB |
| NPU, original attention, joint requests, highest | 5.44 GiB |
| NPU, one question per request, highest | 5.40 GiB |
| Reference, highest | 9.93 GiB |

### Earlier reference comparisons

With the original CPU attention operator, the NPU agreed with the BF16 reference on 196 of 205 choices and on which side of 0.5 the probability fell for 958 of 1,004 yes/no questions. Absolute yes/no probability differences were 0.016 at the median and 0.169 at the 90th percentile. Supplying the reference's image features to the NPU language model gave 1,056 correct answers on joint requests.

Of the 23 questions that the reference got right and the NPU got wrong in joint requests, all were yes/no questions. The reference assigned probabilities between 0.2 and 0.8 in 22 cases. Asking one question at a time recovered 20 of the 23.

The original conversion check compared 46 requests (10 joint and 36 single) with those earlier NPU runs and reproduced the logits. A second build from a fresh clone and a new conversion environment reproduced the responses to `examples/text.json` and `examples/screen.json` with a 1280×800 screenshot.

## Differences from the official implementation

- **Runtime.** ONNX Runtime with the Ryzen AI execution provider in place of the PyTorch backbone, in one process and one sequence at a time. The official `device`, `fast` and batching options do not apply. The HTTP server belongs to this repository.
- **Precision.** int4 k_quant, blocks of 128, for the linear weights of the language model. Export uses the PyPI ONNX Runtime GenAI 0.14.1 builder, with 129 normalization and decay tensors restored in float32 before export. The official weights are BF16.
- **Attention.** The full-attention layers are noncausal, as in the official implementation, and run on the CPU. The NPU attention operator of Ryzen AI 1.9.0 computes causal attention whatever its `causal` attribute says, so the conversion leaves attention out of the NPU operators.
- **Sequence length.** 4,096 tokens per sequence, against the official default of 262,144. Requests are split at that length.
- **Images.** Up to 8,192 patches per image.
- **Vision encoder.** Converted from `vision.onnx` of [amd/Qwen3.5_4B_rai_1.9.0_npu](https://huggingface.co/amd/Qwen3.5_4B_rai_1.9.0_npu), with its 297 weight tensors replaced by the checkpoint's; 230 of them differ from AMD's export. Copy padding reduces the effect of unmasked padding; rotary frequencies use the reference float32 values.
- **Image features.** Kept for the last eight images. The official implementation encodes the image of every request.

## Conversion

The prebuilt parts from Hugging Face are ready to use after setup. To reproduce them locally, install Miniforge or another conda distribution and allow about 20 GB of free space for a standard build. From a fresh checkout run the following.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -WithConvert
powershell -NoProfile -ExecutionPolicy Bypass -File .\convert.ps1
```

If you already have parts, add `-Out .\rebuild\local` to the conversion command and select the result with `serve.ps1 -PartsPath .\rebuild\local`. Use the optional `-PartialFusion` switch when converting if you also want the experimental graph.

`setup.ps1 -WithConvert` creates `.envs/pplx-npu-convert` with Python 3.12.16, CPU PyTorch 2.15.0, torchvision 0.29.2 and the packages in `environments/convert.txt`, including the PyPI `onnxruntime-genai==0.14.1` builder. The standard conversion takes about 20 minutes on the verified machine.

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

`-Out` selects a new destination folder. A standard conversion stops if the destination already exists. `-ConvertPython`, `-RyzenPython`, `-Deployment`, `-ModelPath` and `-VisionSource` override the corresponding settings for one conversion.

### Experimental partial fusion

**This option can change outputs without reporting an error.** Leave it off for normal use. Ryzen AI 1.9.0's `flexible_fusion` lets neighboring NPU kernels share intermediate buffers. The launcher sets `RYZENAI_EP_ASYNC=0` before starting Python, and the Python runtime sets it before registering the provider.

We compared SHA256 hashes of the complete language hidden states against the original graph and CPU attention on the same inputs. With partial fusion and tiled attention, 4 of the first 500 inferences across 100 fresh processes differed. All four occurred on the third call when the sequence grew from 181 to 1,545 to 2,135 tokens. These processes inherited `RYZENAI_EP_ASYNC=1` and set it to `0` in Python before provider registration.

To check the failing input order, we ran 181, 1,545, 2,135, 181 and 1,545 tokens in each fresh process. For the two partial fusion configurations we set `RYZENAI_EP_ASYNC=0` **before** starting Python. The standard graph used the SDK default.

| Language graph | CPU attention | Fresh processes | Hidden-state mismatches |
|---|---|---:|---:|
| Standard | Tiled (default) | 20 | 0/100 |
| Partial fusion | Tiled | 20 | 1/100 |
| Partial fusion | Original | 5 | 1/25 |

These tests cover specific inputs on one machine. The cause of the mismatches remains unknown.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\convert.ps1 -PartialFusion
powershell -NoProfile -ExecutionPolicy Bypass -File .\serve.ps1 -PartialFusion
```

On a new build, the converter exports the language model once for both graphs and converts vision once. For existing standard parts, it verifies the manifest and skips the standard NPU graph and vision stages. Supply `-LanguageExport <folder>` with the matching int4 GenAI export to skip the export step as well. If the two extra files are already present, the command verifies them and exits.

The converter compares the language configuration and SHA256 hashes of the packed weights, external data and transaction archive before adding `language-npu/model.fusion.onnx` and `language-npu/model.fusion.pb.bin` to the same parts folder and manifest. Both graphs share the original weight and cache files. Omit `-PartialFusion` when serving to return to the standard graph.

### Rebuilding the CPU kernel

The bundled DLL targets the Windows x64 Ryzen AI 1.9.0 environment with ONNX Runtime 1.30.0. To rebuild it from source, install Visual Studio C++ x64 Build Tools and the Windows SDK, stop the server and run the following from the repository root.

```powershell
$sdk = (Get-Content .\configs\local.json -Raw | ConvertFrom-Json).ryzen_python
& $sdk -B .\tools\build_attention.py
& $sdk -B -m unittest discover -s tests -p test_attention.py
& $sdk -B -m unittest discover -s tests -p test_fast_prefill.py
```

## Repository layout

| Path | Contents |
|---|---|
| `setup.ps1`, `convert.ps1`, `serve.ps1` | PowerShell entry points |
| `src/pplx_decider_npu/` | `NpuDecider`, the NPU sessions, vision padding and the HTTP server |
| `src/pplx_decider_npu/bin/win_amd64/` | DLL for CPU attention and gates, plus the ONNX Runtime C++ API license |
| `pyproject.toml`, `setup.cfg` | Package contents and the Windows x64 wheel tag |
| `native/tiled_gqa.cpp`, `native/fast_gate.h`, `tools/build_attention.py` | CPU kernels and rebuild script |
| `tools/convert/` | Language export, 1.9.0 conversion, noncausal attention, vision weights and graph fixes, cache creation and runtime file selection |
| `tools/download.py`, `tools/make_manifest.py`, `tools/check_paths.py` | Pinned downloads and hashes, manifests and machine-path checks |
| `tools/reference.py` | The official `Decider` on the CPU with BF16 weights, for comparison |
| `configs/example.json` | Runtime version and pinned revisions |
| `environments/convert.txt` | Pinned conversion packages |
| `examples/` | Request files, an HTTP client and a Python example |
| `tests/` | CPU tests of the request handling, limits, state handling, image cache, server routes, CPU attention, shared parts and path checks |
| `LICENSE`, `LICENSE-Apache-2.0.txt`, `NOTICE` | Script license, model license and sources |

## License

The scripts and custom CPU kernel use the MIT License ([LICENSE](LICENSE)). The [NPU parts on Hugging Face](https://huggingface.co/Tomoali/pplx-decider-flash-v1.2-ryzen-ai-npu) and local builds derive from perplexity-ai/pplx-decider-flash-v1.2 under the Apache License 2.0, which derives from Qwen/Qwen3.5-4B, Copyright 2026 Alibaba Cloud. The vision encoder also derives from AMD's Qwen3.5 export; AMD's modifications are under the MIT License, Copyright (c) 2025 Advanced Micro Devices, Inc. The Apache text is in [LICENSE-Apache-2.0.txt](LICENSE-Apache-2.0.txt). Setup downloads the official request protocol and supporting files from Perplexity. The NPU repository also distributes the original BF16 embedding in a separate file.

This port is unofficial. See [NOTICE](NOTICE) for sources and licenses. AMD and Ryzen are trademarks of Advanced Micro Devices, Inc.

# AsymPipe

**Asymmetry-Aware Pipeline Parallelism for Large-Scale DiT Image Editing.**

AsymPipe is a training-free, multi-GPU acceleration framework for
instruction-driven image editing on Diffusion Transformers (DiT). It exploits
the spatio-temporal asymmetry between *edit* and *non-edit* regions to skip
redundant computation while preserving generation quality.

## 1. Installation

Tested with Python 3.12 / PyTorch 2.9 (CUDA 13.0).

```bash
pip install -r requirements.txt
pip install -e .
```

## 2. Pretrained models

Download the official open-source weights (this codebase does **not** ship
any trained parameters):

| Backbone                | HuggingFace ID                    |
| ----------------------- | --------------------------------- |
| HunyuanImage-3.0-Instruct | `tencent/HunyuanImage-3.0-Instruct` |
| Qwen-Image-Edit-2511    | `Qwen/Qwen-Image-Edit-2511`       |

Then export their on-disk paths so the launcher scripts can find them:

```bash
export HY_MODEL_PATH=/path/to/HunyuanImage-3.0-Instruct
export QWEN_MODEL_PATH=/path/to/Qwen-Image-Edit-2511
```

## 3. Quick start

Both launchers read the following environment variables (all optional except
the model path above):

`NUM_GPUS`, `TEST_IMG`, `PROMPT`, `SAVE_PATH`, `SEED`, `MASTER_PORT`.

### HunyuanImage-3.0-Instruct

```bash
NUM_GPUS=8 PROMPT="Turn the dog white." \
    bash examples/hy3_asympipe.sh
```

Default output: `outputs/single_image/asympipe_hy3.png`.

### Qwen-Image-Edit-2511

```bash
NUM_GPUS=8 PROMPT="Turn the dog white." \
    bash examples/qwen_asympipe.sh
```

Default output: `outputs/single_image/asympipe_qwen.png`.

## 4. Inference settings

Both example scripts forward additional command-line arguments to the Python runner.

| Model | Steps | Warm-up | Detection step (zero-based) | Cosine threshold | Non-edit refresh interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| HunyuanImage-3.0-Instruct | 50 | 7 | 6 | 0.91 | 4 |
| Qwen-Image-Edit-2511 | 40 | 9 | 8 | 0.96 | 3 |

Detection defaults to the last warm-up step. Override it with `--detect-step-b` on Hunyuan or `--detect-step` on Qwen. Qwen extends warm-up as needed to include the detection step. Its launcher passes a single space as the default negative prompt. Direct Python calls need `--negative-prompt ' '` to enable true CFG with the default scale.

The Hunyuan launcher accepts the following combinations of RDR and SPA flags. Set `SAVE_PATH` to choose the output file.

| RDR | SPA | Additional flags |
| --- | --- | --- |
| Off | Off | `--no-rdr --no-spa` |
| Off | On | `--no-rdr --use-spa` |
| On | Off | `--no-spa` |
| On | On | defaults |

`--no-rdr` sets the refresh interval to one. SPA remains independently configurable. In Hunyuan's SPA-only configuration, all block outputs refresh every step and only edit queries use source caching. Special queries use masked SDPA. The runner logs rank 0 SPA calls, static cache hits and fallbacks. Short queries and unsupported masks can fall back to native SDPA. Use `--no-row-reorder` to disable reordering on either model.

Hunyuan requires at least two ranks. It partitions every layer exactly once even when the rank count does not divide 32. Qwen permits uneven patch heights. Its KV, block output and SPA caches are scoped to one sample and CFG branch. Budget memory for both branches when using true CFG.

### Hunyuan acceleration defaults

Hunyuan enables Triton MoE and compact KV by default. The standard launcher needs no extra flags. Use `--moe-impl eager` or `--no-spa-compact-kv` independently to disable either optimization. To disable both for a baseline run, use the following command.

```bash
NUM_GPUS=8 bash examples/hy3_asympipe.sh --moe-impl eager --no-spa-compact-kv
```

- `--moe-impl triton` groups expert routes on the GPU, gathers input rows in the first projection and restores top-k order in the down projection. It supports frozen BF16 SwiGLU experts without biases on SM80 or newer. The hidden and intermediate dimensions must be multiples of 128, with top-k in 1, 2, 4 or 8. The runner packs each local layer after loading its weights and reports the number enabled on each rank. Packing needs temporary space for one projection stack (3 GiB for 64 experts with widths 4096 and 3072). The original parameters share that storage afterward. Unsupported layers, deterministic execution and unavailable Triton kernels fall back to eager execution.
- `--spa-compact-kv` lets groups of query heads read the original KV heads directly on eligible three-source edit steps. This requires one special token and an unrestricted image region. Other cases keep the existing dispatch and mask handling.

These optimizations can change BF16 rounding. Compare the defaults and the baseline with the same inputs and seeds when measuring quality. Warm up each representative shape before recording latency. The following single-GPU benchmark uses a randomly initialized Hunyuan decoder layer with 4096 generated and 4096 conditioning tokens. It reports warmed static-cache hits. Use `--part moe` or `--part attention` to isolate either component.

```bash
python -B tests/benchmark_hunyuan.py --part layer
```

### SPA kernels

Both launchers accept `--spa-kernel`. This flag applies when SPA is active.
Use `--no-spa` to disable source reuse entirely.

| Value | Behavior |
| --- | --- |
| `auto` (default) | Selects a kernel by device and input shape. On Hopper, short query grids with long KV can split KV across thread blocks and reduce the partials in a second launch. |
| `triton` | Uses a single launch for eligible generation attention and the cached static contribution. This path avoids split-KV scratch memory. |
| `merge` | Keeps the existing attention backend and uses Triton for the LSE-weighted merge. |
| `native` | Keeps the original SPA attention and PyTorch merge. Use this for comparisons. |

The fused kernels support unmasked inference with FP16 or BF16, a contiguous head dimension of 64 or 128, and Triton on NVIDIA SM80 or newer. The shape thresholds were tuned on H20. The runners keep the original path for unsupported inputs or missing Triton. Hunyuan uses the optimized three-source path when edit and non-edit intervals match within each source. A generation refresh interval above one keeps the generation partial for later reuse. Masked special tokens continue to use SDPA.

The single-pass kernel initializes the FP32 online softmax state from the cached output and its natural-log partition function. Split-KV attention incorporates this cache once during reduction. Both use FP32 accumulation. Rounding and reduction order can change low bits relative to `native`. Cross-step cache reuse is approximate in all modes. Warm up representative shapes before timing to amortize Triton compilation.

Run the following checks on one GPU with Triton. The benchmark uses synthetic BF16 inputs. It compares warmed SPA calls with fixed static caches by default. The run with `--refresh` includes periodic source refreshes. The CSV reports median microseconds per call, speedup over `native`, peak extra PyTorch allocation in MiB and maximum absolute output difference.

```bash
python -B tests/test_spa_triton.py -v
python -B tests/benchmark_spa.py
python -B tests/benchmark_spa.py --refresh
```

## 5. Timing and validation

Hunyuan `latency_s` and Qwen `infer_s` measure the maximum per-rank wall time from input preparation through VAE decoding and postprocessing. The runners synchronize devices at the boundaries. Model loading and output image writing are excluded. Qwen records saving separately in `save_s` for manifest runs. Use a new output directory to keep these timings separate from earlier CSV files.

The following checks use synthetic inputs without downloading weights. Run the first command on CPU. The remaining commands need two CUDA GPUs and NCCL.

```bash
python -B -m unittest discover -s tests -v
torchrun --standalone --nproc-per-node=2 tests/qwen_distributed.py
torchrun --standalone --nproc-per-node=2 tests/qwen_distributed.py --mixed
torchrun --standalone --nproc-per-node=2 tests/hunyuan_distributed.py
```

The Qwen tests use a randomly initialized two-layer Transformer and check repeated requests, CFG branches, compact transfers, and KV updates. The Hunyuan test uses a counting scheduler and small attention layers to check latent feedback, masks, timing and the four RDR/SPA configurations.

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

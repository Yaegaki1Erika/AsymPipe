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
| HunyuanImage-3-Instruct | `tencent/HunyuanImage-3-Instruct` |
| Qwen-Image-Edit-2511    | `Qwen/Qwen-Image-Edit-2511`       |

Then export their on-disk paths so the launcher scripts can find them:

```bash
export HY_MODEL_PATH=/path/to/HunyuanImage-3-Instruct
export QWEN_MODEL_PATH=/path/to/Qwen-Image-Edit-2511
```

## 3. Quick start

Both launchers read the following environment variables (all optional except
the model path above):

`NUM_GPUS`, `TEST_IMG`, `PROMPT`, `SAVE_PATH`, `SEED`, `MASTER_PORT`.

### HunyuanImage-3-Instruct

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

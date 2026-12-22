# Low-cost upgrade validation

The default validation uses tiny, randomly initialized local models. It downloads no model weights, calls no
external services and starts no Ray workers. The CUDA option uses one visible GPU, FP16 models and FP32 SAC
parameters. The CPU option uses FP32 throughout.

The completed CPU and CUDA runs are summarized in [validation-results.md](validation-results.md).

## Run

From the repository root in an environment with the upgraded dependencies:

```sh
python scripts/validate_upgrade.py --device cpu --output /tmp/mara-check-cpu
```

On a CUDA machine, first use `nvidia-smi` to select a free GPU. For example, if physical GPU 0 is free:

```sh
CUDA_VISIBLE_DEVICES=0 timeout 300 python scripts/validate_upgrade.py \
  --device cuda --output /tmp/mara-check-cuda
```

`timeout 300` bounds this invocation to five minutes on Linux. If it expires, treat the run as incomplete; do not
infer success from partial logs. Use a fresh output directory for each run. CUDA mode refuses to fall back to CPU
and requires exactly one visible GPU.

The runner writes `report.json`, `tests.log` and `packages.txt`. The report records the device, precision, actual
package/runtime versions, source hashes, elapsed time and CUDA peak allocated/reserved memory. A nonzero exit
status means validation failed. Peak memory refers to this Python process's PyTorch allocator, not the entire GPU.

## What it checks

- All 11 score architectures: loading from configuration, padded end-score selection, finite outputs, backward
  passes, and save/reload agreement.
- Llama/Mistral candidate isolation: serial rejection, both parallel transition variants, accepted next steps and
  agreement with independent full-prefix forwards.
- Single-token transfer and greedy generation.
- An actual SAC optimizer update using hidden states from a tiny local Llama, finite training metrics, changed
  actor weights, and equivalent actor predictions after saving/reloading.

These are five test methods with multiple model/branch subcases. They check the upgrade's code paths; the SAC
update uses a small fixed transition batch rather than a complete distributed training job.

## Reusing an existing CUDA environment

For the requested low-cost run, use a separate validation venv with access to the existing Python 3.12 / PyTorch
2.7.0+cu126 installation. Install the upgraded Transformers and its small supporting dependencies into that venv,
leaving the parent environment unchanged. This avoids a large PyTorch/CUDA download and driver changes.
For an existing Python/PyTorch installation at `/path/to/existing/bin/python`:

```sh
uv venv --python /path/to/existing/bin/python --system-site-packages /tmp/mara-check-env
printf 'torch==2.7.0\n' > /tmp/mara-check-runtime.txt
DS_BUILD_OPS=0 /tmp/mara-check-env/bin/python -m pip install --no-build-isolation \
  --constraint /tmp/mara-check-runtime.txt \
  transformers==5.25.1 accelerate==1.16.0 peft==0.22.0 numpy==2.4.6 \
  ray deepspeed optree sentencepiece protobuf
CUDA_VISIBLE_DEVICES=0 timeout 300 /tmp/mara-check-env/bin/python scripts/validate_upgrade.py \
  --device cuda --output /tmp/mara-check-cuda
```

The runtime constraint prevents replacing the existing PyTorch. The example assumes Python 3.11 or newer and
an existing working PyTorch 2.7.0 CUDA installation. Adapt that constraint to the actual supported runtime and
keep its version in the report.

This is a runtime variant: the main requirements pin PyTorch 2.16.0, while this CUDA check uses the server's
existing PyTorch 2.7.0. Record the actual versions and report that difference. A pass verifies the Transformers
upgrade on that runtime; it does not validate PyTorch 2.16.0's CUDA combination.

## Deferred checks

Real Mistral/Beaver checkpoints, full-model memory/throughput, old-versus-new reward/cost comparisons and
distributed training remain unverified by this low-cost suite. Keep those limitations in the PR. The expensive
checks in [reproduction.md](reproduction.md) are optional follow-up work when hardware/time budget permits.

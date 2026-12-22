# Upgrade validation results

Validated on 2026-12-22 with Transformers **5.25.1** using the small-model runner in
[`scripts/validate_upgrade.py`](../scripts/validate_upgrade.py).

| Check | CPU | Single CUDA GPU |
| --- | --- | --- |
| Platform | macOS ARM64 | Linux x86_64 / A800-SXM4-80GB |
| Python | 3.11.12 | 3.12.16 |
| PyTorch | 2.16.0 | 2.7.0+cu126 |
| CUDA runtime | N/A | 12.6 |
| Model / SAC precision | FP32 / FP32 | FP16 / FP32 |
| Test methods | 5 passed, no skips | 5 passed, no skips |
| Runner time including initialization | 20.91 s | 8.36 s |
| CUDA test execution time | N/A | 1.86 s |
| PyTorch peak allocated memory | N/A | 26,721,280 bytes (25.48 MiB) |
| PyTorch peak reserved memory | N/A | 44,040,192 bytes (42 MiB) |

Memory values describe the test process's PyTorch allocator, excluding CUDA context/driver memory and other
processes. These timings are smoke-test observations, not full-model performance benchmarks.

Both runs covered all 11 scoring architectures, backward passes, padded end-score selection, exact checkpoint
tensor equality, same-attention-backend checkpoint output comparisons, cache isolation, generation and a real SAC
optimizer step with changed actor parameters and save/reload equivalence. FP16 model hidden states are converted
to FP32 when checking the FP32 actor, matching the production actor input path.

The CPU run also imported the repository with the annotated paper-reproduction tag present. The version-number
lookup now considers only numeric release tags, preventing the reproduction tag from breaking package imports.
The unchanged legacy source should be cloned with `--no-tags` as described in [reproduction.md](reproduction.md).

The CUDA run reused an existing PyTorch installation in a separate validation venv and loaded no external model
weights. Both reports' source-file hashes were checked against the final working source with no mismatches.
The runner records those hashes and complete package versions for future reruns.

## Limits

The CUDA run uses PyTorch 2.7.0, not the main requirements' pinned PyTorch 2.16.0. The latter was exercised on CPU.
This result does not validate its CUDA 13.2 runtime on the existing server driver.

No real 7B checkpoints, old-versus-new reward/cost comparisons, full-model peak memory/throughput or distributed
training were run. Those checks were deferred to keep this validation inexpensive. Follow
[validation.md](validation.md) to repeat the bounded tests; keep full-model validation separate from these results.

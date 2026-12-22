# Reproducing the original MARA experiments

The pre-upgrade source and original `requirements.txt` are preserved at commit
[`f4d51ffb6ce59588619fcd357a7852c71196f08b`](https://github.com/IAAR-Shanghai/MARA/tree/f4d51ffb6ce59588619fcd357a7852c71196f08b)
and tag `paper-reproduction-pre-transformers5`. This is the baseline immediately before the security upgrade;
it uses `transformers==4.44`. The maintained branch uses Transformers 5.25.1.

## Separate checkout and environment

Create a separate clone without tags at the preserved commit. The old version-number parser treats arbitrary
annotated tags as release versions, so use `--no-tags` for this legacy checkout:

```sh
git clone --no-tags https://github.com/IAAR-Shanghai/MARA.git ../MARA-paper
cd ../MARA-paper
git checkout --detach f4d51ffb6ce59588619fcd357a7852c71196f08b
python3.11 -m venv .venv-paper
source .venv-paper/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Follow the README and scripts in that checkout for the original training and evaluation commands. Do not install
the old requirements into the maintained environment, or combine old code with the upgraded dependencies.

The original requirements contain version ranges and unpinned packages. They preserve the published installation
method, not a complete record of the original experiment environment. Exact numerical reproduction additionally
requires the original package freeze, Python/PyTorch/CUDA versions, model and tokenizer revisions, data and seeds.
Those details cannot be reconstructed reliably from `requirements.txt` alone. If an original environment is still
available, export its package versions and record the hardware and CUDA configuration before changing it.

## Legacy environment security

Transformers 4.44 has known vulnerabilities. Use this checkout only for controlled reproduction with trusted,
reviewed code and model artifacts; do not expose it as a public model service or use it to load untrusted models.
Avoid remote model code unless it has been reviewed and its exact revision recorded. Isolation limits exposure
but does not fix the vulnerable dependency. The maintained environment is the default for new work.

## Upgrade validation before release

The maintained environment pins Transformers to 5.25.1. Version 5.25.0 is excluded by TRL 1.20.0; 5.25.1 also
exceeds the patched-version thresholds of the current Transformers Dependabot alerts, including
[GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6).
This does not assert that all dependencies are free of vulnerabilities.

The obsolete GPT-2/GPT-J `parallelize()` and `deparallelize()` wrappers have been removed because Transformers 5
removed their backing implementation. Load score models with `from_pretrained(..., device_map=...)` for device
placement instead.

Run the offline CPU regression suite in the upgraded checkout:

```sh
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
```

The low-cost CPU/CUDA checks and their limits are recorded in [validation-results.md](validation-results.md).
For full-model release validation, follow up on the intended CUDA hardware:

- Load the Mistral policy and both Beaver reward/cost checkpoints used in the README.
- Run MARA generation in serial and parallel modes with fixed inputs and seeds.
- Run a short distributed training job, then save and reload the MARA actor.
- Compare generated tokens, reward/cost scores, throughput and peak GPU memory against the preserved baseline.
  Investigate numerical changes rather than assuming cross-version results will be identical.

Transformers 5 uses mutable cache objects. Each candidate branch now receives an independent cache so a rejected
candidate cannot change another candidate's context. Cache copies can affect peak memory and throughput; the CPU
tests verify numerical isolation, while the full-model CUDA checks above measure the operational impact.

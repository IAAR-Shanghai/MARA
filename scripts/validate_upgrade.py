"""Run the small-model upgrade checks on CPU or one visible CUDA GPU."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, required=True, help='New directory for logs and results')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['MARA_TEST_DEVICE'] = args.device
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.chdir(root)
    sys.path.insert(0, str(root))
    report = {'device': args.device, 'status': 'failed', 'scope': 'tiny local models; no 7B weights or distributed training'}
    started = time.perf_counter()
    with (args.output / 'tests.log').open('w') as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                import torch

                torch.set_num_threads(1)
                report['python'] = sys.version
                report['torch'] = torch.__version__
                report['transformers'] = importlib.metadata.version('transformers')
                if report['transformers'] != '5.25.1':
                    raise RuntimeError('This upgrade check requires Transformers 5.25.1')
                report['cuda_runtime'] = torch.version.cuda
                report['model_dtype'] = 'float16' if args.device == 'cuda' else 'float32'
                if args.device == 'cuda':
                    if not torch.cuda.is_available():
                        raise RuntimeError('CUDA is unavailable; refusing to substitute CPU tests')
                    if torch.cuda.device_count() != 1:
                        raise RuntimeError('Expose exactly one free GPU with CUDA_VISIBLE_DEVICES=<index>')
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    report['gpu'] = torch.cuda.get_device_name(0)
                suite = unittest.defaultTestLoader.discover(str(root / 'tests'), pattern='test_transformers_upgrade.py')
                result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
                report.update(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped))
                if args.device == 'cuda':
                    torch.cuda.synchronize()
                    report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                    report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
                if result.wasSuccessful() and result.testsRun >= 5 and not result.skipped:
                    report['status'] = 'passed'
        except Exception as error:
            import traceback

            traceback.print_exc(file=log)
            report['error'] = str(error)
    report['elapsed_seconds'] = time.perf_counter() - started
    report['source_sha256'] = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ('src', 'safe_rlhf', 'tests', 'scripts')
        for path in sorted((root / folder).rglob('*.py'))
    }
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    report['git_revision'] = revision.stdout.strip() if revision.returncode == 0 else None
    packages = sorted(f'{item.metadata["Name"]}=={item.version}' for item in importlib.metadata.distributions())
    (args.output / 'packages.txt').write_text('\n'.join(packages) + '\n')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'Logs: {args.output / "tests.log"}')
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

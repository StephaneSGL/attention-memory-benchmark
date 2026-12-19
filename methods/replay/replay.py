"""Reproduce the two frozen Qwen studies in a temporary directory.

Use a local checkpoint. This script cannot rent hardware or submit a job.
Study 7 fetches two public evaluation splits unless --data points to local copies.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent


def stage(where, study):
    for name in ('cache8.py', 'int8pack.py', 'longcases.py', 'expand.py', 'calibration.py'):
        shutil.copyfile(SHARED / name, where / name)
    for name in ('manifest.json', 'prompts.json', 'questions.py'):
        shutil.copyfile(ROOT / name, where / name)
    for name in ('int8read.py', 'parity.py'):
        src = SHARED / name if study == '7' else ROOT / ('8-' + name)
        shutil.copyfile(src, where / name)
    shutil.copyfile(ROOT / (study + '-worker.py'), where / 'worker.py')
    if study == '7':
        extra = ('testsets.py', 'testsets.json', 'fetch.py')
    else:
        extra = ('contexts.py', 'context-hashes.json', 'test_longread.py', 'test_contexts.py')
    for name in extra:
        shutil.copyfile(ROOT / name, where / name)


def check_model(checkpoint):
    model = json.loads((ROOT / 'manifest.json').read_text())['q30']
    for name, digest in model['files'].items():
        if hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'File mismatch in {name}')
    for name, size in model['weights'].items():
        if (checkpoint / name).stat().st_size != size:
            raise ValueError(f'Weight shard size mismatch in {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['7', '8'])
    parser.add_argument('checkpoint', type=Path, help='Directory with local tokenizer or full checkpoint')
    parser.add_argument('--data', type=Path, help='Directory containing arc.parquet and gsm.parquet')
    parser.add_argument('--inference', action='store_true', help='Run the full GPU experiment')
    args = parser.parse_args()
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('Assertions must stay enabled')
    checkpoint = args.checkpoint.resolve(strict=True)
    env = dict(os.environ, QWEN_TOKENIZER=str(checkpoint), TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp)
        stage(dest, args.study)

        def run(*cmd):
            subprocess.run([sys.executable, '-B', '-u', *cmd], cwd=dest, env=env, check=True)

        if args.study == '7':
            if args.data:
                for name in ('arc.parquet', 'gsm.parquet'):
                    shutil.copyfile(args.data / name, dest / name)
            run('-c', """import json, os, testsets
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(os.environ['QWEN_TOKENIZER'], local_files_only=True)
assert testsets.signatures(tok) == json.loads(open('testsets.json').read())
print('Verified all 2,491 inputs, answers, batches and conditioning tokens.')
""")
        else:
            run('test_contexts.py')
        if args.inference:
            check_model(checkpoint)
            run('worker.py', 'q30', str(checkpoint))


if __name__ == '__main__':
    main()

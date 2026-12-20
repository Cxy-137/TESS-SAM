"""Reassemble a local checkpoint from the shared and variant Git LFS shards."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]


def load_weights(variant):
    manifest = json.loads((ROOT / 'weights' / 'manifest.json').read_text())
    state = {}
    for group in ('shared', variant):
        for name, expected in manifest[group].items():
            path = ROOT / 'weights' / name
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Missing or invalid {name}. Run git lfs pull for {group}.')
            tensors = load_file(path)
            if state.keys() & tensors.keys():
                raise ValueError(f'Duplicate parameter in {name}')
            state.update(tensors)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=['seed-0', 'seed-42', 'seed-3407'])
    args = parser.parse_args()
    destination = ROOT / 'checkpoints' / args.variant
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        parser.error(f'{destination} already exists')
    state = load_weights(args.variant)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / 'model'
        shutil.copytree(ROOT / 'assets' / 'inference', staged)
        torch.save(state, staged / 'pytorch_model.bin')
        os.rename(staged, destination)
    print(destination)


if __name__ == '__main__':
    main()

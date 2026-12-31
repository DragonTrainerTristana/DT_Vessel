"""same_ckpt.py A.pt B.pt -> exit 0 if every saved field is identical (tensors bit for bit), else 1 (2026-12-18).

torch.save writes the file name stem into the zip record names, so two saves of the same model under different
names never match byte for byte (cmp). This compares the loaded content instead. Any load error -> exit 1, so the
caller falls back to evaluating the checkpoint.
"""
import sys

import torch


def same(x, y):
    if torch.is_tensor(x) or torch.is_tensor(y):
        return (torch.is_tensor(x) and torch.is_tensor(y) and x.dtype == y.dtype and x.shape == y.shape
                and torch.equal(x, y))
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return type(x) is type(y) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


if __name__ == '__main__':
    a, b = (torch.load(p, map_location='cpu', weights_only=False) for p in sys.argv[1:3])   # our own run outputs
    sys.exit(0 if same(a, b) else 1)

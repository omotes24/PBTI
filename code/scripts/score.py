"""Scores of every image of a split, for Unstable Bridge and for its terms.  Larger = more in-distribution.

    python scripts/score.py --model edmc10 --split evaluation --seeds 0,1,2

Reads the features of scripts/extract.py (bank and split) -> <out>/scores/<split>/<model>_s<seed>.npz with the keys '<set>|<score>':

    Unstable Bridge     the score of the paper (Eq. 12)
    far, way, broken    its three terms
    -p                  minus p(x), how broken the image is (0 whole, 1 broken)
    position            no ruler: the distance is log |x - x'|
    width               no training image: log of the width of the whole position
    measured, measured far, measured width      the same with widths that are measured by breaking the image itself (features read with --measure)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unstable_bridge import data
from unstable_bridge.network import Reading
from unstable_bridge.score import NAME, Bank, Measured

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=data.KEYS)
p.add_argument("--split", required=True)
p.add_argument("--seeds", default="0,1,2")
p.add_argument("--out", default=f"{data.ROOT}/runs")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()
device, start = torch.device(a.device), time.time()

for seed in [int(s) for s in a.seeds.split(",")]:
    file = f"{a.out}/scores/{a.split}/{a.model}_s{seed}.npz"
    folder = f"{a.out}/features/%s/s{seed}/{a.model}"
    training = Reading.load(f"{folder % 'bank'}/bank.npz")
    sets = {name: Reading.load(f"{folder % a.split}/{name}.npz") for name, *_ in data.split(a.split, a.model)}
    bank, scores = Bank(training, device), {}
    print(
        f"{a.model} seed {seed}: N {bank.N}, signal axes {bank.columns}, d {bank.d:.1f}, unexplained {np.round(bank.effect.unexplained, 3)}, {time.time() - start:.0f}s",
        flush=True,
    )
    for name, q in sets.items():
        scores.update({f"{name}|{k}": s for k, s in bank.score(q).items()})
    if all(q.tau is not None for q in sets.values()):
        bank = None
        torch.cuda.empty_cache()
        bank = Bank(training, device, effect=Measured)
        for name, q in sets.items():
            s = bank.score(q)
            scores.update({f"{name}|measured": s[NAME], f"{name}|measured far": s["far"], f"{name}|measured width": s["width"]})
    os.makedirs(os.path.dirname(file), exist_ok=True)
    np.savez(file, **scores)
    print(f"{a.model} seed {seed}: {len(scores) // len(sets)} scores of {len(sets)} sets, {time.time() - start:.0f}s", flush=True)
    bank = None
    torch.cuda.empty_cache()

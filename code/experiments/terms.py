"""The three terms of the score, alone and together (Section 6.3).  CPU only.

    python experiments/terms.py        -> terms.json: {model: {terms: {set: [AUROC, FPR95]}, 'median share': {'way' | 'broken': P}}}

Reads the scores of the evaluation images: runs/scores/evaluation (scripts/score.py) for the five models of the main comparison, and
runs/other_models (other_models/run.py) for the others.  The mean of the noise seeds that are there.  '-p' is p(x) itself, without ties.
'median share': of P_way and of P_broken over the in-distribution test images; it would be 1/2 for images like the training images.
"""

import itertools

from common import *

TERMS = ("far", "way", "broken")
COMBINATIONS = [c for n in (1, 2, 3) for c in itertools.combinations(TERMS, n)] + [("-p",)]


def of_files(files):
    z, out = [np.load(f) for f in files], {}
    sets = list(dict.fromkeys(k.split("|")[0] for k in z[0].files))
    names = [n for n in sets if natural(n)]
    for c in COMBINATIONS:
        s = [{n: sum(f[f"{n}|{k}"] for k in c) for n in names} for f in z]
        out[" + ".join(c)] = {n: np.mean([[auroc(x[names[0]], x[n]), fpr95(x[names[0]], x[n])] for x in s], 0).tolist() for n in names[1:]}
    out["median share"] = {k: float(np.mean([np.exp(np.median(f[f"{names[0]}|{k}"])) for f in z])) for k in TERMS[1:]}
    return out


if __name__ == "__main__":
    out, others = {}, f"{RUNS}/other_models"
    for key in KEYS:
        folder = f"{RUNS}/scores/evaluation"
        names = [r[0] for r in rows("evaluation", key)]
        files = [f"{folder}/{f}" for f in sorted(os.listdir(folder)) if f.startswith(f"{key}_s")]
        assert names[0] == ID_SET[key]
        out[key] = of_files(files)
    for f in sorted(os.listdir(others)):
        if f.endswith("_s0.npz"):
            name = f[: -len("_s0.npz")]
            out[name] = of_files([f"{others}/{g}" for g in sorted(os.listdir(others)) if g.startswith(f"{name}_s") and g.endswith(".npz")])
    save(out, "terms.json")
    for k, r in out.items():
        print(f"{k:22s}", "  ".join(f"{c} {np.mean([v[0] for v in s.values()]):.2f}/{np.mean([v[1] for v in s.values()]):.1f}" for c, s in r.items() if c != "median share"), "  median share", {k: round(v, 3) for k, v in r["median share"].items()})

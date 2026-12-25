"""The law of unfamiliar images (Sections 4.2, 4.6, 6.4 and 6.5, three tables of the appendix).

    python experiments/law.py --model edmc10                                -> law/<model>.json
    python experiments/law.py --model flow_cifar10 --other                  the readings that other_models/run.py --store has kept
    python experiments/law.py --model in64 --jpeg                           the path from the training images to the same images saved as JPEG
    python experiments/law.py --model edmc10 --kept 10000                   with that many of the training images
    python experiments/law.py --summary                                     -> law.json, from all files

Evaluation images, noise seed 0, all training images that are kept.  The energies of an image are divided by their sum; w(k) is their mean over
the images of a set, w0(k) that over the in-distribution test images.  For every set of natural images:

    p, r2         slope and R^2 of the straight line of log w(k) / w0(k) over log lambda(k), all signal axes with equal weight
    explained     share of the divergence D(w | w0) that belongs to the place on the path: D(w_p | w0) / D(w | w0), where w_p is proportional to
                  w0 lambda^p and has the mean of log lambda of w (D(w | w0) = D(w | w_p) + D(w_p | w0), so the share lies between 0 and 1)
    of_images     quartiles of p(x) over the images
    curve         log w / w0 in 24 groups of axes with neighbouring lambda, for the figures
    raw           R^2 of the same line over the logarithm of the variance of the training images along the axis, and over both
"""

import argparse

from common import *
from unstable_bridge.score import normalized

GROUPS = 24


def of_sets(law, sets, get, device):
    """w [K] and p(x) of every set; get(reading) -> coordinates"""
    out = {}
    for n, r in sets.items():
        y = law.coordinates(get(r))
        e = y.pow(2)
        out[n] = (e / e.sum(1, keepdim=True)).double().mean(0), law.degree(law.broken(y)).cpu().numpy()
    return out


def line(y, *x):
    """coefficients and R^2 of the least-squares fit of y by a constant and x"""
    A = torch.stack([torch.ones_like(y), *x], 1)
    c = torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
    return c[1:].tolist(), float(1 - (y - A @ c).pow(2).sum() / (y - y.mean()).pow(2).sum())


def variance_along(law):
    """log variance of the training images along the axes: x = sum_k y_k a_k, and the variance that belongs to y_k is |a_k|^2"""
    return torch.linalg.pinv(law.to_y.double()).pow(2).sum(1).log()


def describe_law(law, w, id_set, variance):
    """the numbers of the docstring for every set but the in-distribution one"""
    log_factor, w0, out = law.log_factor.double(), w[id_set][0], {}
    groups = torch.arange(len(log_factor), device=w0.device) * GROUPS // len(log_factor)
    in_groups = lambda x: torch.zeros(GROUPS, device=x.device).double().index_add_(0, groups, x.double()) / torch.bincount(groups)
    divergence = lambda a, b: float((a * (a / b).log()).sum())
    places = torch.linspace(-3, 3, 6001, device=w0.device).double()
    tilted = normalized(w0.log() + places[:, None] * log_factor)
    means = tilted @ log_factor
    for n, (m, p) in w.items():
        y = (m / w0).log()
        (slope,), r2 = line(y, log_factor)
        at = tilted[int((means - m @ log_factor).abs().argmin())]
        out[n] = dict(
            p=slope,
            r2=r2 if n != id_set else None,
            explained=divergence(at, w0) / divergence(m, w0) if n != id_set else None,
            of_images=np.percentile(p, [25, 50, 75]).tolist(),
            curve=(in_groups(m) / in_groups(w0)).log().tolist(),
            raw=[line(y, variance)[1], line(y, log_factor, variance)[1]] if n != id_set else None,
        )
    return out


def one(key, device, other=False, jpeg=False, most=0):
    if other:
        folder = next(f for f in sorted(os.listdir(f"{RUNS}/features/other_models")) if f.rsplit("_", 1)[0] == key)
        folder = f"{RUNS}/features/other_models/{folder}/s0"
        sys.path.insert(0, f"{CODE}/other_models")
        from generators import lists

        names = [r[0] for r in lists(key)]
        training, sets, id_set = Reading.load(f"{folder}/bank.npz"), {n: Reading.load(f"{folder}/{n}.npz") for n in names}, names[0]
    else:
        training, id_set = stored("bank", 0, key, "bank"), ID_SET[key]
        sets = {n: stored("evaluation", 0, key, n) for n, *_ in rows("evaluation", key)}
    if most:
        training = training[np.sort(np.random.RandomState(0).permutation(len(training))[:most])]
    axes = Axes(training, device)
    x = axes.of(training.v)
    if jpeg:  # the same training images, saved as JPEG first (storage.py --prepare and --path)
        broken = axes.of(Reading.load(f"{OUT}/storage/jpeg_bank.npz").v)
    else:
        broken = sum(axes.of(training.broken[:, b]) for b in range(training.broken.shape[1])) / training.broken.shape[1]
    law = Law(x, broken)
    variance = variance_along(law)
    out = dict(
        N=len(training),
        axes=axes.columns,
        columns=training.columns,
        log_factor=np.percentile(law.log_factor.cpu().numpy(), [0, 25, 50, 75, 100]).tolist(),
        groups=[float(c.mean()) for c in torch.tensor_split(law.log_factor, GROUPS)],
        correlation_with_variance=float(torch.corrcoef(torch.stack([law.log_factor.double(), variance]))[0, 1]),
        broken=law.degree(law.broken(law.coordinates(broken - broken.mean(0)))).median().item(),
        sets=describe_law(law, of_sets(law, sets, lambda r: axes.of(r.v), device), id_set, variance),
    )
    save(out, f"law/{key}{'_jpeg' if jpeg else ''}{f'_{most}' if most else ''}.json")
    log(key, "axes", axes.columns, "broken training images at", round(out["broken"], 2))
    for n, r in out["sets"].items():
        if n != id_set:
            log(f"   {n:24s} p {r['p']:6.2f}  R2 {r['r2']:.2f}  explained {r['explained']:.2f}  images {np.round(r['of_images'], 2).tolist()}  raw {np.round(r['raw'], 2).tolist()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model")
    p.add_argument("--other", action="store_true")
    p.add_argument("--jpeg", action="store_true")
    p.add_argument("--kept", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    if a.model:
        with torch.no_grad():
            one(a.model, device_of(a.gpu), a.other, a.jpeg, a.kept)
    if a.summary:
        files = sorted(f for f in os.listdir(f"{OUT}/law") if f.endswith(".json"))
        save({f[:-5]: json.load(open(f"{OUT}/law/{f}")) for f in files}, "law.json")

"""The same positions with other rulers (Section 6.3 and a table of the appendix).

    python experiments/rulers.py --model edmc10 --seeds 0,1,2     -> rulers/<model>_s<seed>.npz: '<set>|<ruler>' and '<set>|<ruler>, all'
    python experiments/rulers.py --summary                        -> rulers.json: {ruler: {model: {set: [AUROC, FPR95]}}}

Evaluation images; reads the features of scripts/extract.py (evaluation: --measure).  A ruler changes the distance rho of an image to a training
image; the average over the training images (nested minima), and the way from the growth of the distance to a log density (d), are the same for
all of them: the score is - d rhobar, and with ', all' the two other terms of Unstable Bridge are added.

    none            rho = log |v - v'|, all coordinates of the position
    std             the same, every coordinate divided by its standard deviation over the training images
    unit length     the same, every position divided by its length
    covariance      minus the Mahalanobis distance to the mean of the training images; covariance + 0.1 (trace / D) I
    crowd one       rho = log (|v - v'| / the distance of the training image to its 10th neighbour)
    crowd two       the formula of the paper with the distance to the 10th neighbour, of x and of the training image, in place of the width
    length          the formula of the paper with |x| in place of the width
    contrast        the formula of the paper with the standard deviation of the pixels, scaled to the median width, in place of the width
    another image's the width of a training image drawn at random in place of that of the image that is judged
    exchanged       the widths of the training images dealt out among them
    measured        widths measured by breaking every image, also the one that is judged
    Unstable Bridge the widths that follow from the position
    way, broken, -p, width, measured width      without the training images one by one
"""

import argparse
import copy
import math

from common import *


def contrast(name, indices):
    out = []
    for a in range(0, len(indices), 2000):
        x = take(name, indices[a : a + 2000]).astype(np.float32) / 127.5 - 1
        out.append(x.reshape(len(x), -1).std(1))
    return torch.from_numpy(np.concatenate(out)).clamp_min(1e-3)


class LogGap:
    """rho = log |v - v'|, minus a number for every training image where they are given; the density as in Bank"""

    def __init__(self, v, order, of_train=None):
        self.v, self.half, self.of_train = v[order].half(), v[order].float().pow(2).sum(1) / 2, None if of_train is None else of_train[order]
        near = []
        for i in torch.arange(len(v), device=v.device).split(200):
            rho = self.rho(self.v[i].float())
            rho[torch.arange(len(i)), i] = math.inf
            near.append(rho.topk(2, 1, largest=False)[0])
        near = torch.cat(near).double()
        self.d = 1 / float((near[:, 1] - near[:, 0]).mean())

    def gap(self, q):
        return (2 * (q.pow(2).sum(1, keepdim=True) / 2 + self.half - q.half() @ self.v.T)).clamp_min(1e-9).sqrt()

    def rho(self, q):
        rho = self.gap(q).log()
        return rho if self.of_train is None else rho - self.of_train

    def far(self, q):
        return torch.cat([-self.d * nested_minima(self.rho(c.float())).double() for c in q.split(200)])


def with_lengths(bank, x, tau):
    """the bank with other lengths tau [N, parts] of the training images x in the place of their widths; far(coordinates, lengths)"""
    new, order = copy.copy(bank), bank.order.to(x.device)
    new.tau = tau.to(x)[order]
    new.bank = [(a, half.T, one.T) for a, half, one in new._factors(x[order], new.tau)]
    new.d = new._growth()
    new.far = lambda q, t: torch.cat([-new.d * nested_minima(new._distance(new._factors(a, b))).double() for a, b in zip(q.split(200), t.to(q).split(200))])
    return new


@torch.no_grad()
def scores_of(key, seed, device):
    training = stored("bank", seed, key, "bank")
    sets = {n: (stored("evaluation", seed, key, n), images, i) for n, images, i, _ in rows("evaluation", key)}
    N, out, bank = len(training), {}, Bank(training, device)
    order, x = bank.order.to(device), bank.axes.of(training.v)
    q = {n: bank.axes.of(r.v) for n, (r, *_) in sets.items()}
    whole = {n: bank.score(r) for n, (r, *_) in sets.items()}

    def add(ruler, far):
        """far: set -> - d rhobar"""
        for n, s in far.items():
            s = s.cpu().numpy()
            out[f"{n}|{ruler}"], out[f"{n}|{ruler}, all"] = s, s + whole[n]["way"] + whole[n]["broken"]

    for n, s in whole.items():
        out.update({f"{n}|{k}": s[k] for k in ("way", "broken", "-p", "width")})
        out[f"{n}|{NAME}"], out[f"{n}|{NAME}, all"], out[f"{n}|measured width"] = s["far"], s[NAME], sets[n][0].width.numpy()

    v = torch.cat([c.to(device).half() for c in training.v.split(5000)])
    mean = v.double().mean(0).float() if len(v) * v.shape[1] < 2e8 else sum(c.double().sum(0) for c in v.split(5000)).float() / N
    std = (sum((c.float() - mean).double().pow(2).sum(0) for c in v.split(5000)) / N).sqrt().float().clamp_min(1e-6)
    changes = {
        "none": lambda c: c.float() - mean,
        "std": lambda c: (c.float() - mean) / std,
        "unit length": lambda c: torch.nn.functional.normalize(c.float()),
    }
    covariance = torch.zeros(v.shape[1], v.shape[1], device=device)
    for c in v.split(5000):
        covariance += (c.float() - mean).T @ (c.float() - mean) / N
    covariance += 0.1 * covariance.diagonal().mean() * torch.eye(len(covariance), device=device)
    factor = torch.linalg.cholesky(covariance)
    for n, (r, *_) in sets.items():
        z = torch.linalg.solve_triangular(factor, (r.v.to(device).float() - mean).T, upper=False).norm(dim=0)
        out[f"{n}|covariance"] = -z.cpu().double().numpy()
    del covariance, factor
    for ruler, change in changes.items():
        w = torch.cat([change(c).half() for c in v.split(5000)])
        gaps = LogGap(w, order)
        add(ruler, {n: gaps.far(change(r.v.to(device))) for n, (r, *_) in sets.items()})
        if ruler == "none":
            near = torch.cat([gaps.gap(w[a : a + 200].float()).topk(11, 1, largest=False)[0][:, -1] for a in range(0, N, 200)])
            crowd = LogGap(w, order, near.log())
            add("crowd one", {n: crowd.far(change(r.v.to(device))) for n, (r, *_) in sets.items()})
            del crowd
        del w, gaps
        torch.cuda.empty_cache()
    del v

    ends = bank.ends
    parts = lambda c: [c[:, a:b] for a, b in zip(ends, ends[1:])]

    def neighbour(c, k):
        """distance to the k-th nearest training image, in every part [n, parts]"""
        near = [torch.cat([torch.cdist(p, t).topk(k, 1, largest=False)[0][:, -1] for p in a.split(500)]) for a, t in zip(parts(c), parts(x))]
        return torch.stack(near, 1).clamp_min(1e-6)

    def lengths(ruler, of_training, of_set):
        changed = with_lengths(bank, x, of_training)
        add(ruler, {n: changed.far(q[n], of_set(n)) for n in sets})

    lengths("crowd two", neighbour(x, 11), lambda n: neighbour(q[n], 10))  # the image itself is the first
    length = lambda c: torch.stack([p.norm(dim=1) for p in parts(c)], 1).clamp_min(1e-6)
    lengths("length", length(x), lambda n: length(q[n]))
    pixels = {n: contrast(images, i) for n, (_, images, i) in sets.items()}
    own, middle = contrast(CONFIG[key]["train"], kept(len(array(CONFIG[key]["train"])))), bank.effect.tau.median(0)[0].cpu()
    lengths("contrast", (own / own.median())[:, None] * middle, lambda n: (pixels[n] / own.median())[:, None] * middle)

    draw, dealt = np.random.RandomState(seed + 9), np.random.RandomState(seed).permutation(N)
    tau, width = bank.effect.tau, {n: bank.effect.of(None, bank.law.coordinates(q[n])) for n in sets}
    lengths("another image's", tau, lambda n: tau[torch.from_numpy(draw.randint(0, N, len(q[n]))).to(device)])
    lengths("exchanged", tau[torch.from_numpy(dealt).to(device)], lambda n: width[n])
    measured = Measured(bank.axes, training, x, None, None)
    lengths("measured", measured.tau, lambda n: measured.of(sets[n][0], None))
    os.makedirs(f"{OUT}/rulers", exist_ok=True)
    np.savez(f"{OUT}/rulers/{key}_s{seed}.npz", **out)
    log(key, seed, "scored")


def summarize():
    out = {}
    for key in KEYS:
        files = sorted(f for f in os.listdir(f"{OUT}/rulers") if f.startswith(f"{key}_s"))
        z = [np.load(f"{OUT}/rulers/{f}") for f in files]
        for k in z[0].files:
            name, ruler = k.split("|")
            if name != ID_SET[key]:
                pairs = [(s[f"{ID_SET[key]}|{ruler}"], s[k]) for s in z]
                value = [float(np.mean([f(x, y) for x, y in pairs])) for f in (auroc, fpr95)]
                out.setdefault(ruler, {}).setdefault(key, {})[name] = value
    save(out, "rulers.json")
    for ruler, r in out.items():
        a = [np.mean([x[0] for x in r[k].values()]) for k in KEYS]
        print(f"{ruler:30s} {np.mean(a):6.2f}   " + "  ".join(f"{x:6.2f}" for x in a))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=KEYS)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.model:
        for seed in a.seeds.split(","):
            scores_of(a.model, int(seed), device_of(a.gpu))
            torch.cuda.empty_cache()
    if a.summary:
        summarize()

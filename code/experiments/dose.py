"""Images that are broken by a known amount (Section 4.4).

    python experiments/dose.py --model edmc10          -> dose/<model>.json
    python experiments/dose.py --summary               -> dose.json, from the five files

Development images, 1,000 of every set; the bank and the path come from the training images of scripts/extract.py (noise seed 0).  Besides the
natural sets, the in-distribution images are read with a growing share of their 8 x 8 patches in other places ('dose <share>'), with patches
of other sizes in other places ('patch <pixels>'), under each of the five breaks of the paper ('break <name>'), and with less contrast
('contrast <factor>'; for FashionMNIST also with the background left black: 'garment <factor>').  For every set:

    p               quartiles of p(x)
    slope, r2, explained      the law, against the in-distribution images as they are (law.py)
    relative width  median width over that of the in-distribution images
    <score>         AUROC of the in-distribution images as they are against the set
"""

import argparse

from common import *
from law import describe_law, of_sets, variance_along

SHARES = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)


@torch.no_grad()
def measure(key, device):
    net, batch, readings = reader(key, device, kind=Versions), CONFIG[key]["batch"], {}

    def one(name, images, transform="none", version=("image", None, None, None)):
        v, z = [], []
        for a in range(0, len(images), batch):
            p, s = net.run(TRANSFORMS[transform](to_tensor(images[a : a + batch], device)), [version])
            v.append(p[0].half().cpu())
            z.append(s[0].cpu())
        readings[name] = Reading(torch.cat(v), torch.cat(z), net.columns)

    sets = rows("development", key, 1000)
    for name, images, indices, transform in sets:
        one(name, take(images, indices), transform)
    x, side = take(sets[0][1], sets[0][2]), 64 if key == "in64" else 32
    of_the_input = lambda change: ("changed", change, None, None)
    for share in SHARES:
        one(f"dose {share}", x, version=of_the_input(lambda y: jigsaw(y, side // 8, share=share)))
    for patch in [c for c in (1, 2, 4, 8, 16, 32) if c < side]:
        one(f"patch {patch}", x, version=of_the_input(lambda y: jigsaw(y, patch)))
    for version in net.of_the_paper(training=True)[1:]:
        one(f"break {version[0]}", x, version=version)
    for c in (0.25, 0.5, 0.75):
        mean = lambda y: y.mean((1, 2, 3), keepdim=True)
        one(f"contrast {c}", x, version=of_the_input(lambda y: mean(y) + c * (y - mean(y))))
        if key == "fmnist":
            one(f"garment {c}", x, version=of_the_input(lambda y: -1 + c * (y + 1)))
    del net
    log(key, "read", len(readings), "sets")
    bank = Bank(stored("bank", 0, key, "bank"), device)
    scores = {n: bank.score(r) for n, r in readings.items()}
    fit = describe_law(bank.law, of_sets(bank.law, readings, lambda r: bank.axes.of(r.v), device), sets[0][0], variance_along(bank.law))
    s_id, out = scores[sets[0][0]], {}
    for n, s in scores.items():
        out[n] = {
            "p": fit[n]["of_images"],
            "slope": fit[n]["p"],
            "r2": fit[n]["r2"],
            "explained": fit[n]["explained"],
            "relative width": relative_width(s["width"], s_id["width"]),
            **{k: auroc(s_id[k], s[k]) for k in s},
        }
        log(f"  {n:20s} p {np.round(out[n]['p'], 2).tolist()} slope {out[n]['slope']:.2f} R2 {out[n]['r2'] or 0:.2f} AUROC {out[n][NAME]:.1f}")
    save({"id": sets[0][0], "sets": out}, f"dose/{key}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=KEYS)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    if a.model:
        measure(a.model, device_of(a.gpu))
    if a.summary:
        save({k: json.load(open(f"{OUT}/dose/{k}.json")) for k in KEYS}, "dose.json")

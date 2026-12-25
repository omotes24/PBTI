"""How well the width follows from the position of the unbroken image (Section 5.1 and the appendix).

    python experiments/width_from_position.py --model edmc10      -> width_from_position/<model>.json

'unexplained'   for every break the share of the squared displacement of the training images that the linear function leaves, each image
                taken out of its own fit
'axes'          signal axes of every part, and the share of the variance of the positions that lies along them
'agreement'     rank correlation of the width from the position with the width that was measured by breaking the image, inside every set
'relative'      median width of a set over that of the in-distribution test images: [measured, from the position]
'cosh2'         median of cosh(u)^2 over the training images and the channels (the appendix on the two numbers of a channel)
Evaluation images, noise seed 0; reads the features of scripts/extract.py (evaluation: --measure).
"""

import argparse

from scipy.stats import spearmanr

from common import *

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
training = stored("bank", 0, key, "bank")
axes = Axes(training, device)
x = axes.of(training.v)
broken = lambda b: axes.of(training.broken[:, b])
law = Law(x, sum(broken(b) for b in range(len(BREAKS))) / len(BREAKS))
effect = Effect(axes, training, x, law.coordinates(x), broken)
total = sum(((c.to(device).float() - axes.mean) ** 2).sum(0).double() for c in training.v.split(5000))
within, all_ = axes.squares(x).double().sum(0), torch.stack([total[part].sum() for part in axes.sides])
widths = {}
for name, *_ in rows("evaluation", key):
    r = stored("evaluation", 0, key, name)
    widths[name] = r.width.numpy(), effect.whole(None, law.coordinates(axes.of(r.v))).cpu().numpy()
u = [c for part, c in enumerate(training.v[::10].float().split(training.columns, 1)) if part % 2 == 0]
own = widths[ID_SET[key]]
out = dict(
    breaks=list(BREAKS),
    unexplained=effect.unexplained,
    axes=axes.columns,
    kept_variance=(within / all_).tolist(),
    kept_variance_all=float(within.sum() / all_.sum()),
    agreement={n: float(spearmanr(m, q)[0]) for n, (m, q) in widths.items()},
    relative={n: [relative_width(w, w_id) for w, w_id in zip(both, own)] for n, both in widths.items()},
    cosh2=float(np.median(1 + np.sinh(torch.cat(u, 1).numpy()) ** 2)),
)
save(out, f"width_from_position/{key}.json")
log(key, {k: np.round(v, 3).tolist() if isinstance(v, list) and k != "breaks" else v for k, v in out.items()})

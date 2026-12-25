"""The choices of Unstable Bridge, replaced one at a time (tables of the appendix).

    python experiments/choices.py --model edmc10     -> choices/<model>.json: {choice: {alternative: [mean AUROC, mean FPR95]}}

terms                  'all three' (the paper) | two of them | one of them
weight of far, of way, of broken       '0.25' | '0.5' | '1' (the paper) | '2' | '4'
numbers of a channel   'u, w' (the paper) | 'u' | 'w' | 'm, s', divided by the size of the image's maps (root mean square of
                       sqrt(m^2 + s^2) over the channels) | 'u, w with p' (the largest distance p in the place of s)
parts                  'encoder and decoder, u and w' (the paper) | 'encoder and decoder' | 'u and w' | 'one' | 'every block, u and w'
blocks                 of the position: '8 x 8' (the paper) | 'and the first at 16 x 16 of the decoder' | 'and the first two'
breaks                 'T, UD, HS, S16, S8' (the paper) | some of them | 'R, UD, HS, S16, S8' (R: turned by 90 degrees)
axes                   'threshold' (the paper) | 'half as many' | 'twice as many' | '95 % of the variance' | '99 % of the variance'
width                  'from the position' (the paper) | 'measured' (every image is broken)
breaks together        'geometric mean' (the paper) | 'quadratic mean'
distance               'hyperbolic' (the paper) | 'Fisher-Rao' | 'Jeffreys' | 'Bhattacharyya', of two normal distributions with the positions as
                       means and the widths as standard deviations
neighbours             'nested minima' (the paper) | '1/k' (the k-th nearest training image has this weight) | 'nearest' | 'nearest 10' |
                       'nearest 100' | 'all alike'
growth d               'two nearest' (the paper) | 'nearest and tenth': log 10 / mean(rho_10 - rho_1)
broken images          'mean of the five' (the paper): one broken position per training image | one break alone
how broken             'quotient' (the paper) | 'quotient, with itself': every training image is among those that give S and C for it | 'likelihood, with
                       itself': the p of the largest likelihood | 'two distances, with itself': from the broken over from the whole training
                       images | 'two halves': the path from one half of the training images, the counts from the other, both ways
way, images            the broken side: 'T' (the paper) | 'R' | 'UD' | 'PJ' (the 8 x 8 patches shuffled)
way, number            of a block: 'log p' (the paper) | 'log s' | 'w' | 'u', the mean over its channels
way, blocks            'all' (the paper) | 'the 8 x 8 stage' | 'before the 8 x 8 stage'
way, as                'log share' (the paper) | 'log ratio': of two normal distributions with one covariance
far, as                'log density' (the paper) | 'log share'

Development images, 10,000 training images, noise seed 0.
"""

import argparse

from common import *

MOVED, ONLY_STRENGTHS = [*BREAKS, "R"], ["PJ"]
VERSIONS = ["image", *MOVED, *ONLY_STRENGTHS]
PARTS = ["encoder and decoder, u and w", "encoder and decoder", "u and w", "one", "every block, u and w"]
DISTANCES = {  # squared, from l = |v - v'|^2 and the widths a, b
    "Fisher-Rao": lambda l, a, b: 2 * torch.acosh(1 + (l / 2 + (a - b) ** 2) / (2 * a * b)) ** 2,
    "Jeffreys": lambda l, a, b: ((a**2 + l) / b**2 + (b**2 + l) / a**2 - 2).clamp_min(0) / 2,
    "Bhattacharyya": lambda l, a, b: l / (4 * (a**2 + b**2)) + 0.5 * ((a**2 + b**2) / (2 * a * b)).log(),
}


class Longer(Versions):
    """reads two more blocks; u and w of every channel, with s and with p; the mean of log p, log s, w and u of every block"""

    def _attach(self):
        self.end, self.last = self.last, self.last + 1
        super()._attach()

    def _after(self, b):
        def hook(module, inputs, out):
            if self.resolution[b] > 1:
                m, s, p, _ = spread_and_peak(output(out))
                u, w = coordinates(m, s)
                self.z.append(torch.stack([p.log().mean(1), s.log().mean(1), w.mean(1), u.mean(1)], 1))
                if b in self.half or b >= self.end:
                    self.v.append(torch.cat([u, w, *coordinates(m, p)], 1).half())
            if b == self.last:
                raise Stop()
            if b in self.edits:
                return on_maps(out, self._edit(b), lambda h: h)

        return hook

    @torch.no_grad()
    def everything(self, images, versions, moved, transform="none", batch=100):
        """v [n, 1 + moved, columns] of the image and of the first versions after it, z [n, versions, 4, blocks], on the CPU"""
        v, z = [], []
        for i in range(0, len(images), batch):
            x = TRANSFORMS[transform](to_tensor(images[i : i + batch], self.device))
            n, self.edits, self.v, self.z = len(x), {}, [], []
            for j, (_, _, place, change) in enumerate(versions):
                if place:
                    self.edits.setdefault(self.places[place], []).append((slice(j * n, (j + 1) * n), change))
            inputs = torch.cat([change(x) if change else x for _, change, _, _ in versions])
            try:
                self.den(inputs + self.sigma * self.noise_image(tuple(x.shape[1:])), self.sigma)
            except Stop:
                pass
            v.append(torch.cat(self.v, 1).view(len(versions), n, -1)[: 1 + moved].transpose(0, 1).cpu())
            z.append(torch.stack(self.z, 2).view(len(versions), n, 4, -1).transpose(0, 1).cpu())
        return torch.cat(v), torch.cat(z)


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True, choices=KEYS)
p.add_argument("--gpu", type=int, default=0)
a = p.parse_args()
device, key = device_of(a.gpu), a.model
net = reader(key, device, kind=Longer)
grid = (64 if key == "in64" else 32) // 8
versions = net.of_the_paper(training=True) + [
    ("R", lambda x: torch.rot90(x, 1, (2, 3)), None, None),
    ("PJ", lambda x: jigsaw(x, grid), None, None),
]
batch = {"in64": 25, "dpceleba": 50}.get(key, 100)
of_train = net.everything(take(CONFIG[key]["train"], some_kept(key)), versions, len(MOVED), batch=batch)
of_paper = lambda x, t: net.everything(x, net.of_the_paper(), len(BREAKS), t, batch)
of_sets = {n: of_paper(take(x, i), t) for n, x, i, t in rows("development", key)}
log(key, "read", tuple(of_train[0].shape))

blocks = net.stage + [net.end, net.last]  # in the order of the columns: u, then w, of every block; then the two with p
strengths = [b for b in range(net.end + 1) if net.resolution[b] > 1]
begin = dict(zip(blocks, np.cumsum([0] + [4 * net.channels[b] for b in blocks])))


def columns_of(more, parts, with_p=False):
    """the parts of the position: lists of the columns of the stored positions"""
    use = net.stage + [net.end, net.last][:more]
    u = {b: [2 * with_p * net.channels[b] + c for c in range(begin[b], begin[b] + net.channels[b])] for b in use}
    w = {b: [c + net.channels[b] for c in u[b]] for b in use}
    sides = [[b for b in use if net.half.get(b, 1) == h] for h in (0, 1)]
    of = lambda numbers, group: [c for b in group for c in numbers[b]]
    return {
        "encoder and decoder, u and w": [of(q, g) for g in sides for q in (u, w)],
        "encoder and decoder": [of(u, g) + of(w, g) for g in sides],
        "u and w": [of(u, use), of(w, use)],
        "one": [of(u, use) + of(w, use)],
        "every block, u and w": [q[b] for b in use for q in (u, w)],
    }[parts]


def reading(f, numbers="u, w", parts=PARTS[0], breaks=BREAKS, more=0, way="T", number=0, where="all"):
    v, z = f
    groups = columns_of(more, parts, numbers == "u, w with p")
    if numbers in ("u", "w"):
        groups = groups[numbers == "w" :: 2]
    which = [0, *(VERSIONS.index(b) for b in (breaks if v is of_train[0] else BREAKS))]
    p = [v[:, which][:, :, g].float() for g in groups]
    if numbers == "m, s":  # back from u and w, in the parts (side, u) and (side, w)
        for i in range(0, len(p), 2):
            u, w = p[i], p[i + 1]
            p[i], p[i + 1] = w.exp() * torch.tanh(u), w.exp() / torch.cosh(u)
        size = torch.cat([q**2 for q in p], 2).sum(2, keepdim=True).div(sum(q.shape[2] for q in p[::2])).sqrt()
        p = [q / size for q in p]
    chosen = {
        "all": slice(0, len(strengths)),
        "the 8 x 8 stage": [i for i, b in enumerate(strengths) if b in net.stage],
        "before the 8 x 8 stage": [i for i, b in enumerate(strengths) if b < net.first],
    }[where]
    z = [z[:, j, number, : len(strengths)][:, chosen] for j in (0, VERSIONS.index(way) if v is of_train[0] else 0)]
    p = torch.cat(p, 2)
    return Reading(p[:, 0], z[0], [len(g) for g in groups], broken=p[:, 1:], z_T=z[1])


def neighbour_in_place(bank, i):
    """rho of the training images i to the others; the place of the image itself is taken by the next one in the random order"""
    rho = bank.among(i)
    return rho.scatter(1, i[:, None], rho.gather(1, ((i + 1) % bank.N)[:, None]))


class Quadratic(Effect):
    def mean_width(self, squares):
        return (squares * self.moved).sum(1).div(self.moved.sum(0)).clamp_min(1e-12).sqrt()


def fewer(keep):
    """Axes with another number of axes; keep(values, number above the threshold) -> number, values: the squared singular values"""

    class Other(Axes):
        def __init__(self, training, device):
            super().__init__(training, device)
            for i, part in enumerate(self.sides):
                x = torch.cat([(c[:, part].to(device).float() - self.mean[part]).half() for c in training.v.split(5000)])
                values, axes = self._principal(x)
                self.axes[i] = axes[:, : max(1, min(keep(values.clamp_min(0), self.columns[i]), axes.shape[1]))].clone()
            self.columns = [a.shape[1] for a in self.axes]
            self.ends, self.K = np.cumsum([0] + self.columns), sum(self.columns)

    return Other


def share_of_variance(q):
    return lambda values, n: int((values.cumsum(0) < q * values.sum()).sum()) + 1


def other(f):
    def add(total, product, a, b, c, d):
        s, t = 1 / c, 1 / d
        return total + f((2 * (a + b - product) - s**2 - t**2).clamp_min(1e-9), s, t)

    return type("Other", (Bank,), dict(formula=staticmethod(add)))


scores, out = {}, {}


def add(choice, name, values):
    """values: set -> scores"""
    s = {n: {"s": np.asarray(x)} for n, x in values.items()}
    out.setdefault(choice, {})[name] = summary(s, ID_SET[key])["s"][:2]


def try_(choice, name, kind=Bank, **options):
    more = {k: options.pop(k) for k in ("effect", "axes") if k in options}
    training = reading(of_train, **options)
    bank = kind(training, device, **more)
    s = {n: bank.score(reading(f, **options)) for n, f in of_sets.items()}
    add(choice, name, {n: x[NAME] for n, x in s.items()})
    log(choice, name, [round(x, 2) for x in out[choice][name]], "axes", sum(bank.columns))
    save(out, f"choices/{key}.json")
    return bank, s


bank, s = try_("numbers", "u, w")
TERMS = ("far", "way", "broken")
for chosen in (TERMS, TERMS[:2], TERMS[::2], TERMS[1:], ("far",), ("way",), ("broken",), ("-p",)):
    add("terms", ", ".join(chosen), {n: sum(x[k] for k in chosen) for n, x in s.items()})
for k in TERMS:
    for w in (0.25, 0.5, 1, 2, 4):
        add(f"weight of {k}", str(w), {n: x[NAME] + (w - 1) * x[k] for n, x in s.items()})
weights = 1 / torch.arange(1, bank.N + 1, device=device).float()
first = lambda k: lambda rho: rho[:, :k].mean(1)
averages = {"nested minima": None, "1/k": lambda rho: rho @ weights / weights.sum()}
averages.update({"nearest": first(1), "nearest 10": first(10), "nearest 100": first(100), "all alike": first(None)})
for name, average in averages.items():
    values = {}
    for n, f in of_sets.items():
        if average is None:
            values[n] = s[n][NAME]
            continue
        r = reading(f)
        rho = torch.cat([average(bank.distance(r[i : i + 200]).sort(1)[0]).cpu() for i in range(0, len(r), 200)])
        values[n] = s[n]["way"] + s[n]["broken"] - bank.d * rho.double().numpy()
    add("neighbours", name, values)
near = torch.cat([bank.among(i).topk(10, 1, largest=False)[0] for i in torch.arange(bank.N, device=device).split(200)]).double()
tenth = np.log(10) / float((near[:, 9] - near[:, 0]).mean())
add("growth d", "two nearest", {n: x[NAME] for n, x in s.items()})
add("growth d", "nearest and tenth", {n: x[NAME] + (tenth / bank.d - 1) * x["far"] for n, x in s.items()})

# how broken, and the way, in other forms; the far term is the same
training = reading(of_train)
x = bank.axes.of(training.v)
versions = [bank.axes.of(training.broken[:, b]) for b in range(len(BREAKS))]
q = {n: bank.axes.of(reading(f).v) for n, f in of_sets.items()}


def with_broken(name, choice, of, of_training=None):
    """of: coordinates x -> numbers that are larger for more broken images; of_training: these numbers for the training images, if they are not of(x)"""
    share = Share(-(of(x) if of_training is None else of_training))
    add(choice, name, {n: s[n]["far"] + s[n]["way"] + share(-of(q[n])).cpu().numpy() for n in q})


law = Law(x, sum(versions) / len(versions))
of_law = lambda law: lambda c: law.broken(law.coordinates(c))
with_broken("mean of the five", "broken images", of_law(law), law.of_training)
for b, v in zip(BREAKS, versions):
    one = Law(x, v)
    with_broken(b, "broken images", of_law(one), one.of_training)


def likelihood(c):
    """the p of the largest likelihood of N(0, c S^(1/2) exp(p H) S^(1/2)), c free"""
    e, h = law.coordinates(c).pow(2).double(), law.log_factor.double()
    p, mean = torch.zeros(len(e), device=e.device).double(), h.mean()
    for _ in range(15):
        w = e * (-p[:, None] * h).exp()
        w = w / w.sum(1, keepdim=True)
        m = w @ h
        p = p + ((m - mean) / (w @ h.pow(2) - m * m)).clamp(-0.5, 0.5)
    return p


shift = law.coordinates((sum(versions) / len(versions)).mean(0))
distances = lambda c: law.coordinates(c).pow(2).sum(1).log() - ((law.coordinates(c) - shift).pow(2) / law.log_factor.exp()).sum(1).log()
with_broken("quotient", "how broken", of_law(law), law.of_training)
with_broken("quotient, with itself", "how broken", of_law(law))
with_broken("likelihood, with itself", "how broken", likelihood)
with_broken("two distances, with itself", "how broken", distances)
halves = 0
for i in (0, 1):
    mine, others = torch.arange(i, len(x), 2, device=device), torch.arange(1 - i, len(x), 2, device=device)
    middle = x[mine].mean(0)
    half = of_law(Law(x[mine] - middle, sum(v[mine] for v in versions) / len(versions)))
    share = Share(-half(x[others] - middle))
    halves = {n: share(-half(c - middle)) / 2 + (halves[n] if i else 0) for n, c in q.items()}
add("how broken", "two halves", {n: s[n]["far"] + s[n]["way"] + halves[n].cpu().numpy() for n in q})
z, z_T = training.z.double().to(device), training.z_T.double().to(device)
middle = (z.mean(0) + z_T.mean(0)) / 2
ratio = {n: ((middle - reading(f).z.double().to(device)) @ bank.way).cpu().numpy() for n, f in of_sets.items()}
add("way, as", "log share", {n: v[NAME] for n, v in s.items()})
add("way, as", "log ratio", {n: v[NAME] - v["way"] + ratio[n] for n, v in s.items()})
share_far = Share(torch.cat([-bank.d * nested_minima(neighbour_in_place(bank, i)) for i in torch.arange(bank.N, device=device).split(200)]))
add("far, as", "log density", {n: v[NAME] for n, v in s.items()})
add("far, as", "log share", {n: v[NAME] - v["far"] + share_far(torch.from_numpy(v["far"]).to(device)).cpu().numpy() for n, v in s.items()})
save(out, f"choices/{key}.json")
log("how broken", {n: round(v[0], 2) for n, v in out["how broken"].items()})
del x, versions, training
torch.cuda.empty_cache()

for name in ("u", "w", "m, s", "u, w with p"):
    try_("numbers", name, numbers=name)
for name in PARTS[1:]:
    try_("parts", name, parts=name)
for name, keep in {
    "half as many": lambda values, n: n // 2,
    "twice as many": lambda values, n: 2 * n,
    "95 % of the variance": share_of_variance(0.95),
    "99 % of the variance": share_of_variance(0.99),
}.items():
    try_("axes", name, axes=fewer(keep))
try_("width", "measured", effect=Measured)
try_("breaks together", "quadratic mean", effect=Quadratic)
for name, f in DISTANCES.items():
    try_("distance", name, kind=other(f))
of_the_image, of_a_map = tuple(OF_THE_INPUT), ("S16", "S8")
one_less = [tuple(b for b in BREAKS if b != c) for c in BREAKS]
for b in [of_the_image, of_a_map, ("T", "UD"), ("HS", *of_a_map), ("T", *of_a_map), ("R", "UD", "HS", *of_a_map), *one_less]:
    try_("breaks", ", ".join(b), breaks=b)
for more, name in ((1, "and the first at 16 x 16 of the decoder"), (2, "and the first two")):
    try_("blocks", name, more=more)
for name in ("R", "UD", "PJ"):
    try_("way, images", name, way=name)
for number, name in ((1, "log s"), (2, "w"), (3, "u")):
    try_("way, number", name, number=number)
for name in ("the 8 x 8 stage", "before the 8 x 8 stage"):
    try_("way, blocks", name, where=name)

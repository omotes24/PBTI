"""The score (Section 5): the training images are counted three times.

    S(x) = - d rhobar(x)  +  log P_way(x)  +  log P_broken(x)                                                                (Eq. 12)

    - d rhobar     log of the number of training images near x, up to a constant                          (how far)
    P_way          share of the training images that have moved at least as far the way that breaking moves them   (which way)
    P_broken       share of the training images that are at least as broken as x                           (how broken)

All three terms are logarithms of numbers of training images, so they are added as they are.  A larger S means more in-distribution.

Signal axes.  The position of an image has thousands of coordinates, most of them noise.  In every part of the position the principal axes
of the training images are kept whose singular value lies above the optimal threshold for an unknown noise level (Gavish and Donoho,
2014).  From here on an image is its K coordinates x on these axes.  K is much smaller than the number of training images, so that every
matrix below is inverted as it is.

How broken.  S and C are the covariances of the training images and of their broken versions (the mean of the five for every image).  In the
coordinates y = S^(-1/2) x the training images have the covariance 1 and the broken ones exp(H): H is the tangent, at S, of the shortest
path from S to C.  With the eigenvalues log lambda_k of H and the energies y_k^2 along its eigenvectors,

    b(x) = y' H y / y' y = sum_k y_k^2 log lambda_k / sum_k y_k^2                                                             (Eq. 5)

An image whose energies are proportional to lambda_k^p, p of the way along the path, has b = sum lambda_k^p log lambda_k / sum lambda_k^p,
which grows with p: p(x), 0 for a whole image and 1 for a broken one, is b(x) on another scale.  For a training image, S and C come from the
others, so that it is treated like an image that is judged.

How far.  Least squares gives the displacement that a break B causes as a linear function of x, and with it the width of an image that was
never broken, tau = |M_B x + a_B|, in every part; for a training image, from the function without this image.  In one part an image is a
point (x, tau) of the upper half space:

    cosh rho(x, x') = (|x - x'|^2 + tau^2 + tau'^2) / (2 tau tau')                                                            (Eq. 9)

rho^2 is averaged over the four parts.  The training images, in a random order, are cut into groups of m = 1, 2, 4, ..., N, and

    rhobar(x) = mean over m of the mean over the groups of the smallest rho(x, x') in a group                                   (Eq. 10)

The number of training images within the distance rho grows like exp(d rho); then the second neighbour is 1 / d farther away than the first,
and d is read off the training images.

Which way.  g = Cov(z)^(-1) (mean of z over the transposed training images - mean of z over the training images), z: the strengths of the blocks.

Everything comes in closed form from the training images and their broken versions; there is no weight and no other number to choose.
"""

import math

import numpy as np
import torch
from scipy.stats import rankdata

NAME = "Unstable Bridge"
CHUNK = 5000


def threshold(beta):
    """Gavish and Donoho (2014): the threshold for the singular values of a matrix whose noise level is unknown, in units of their median;
    beta: the shorter side of the matrix over the longer one.  It is lambda(beta) / sqrt(median of the Marchenko-Pastur distribution)"""
    low, high = (1 - math.sqrt(beta)) ** 2, (1 + math.sqrt(beta)) ** 2
    angle = np.linspace(0, math.pi, 200001)
    x = (low + high) / 2 - (high - low) / 2 * np.cos(angle)
    density = np.sqrt(np.maximum((high - x) * (x - low), 0)) / np.maximum(x, 1e-300) * np.sin(angle)
    below = np.concatenate([[0], np.cumsum(density[1:] + density[:-1])])
    median = np.interp(below[-1] / 2, below, x)
    return math.sqrt((2 * (beta + 1) + 8 * beta / (beta + 1 + math.sqrt(beta**2 + 14 * beta + 1))) / median)


class Axes:
    """The signal axes of every part of the position.

    axes = Axes(training, device)      training: Reading of the training images
    axes.of(v)                         coordinates [n, K] of positions [n, D], the parts one after another
    axes.columns, axes.ends            how many axes each part has, and where the parts begin and end
    """

    def __init__(self, training, device):
        N, ends = len(training), np.cumsum([0] + list(training.columns))
        self.device, self.sides = device, [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])]
        self.mean = (sum(c.to(device).double().sum(0) for c in training.v.split(CHUNK)) / N).float()
        self.axes = []
        for part in self.sides:
            x = torch.cat([(c[:, part].to(device).float() - self.mean[part]).half() for c in training.v.split(CHUNK)])
            values, axes = self._principal(x)
            values = values[: min(x.shape)].clamp_min(0).sqrt()
            keep = int((values > threshold(min(x.shape) / max(x.shape)) * values.median()).sum())
            self.axes.append(axes[:, :keep].clone())
            del x, values, axes
        self.columns = [a.shape[1] for a in self.axes]
        self.ends, self.K = np.cumsum([0] + self.columns), sum(self.columns)

    @staticmethod
    def _principal(x):
        """the squared singular values of x [N, D], the largest first, and the axes [D, .] that belong to them"""
        N, D = x.shape
        if D <= max(N, CHUNK):
            squares = sum(c.float().T @ c.float() for c in x.split(CHUNK))
            values, axes = torch.linalg.eigh(squares)
            return values.flip(0), axes.flip(1)
        values, left = torch.linalg.eigh(sum(c.float() @ c.float().T for c in x.split(CHUNK, 1)))
        values, left = values.flip(0), left.flip(1)[:, : N // 2]  # more columns than images; fewer than half of the values lie above the threshold
        return values, torch.cat([c.float().T @ left for c in x.split(CHUNK, 1)]) / values[: N // 2].clamp_min(1e-9).sqrt()

    def of(self, v):
        out = []
        for c in v.split(CHUNK):
            c = c.to(self.device).float()
            out.append(torch.cat([(c[:, part] - self.mean[part]) @ a for part, a in zip(self.sides, self.axes)], 1))
        return torch.cat(out)

    def squares(self, x):
        """squared length of every part [n, parts] of coordinates [n, K]"""
        return torch.stack([c.pow(2).sum(1) for c in x.split(self.columns, 1)], 1)


class Effect:
    """What the breaks do to an image, as a linear function of its coordinates y (Eq. 7): least squares over the training images.  The coordinates
    y of the training images have mean 0 and covariance 1, so the coefficients are the covariances of y with the displacements.

    effect.tau                widths of the training images [N, parts], each from the function without that image
    effect.of(reading, y)     widths [n, parts] of other images with the coordinates y (Law.coordinates)
    effect.whole(reading, y)  log width of the whole position [n]: geometric mean over the breaks
    effect.unexplained        for every break the share of the squared displacement that the function leaves (leave-one-out)
    """

    def __init__(self, axes, training, x, y, broken):
        """x, y [N, .]: the coordinates of the training images; broken: a function that gives x of their versions under break b"""
        self.axes, self.breaks, N = axes, training.broken.shape[1], len(x)
        own = ((1 + y.pow(2).sum(1)) / N).clamp_max(0.999)[:, None]
        shifts, maps, squares, self.unexplained = [], [], [], []
        for b in range(self.breaks):
            moved = broken(b) - x
            a_B = moved.mean(0)
            M_B = y.T @ (moved - a_B) / N
            left = (moved - a_B - y @ M_B) / (1 - own)
            squares.append(axes.squares(moved - left))
            self.unexplained.append(float(left.pow(2).sum() / moved.pow(2).sum()))
            shifts.append(a_B)
            maps.append(M_B)
        self.shift, self.maps = torch.cat(shifts), torch.cat(maps, 1).half()
        squares = torch.stack(squares, 1)
        # a break that does not move a part has no width there (S8 in a stage with one block in the encoder)
        self.moved = (squares.median(0)[0] > 1e-6).float()
        self.tau = self.mean_width(squares)

    def mean_width(self, squares):
        """geometric mean over the breaks, from the squared lengths [n, breaks, parts]"""
        return (squares.clamp_min(1e-9).log() * self.moved).sum(1).div(2 * self.moved.sum(0)).exp()

    def squares(self, y):
        """squared lengths [n, breaks, parts] of the displacements that the function gives"""
        moved = (y.half() @ self.maps).float() + self.shift
        return self.axes.squares(moved.view(len(y) * self.breaks, -1)).view(len(y), self.breaks, -1)

    def of(self, r, y):
        return self.mean_width(self.squares(y))

    def whole(self, r, y):
        return self.squares(y).sum(2).clamp_min(1e-12).log().mean(1) / 2


class Measured:
    """In the place of Effect: the widths measured by breaking every image, also those that are judged (their readings need measure=True)."""

    def __init__(self, axes, training, x, y, broken):
        lengths = torch.cat([training[i : i + CHUNK].measured() for i in range(0, len(training), CHUNK)])
        self.device, self.moved = x.device, (lengths.median(0)[0] > 1e-3).float()
        self.tau = self.of_lengths(lengths)

    def of_lengths(self, lengths):
        """geometric mean over the breaks, of lengths [n, breaks, parts]"""
        moved = self.moved.to(lengths.device)
        return (lengths.clamp_min(1e-5).log() * moved).sum(1).div(moved.sum(0)).exp().to(self.device)

    def of(self, r, y):
        return self.of_lengths(r.measured())

    def whole(self, r, y):
        return r.width.to(self.device)


def normalized(logits):
    """exp of every row over its sum.  (softmax of PyTorch 2.5 gives wrong rows for some lengths on the GPU in double precision, for example 911.)"""
    w = (logits - logits.amax(1, keepdim=True)).exp()
    return w / w.sum(1, keepdim=True)


class Law:
    """The bridge from the whole to the broken training images, in the coordinates y in which the covariance of the first is 1 and that of the
    second is diagonal.

    law = Law(x, broken)           x [N, K]: coordinates of the training images (mean 0);  broken [N, K]: those of the mean of their versions
    law.of_training [N]            b of the training images, each with S and C from the others: like the images that are judged
    law.log_factor [K]             eigenvalues log lambda of H (Eq. 3), ascending
    law.coordinates(x) [n, K]      y; the mean of y_k^2 is 1 over the training images and lambda_k over the broken ones
    law.broken(y) [n]              b(x) (Eq. 5)
    law.degree(b) [n]              p(x): the place on the bridge where b has this value
    """

    def __init__(self, x, broken):
        N, moved = len(x), broken - broken.mean(0)
        self.others = N - 1
        S, C = (x.T @ x / N).double(), (moved.T @ moved / N).double()
        size, axes = torch.linalg.eigh(S)
        there = size > size[-1] * torch.finfo(torch.half).eps ** 2  # directions that the stored positions can resolve (all of them in the five models)
        whiten = axes[:, there] * size[there].rsqrt()
        factor, turn = torch.linalg.eigh(whiten.T @ C @ whiten)
        self.log_factor = factor.clamp_min(1e-9).log().float()
        self.to_y = (whiten @ turn).float()
        self.places = torch.linspace(-4, 4, 8001, device=x.device).double()
        self.values = normalized(self.places[:, None] * self.log_factor.double()) @ self.log_factor.double()
        self.of_training = torch.cat([self._without(*pair) for pair in zip(x.split(CHUNK), moved.split(CHUNK))])

    def _without(self, x, moved):
        """b [n] of training images, each with the covariances of the other n = N - 1 images.  Up to a common factor these are 1 - y y' / n and
        diag(lambda) - c c' / n in the coordinates y, c being those of the broken position.  With e = y / |y| the first has the inverse square
        root 1 + a e e', a = (1 - |y|^2 / n)^(-1/2) - 1, and b = e' log(M) e with

            M = (1 + a e e') (diag(lambda) - c c' / n) (1 + a e e') = diag(lambda) + U W U',   U = [e, lambda e, c + a (e'c) e]

        log(M) is the integral of 1 / (1 + t) - (M + t)^(-1) over t > 0, the inverse follows from that of a matrix of 3 x 3, and the sum over
        t = exp(k / 2), k = ..., -1, 0, 1, ... is exact to rounding, because the integrand is analytic in log t."""
        y, c, factor, n = (x @ self.to_y).double(), (moved @ self.to_y).double(), self.log_factor.double().exp(), self.others
        steps = torch.arange(float(self.log_factor.min()) - 22, float(self.log_factor.max()) + 22, 0.5, device=x.device).double()
        t, eye = steps.exp(), torch.eye(3, device=x.device).double()
        inverse, square = 1 / (factor[:, None] + t), y.pow(2).sum(1)
        e, a = y / square.sqrt()[:, None], 1 / (1 - (square / n).clamp_max(0.999)).sqrt() - 1
        c = c + (a * (e * c).sum(1))[:, None] * e
        ee, ec, cc = e.pow(2) @ inverse, (e * c) @ inverse, c.pow(2) @ inverse
        middle, along = e.pow(2) @ factor, (e * c).sum(1)[:, None]
        el = 1 - t * ee
        G = torch.stack([ee, el, ec, el, middle[:, None] - t * el, along - t * ec, ec, along - t * ec, cc], 2).view(len(y), len(t), 3, 3)
        W = torch.zeros(len(y), 1, 3, 3, device=x.device).double()
        W[:, 0, 0, 0], W[:, 0, 0, 1], W[:, 0, 1, 0], W[:, 0, 2, 2] = a * a * middle, a, a, -1 / n
        less = (G[..., :1].transpose(2, 3) @ torch.linalg.solve(eye + W @ G, W @ G[..., :1]))[..., 0, 0]
        return ((1 / (1 + t) - ee + less) @ t / 2).float()

    def coordinates(self, x):
        return x @ self.to_y

    def broken(self, y):
        e = y.pow(2)
        return e @ self.log_factor / e.sum(1)

    def degree(self, b):
        i = torch.searchsorted(self.values, b.double()).clamp(1, len(self.values) - 1)
        low, high = self.values[i - 1], self.values[i]
        return self.places[i - 1] + (self.places[i] - self.places[i - 1]) * ((b.double() - low) / (high - low)).clamp(0, 1)


def add_rho2(total, product, a, b, c, d):
    """total + rho^2 [n, N] of one part.  product: x x';  a [n, 1] = (|x|^2 + tau^2) / 2, c [n, 1] = 1 / tau;  b, d [1, N]: the same of the
    training images"""
    return total + torch.acosh(((a + b - product) * (c * d)).clamp_min(1)).pow(2)


def nested_minima(rho):
    """mean over m = 1, 2, 4, ... of the mean over groups of m columns of the smallest value in a group (Eq. 10)"""
    total, sizes = rho.mean(1), 1
    while rho.shape[1] > 1:
        if rho.shape[1] % 2:
            rho = torch.cat([rho, rho[:, -1:]], 1)
        rho = torch.minimum(rho[:, ::2], rho[:, 1::2])
        total, sizes = total + rho.mean(1), sizes + 1
    return total / sizes


class Share:
    """log of the share of the training images that are at least as unfamiliar as x, x being one of them: (1 + number) / (1 + N).
    of_training: a number for every training image, larger = more familiar"""

    def __init__(self, of_training):
        self.sorted = of_training.double().sort()[0]

    def __call__(self, value):
        number = torch.searchsorted(self.sorted, value.double(), right=True)
        return (number + 1).double().log() - math.log(len(self.sorted) + 1)


class Bank:
    """The training images that are kept.

    bank = Bank(training, device)     training: Reading of these images, read with training=True
    bank.score(reading)               {"Unstable Bridge": S, "far": - d rhobar, "way": log P_way, "broken": log P_broken, "-p", "position",
                                      "width"}, each [n]

    -p          minus p(x), how broken the image is: 0 whole, 1 broken
    position    without a ruler: - the nested minima of log |x - x'|
    width       without the positions of the training images: log width of the whole position
    effect      the class that gives the widths; another one can be passed for the experiments
    """

    formula = staticmethod(add_rho2)

    def __init__(self, training, device, effect=Effect, axes=Axes, compiled=False, seed=0):
        self.device, self.N, self.axes = device, len(training), axes(training, device)
        self.order = torch.from_numpy(np.random.RandomState(seed).permutation(self.N))  # the groups are random
        self.columns, self.ends = self.axes.columns, self.axes.ends
        self.add = torch.compile(self.formula) if compiled else self.formula
        self.average = torch.compile(nested_minima) if compiled else nested_minima
        x, versions = self.axes.of(training.v), range(training.broken.shape[1])
        broken = lambda b: self.axes.of(training.broken[:, b])
        self.law = Law(x, sum(broken(b) for b in versions) / len(versions))
        y = self.law.coordinates(x)
        self.effect = effect(self.axes, training, x, y, broken)
        self.share_broken = Share(-self.law.of_training)
        order = self.order.to(device)
        self.tau = self.effect.tau[order]
        self.bank = [(a, half.T, one.T) for a, half, one in self._factors(x[order], self.tau)]
        del x, y
        self.d = self._growth()
        self.way = None if training.z_T is None else self._direction(training)
        self.share_way = None if self.way is None else Share(self.along(training))

    def _factors(self, x, tau):
        """for every part: the coordinates in half precision, (|x|^2 + tau^2) / 2 and 1 / tau"""
        half = (self.axes.squares(x) + tau**2) / 2
        return [(c.half(), half[:, p, None], 1 / tau[:, p, None]) for p, c in enumerate(x.split(self.columns, 1))]

    def _distance(self, factors):
        total = torch.zeros(len(factors[0][0]), self.N, device=self.device)
        for (x, a, c), (y, b, d) in zip(factors, self.bank):
            total = self.add(total, x @ y.T, a, b, c, d)
        return (total / len(self.columns)).sqrt()

    @torch.no_grad()
    def distance(self, r):
        """rho [n, N] (Eq. 9, averaged over the parts), the training images in the order bank.order"""
        x = self.axes.of(r.v)
        return self._distance(self._factors(x, self.effect.of(r, self.law.coordinates(x))))

    @torch.no_grad()
    def among(self, i):
        """rho of the training images i to all of them, each infinitely far from itself"""
        rho = self._distance([(x[i], b[0, i, None], d[0, i, None]) for x, b, d in self.bank])
        rho[torch.arange(len(i)), i] = math.inf
        return rho

    @torch.no_grad()
    def gap(self, r):
        """|x - x'| [n, N], without a ruler; the training images in the order bank.order"""
        x = self.axes.of(r.v)
        l2 = torch.zeros(len(x), self.N, device=self.device)
        for c, (y, b, d) in zip(x.split(self.columns, 1), self.bank):
            l2 += c.pow(2).sum(1, keepdim=True) + 2 * b - 1 / d**2 - 2 * (c.half() @ y.T)
        return l2.clamp_min(1e-9).sqrt()

    def _growth(self):
        """d: one over the mean distance from the nearest training image to the second nearest, over all training images"""
        near = [self.among(i).topk(2, 1, largest=False)[0] for i in torch.arange(self.N, device=self.device).split(200)]
        near = torch.cat(near).double()
        return 1 / float((near[:, 1] - near[:, 0]).mean())

    def _direction(self, training):
        """g (Eq. 11)"""
        z = training.z.double().to(self.device)
        shift = training.z_T.double().to(self.device).mean(0) - z.mean(0)
        return torch.linalg.solve(torch.atleast_2d(torch.cov(z.T)), shift)

    def along(self, r):
        """- g z: how far the image lies from the transposed training images, on the line that separates them best from the others"""
        return -(r.z.to(self.device).double() @ self.way)

    def terms(self, r):
        """- d rhobar, log P_way, log P_broken, b and the coordinates y"""
        x = self.axes.of(r.v)
        y = self.law.coordinates(x)
        rho, b = self._distance(self._factors(x, self.effect.of(r, y))), self.law.broken(y)
        way = torch.zeros(len(x), device=self.device).double() if self.way is None else self.share_way(self.along(r))
        return -self.d * self.average(rho).double(), way, self.share_broken(-b), b, y

    @torch.no_grad()
    def score(self, r, batch=200):
        out = {}
        for i in range(0, len(r), batch):
            q = r[i : i + batch]
            far, way, broken, b, y = self.terms(q)
            s = {"far": far, "way": way, "broken": broken, "-p": -self.law.degree(b)}
            s["position"], s["width"] = -self.average(self.gap(q).log()), self.effect.whole(q, y)
            for k, v in {NAME: far + way + broken, **s}.items():
                out.setdefault(k, []).append(v.double().cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items()}


def auroc(s_id, s_ood):
    """AUROC (%) of the in-distribution images against the others; ties count one half"""
    r, n, m = rankdata(np.concatenate([s_id, s_ood])), len(s_id), len(s_ood)
    return 100 * float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def fpr95(s_id, s_ood):
    """share (%) of the other images that pass at the threshold that keeps 95 % of the in-distribution images"""
    return 100 * float((np.asarray(s_ood) >= np.quantile(s_id, 0.05)).mean())

# Unstable Bridge: code and results

Code of the paper "Unstable Bridge: Out-of-Distribution Images Are Partly Broken Training Images": the detector, CFS as the closest prior detector, every experiment of the paper, the image lists, and the results behind the tables and figures.

```
unstable_bridge/    the detector
  network.py          one pass of a frozen network -> positions and strengths of an image; the five breaks        (Section 3)
  score.py            signal axes, the bridge and p(x), widths, the three counts, the score S(x), AUROC, FPR95    (Sections 3.3, 4 and 5)
  models.py           the five generative models as denoisers D(y, sigma)
  data.py             configurations, noise level, image arrays and lists
scripts/            extract.py -> score.py -> evaluate.py: the main comparison
prior_detectors/    cfs.py: CFS and CFS-kNN; slower/: seven of the eight slower detectors
experiments/        the other experiments, one script each (table below)
other_models/       ADM, EDM2 (512 x 512), DiT, U-ViT, flow matching, VAE                                       (Section 6.4)
train/              the networks trained by us: diffusion, flow matching, VAE
data_prep/          from the distributed files to the image arrays
splits/             the image lists of every experiment
configs/            checkpoints, noise schedules and blocks of the five models; blocks of CFS
results/            the numbers of the paper; tables.py prints its tables from them
```

## The law

Breaking the arrangement of the training images multiplies the spread of the response of a frozen generative model by a factor lambda_k along every one of K axes. Out-of-distribution images, which are never broken, are spread along the same axes by nearly lambda_k^p, with one number p for a set of images: 0 for the training images as they are, 1 for the broken ones. All 38 pairs of the main comparison lie between 0 and 1. `experiments/law.py` measures it.

## The detector

An image x that is judged goes through the network once, as x + sigma eps, with one noise image eps for all images, and only up to the first decoder block at 16 x 16. Only the training images are broken, in five ways that change no value: at the input, rows and columns are exchanged (T), the image is turned upside down (UD), or it is shifted by half its size in both directions (HS); inside the network, the places of the feature map are shuffled at the entrance of the 8 x 8 stage (S16), or after its first block (S8).

**Position.** Every channel of the 8 x 8 stage gives two numbers, u = arsinh(m / s) and w = log sqrt(m^2 + s^2), with m the mean and s the standard deviation of its map, in four parts: u and w of the encoder, u and w of the decoder. In every part the principal axes of the training images are kept whose singular value lies above the optimal threshold for an unknown noise level (Gavish and Donoho, 2014). From here on, an image is its K coordinates x on these axes.

**How broken.** S is the covariance of the training images, C that of their broken versions (the mean of the five for every image). exp(H) = S^(-1/2) C S^(-1/2), and with y = S^(-1/2) x

    b(x) = y' H y / y' y.

b grows with the place p(x) on the shortest path from S to C, and it is the locally most powerful test of p = 0 against p > 0. For a training image, S and C come from the others.

**Three counts.** The score is the sum of three logarithms of numbers of training images:

    S(x) = - d rhobar(x)            how many lie near x: hyperbolic distance of the pairs (position, width), the width being the length by which the
                                    breaks would move the image, a linear function of x from least squares over the training images
         + log P_way(x)             how many have moved at least as far towards the transposed training images, in the strengths of the blocks
         + log P_broken(x)          how many are at least as broken as x

Larger means more in-distribution. There is no weight, no ridge, no number of neighbours and no other number to choose; no out-of-distribution image is needed.

```python
import torch
from unstable_bridge import data
from unstable_bridge.score import Bank

device = torch.device("cuda")
net = data.reader("edmc10", device)                                    # the CIFAR-10 model; compiled=True: faster, after a minute or two
training = data.read(net, "cifar10_train", data.kept(50000), training=True)   # the training images, with their broken versions
bank = Bank(training, device)
scores = bank.score(data.read_images(net, images))                     # images: uint8 [n, 32, 32, 3]
scores["Unstable Bridge"], -scores["-p"]                               # S(x), larger = more in-distribution;  p(x), 0 whole, 1 broken
```

For another network, pass a denoiser `den(y, sigma)`, the module that holds its blocks, two sample images and sigma to `unstable_bridge.network.Reader`. Its blocks are found by their names (`BLOCK_NAMES` in `network.py`).

## Setup

Python 3 with the packages of `requirements.txt` and a CUDA GPU. The paper used PyTorch 2.5.1 (CUDA 12.1) on an RTX 2080 Ti (11 GB), with fp16 autocast.

Everything lives in one work folder, `$BRIDGE_ROOT` (default `~/bridge_work`):

```
$BRIDGE_ROOT/ckpt/       checkpoints, under the file names of configs/models.json
$BRIDGE_ROOT/ext/        third-party code: edm, edm2, improved-diffusion; guided-diffusion, U-ViT for the other models
$BRIDGE_ROOT/data/raw/   distributed files of the data sets
$BRIDGE_ROOT/data/npy/   image arrays, written by data_prep/
$BRIDGE_ROOT/runs/       what the scripts write
```

Third-party code, cloned under these names: [edm](https://github.com/NVlabs/edm) (commit 008a4e5), [edm2](https://github.com/NVlabs/edm2) (4bf8162), [improved-diffusion](https://github.com/openai/improved-diffusion) (1bc7bbb), [guided-diffusion](https://github.com/openai/guided-diffusion) (22e0df8), [U-ViT](https://github.com/baofff/U-ViT).

| in-distribution | key | checkpoint and its source | file in `ckpt/` | code |
|---|---|---|---|---|
| CIFAR-10 | `edmc10` | EDM, unconditional, VP ([file](https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-uncond-vp.pkl)) | `edm-cifar10-32x32-uncond-vp.pkl` | edm |
| SVHN | `l6svhn` | VP-SDE model of Kamkari et al. (2024): `diffusion_svhn_regretless_ixiwzx2l_final` of [dgm_ood_detection](https://github.com/layer6ai-labs/dgm_ood_detection), renamed | `layer6_svhn_vpsde.pt` | diffusers |
| CelebA | `dpceleba` | iDDPM model of [DiffPath](https://github.com/clear-nus/diffpath) (Heng et al., 2024): [`celeba_ema_0.9999_499999.pt`](https://huggingface.co/ajrheng/diffpath/resolve/main/celeba_ema_0.9999_499999.pt), renamed | `diffpath_celeba32.pt` | improved-diffusion |
| ImageNet-64 | `in64` | EDM2-XS, unconditional ([file](https://nvlabs-fi-cdn.nvidia.com/edm2/raw-snapshots/edm2-img64-xs-uncond/edm2-img64-xs-uncond-2147483-0.100.pkl)) | `edm2-img64-xs-uncond-2147483-0.100.pkl` | edm2 |
| FashionMNIST | `fmnist` | trained by us: `python train/diffusion.py --data g32_fmnist_train --out fmnist_s` | `fmnist_s/final.pt` | edm |

The public weights are used as they are; neither they nor ours are part of this repository. A network trained again will not have identical weights. EDM and EDM2 define modules of the same names, so the two kinds are never loaded in one process. The files of the other generative models are listed in `other_models/generators.py`.

## Data

Image sets are uint8 arrays `<name>.npy`, [N, H, W, 3] or [N, H, W]. `data_prep/sources.py` lists the folders of the data sets that have to be obtained by hand; the rest is downloaded.

| script | arrays |
|---|---|
| `prep_data.py`, `prep_gray.py`, `make_g32.py`, `make_synthetic.py` | 32 x 32: CIFAR-10, CIFAR-100, SVHN, CelebA, Textures, TinyImageNet, LSUN-fix, ImageNet-fix, ImageNet-32, Places365; grey: FashionMNIST, MNIST, KMNIST, Omniglot, notMNIST; noise and constant images |
| `prep_64.py` | ImageNet-64: ImageNet, SSB-hard, NINCO, iNaturalist, Textures, OpenImage-O (lists of OpenOOD v1.5), Places365, CelebA |
| `prep_newood.py`, `prep_newood3.py`, `prep_eurosat.py` | images from other sources: STL-10, Pets, Aircraft, Caltech-101, Food-101, Flowers-102, GTSRB, SST-2, EuroSAT, ... |
| `prep_256.py`, `lsun_stream.py` | 256 x 256: ImageNet and LSUN |
| `prep_unused.py` | the sets that were not used while the method was made |
| `prep_latents.py` | latents for EDM2 (512 x 512) and DiT |

`splits/<split>/<key>.json` holds rows `[set, array, indices, transform]`; the first row is the in-distribution set.

| split | images per set | used for |
|---|---|---|
| `development` | up to 1,000 | the form of the method; images broken by a known amount |
| `evaluation` | 2,000 | the main comparison |
| `evaluation_500` | 500 | the comparison with the eight slower detectors |
| `unused_sets` | 500 | 20 pairs with sets that were not used while the method was made |
| `other_sources`, `shared_benchmark`, `other_models` | 1,000 or 2,000; all; 300 to 2,000 | Section 6.4 and the appendix |

No development image is in `evaluation`, `evaluation_500` or `other_models`. `evaluation` and `evaluation_500` share some images.

## The main comparison

```bash
for m in edmc10 l6svhn dpceleba in64 fmnist; do
  python scripts/extract.py --model $m --split bank                    # the training images, with their broken versions
  python scripts/extract.py --model $m --split evaluation --measure    # --measure breaks these images too: only for the comparison with measured widths
  python scripts/score.py --model $m --split evaluation
  python prior_detectors/cfs.py --model $m --split evaluation
done
python scripts/evaluate.py --split evaluation --json main.json \
  --also $BRIDGE_ROOT/runs/scores_cfs/evaluation=
```

`main.json` has AUROC, FPR95 and 95 % intervals of every pair, every data set and the mean of the five, for Unstable Bridge, its three terms (`far`, `way`, `broken`), p(x) itself (`-p`), the position alone, the width alone, Unstable Bridge with measured widths (`measured`), and CFS. The average is over the noise seeds 0, 1 and 2. The form of the method was fixed on the training images and the images of `development`; the images of `evaluation` were not used for it.

With `--images 10000`, `cfs.py` keeps 10,000 training images in place of 50,000. CFS-kNN is slightly better so on ImageNet-64; `cfs_10000.json` has these values (`evaluate.py --split evaluation --models in64 --also $BRIDGE_ROOT/runs/scores_cfs/evaluation_10000= --json cfs_10000.json`).

`extract.py` compiles the blocks of the network (`torch.compile`), which takes a minute or two at its start and gives the same numbers up to rounding; `--plain` leaves it out.

## The other experiments

| script | content | results |
|---|---|---|
| `law.py` | the law: spread of every set along the axes of the bridge, its place p, the fit; also for the other generative models, for the bridge to JPEG images, and with 10,000 training images | `law.json` |
| `dose.py` | in-distribution images with a growing share of their patches in other places, with less contrast, under every break | `dose.json` |
| `classes.py` | p(x) of the classes of CIFAR-100, similarity measured by DINOv2, digits of SVHN | `classes.json`, `similarity.json`, `digits.json` |
| `learning.py` | networks read while they learn, with and without the arrangement | `learning.json` |
| `image_statistics.py` | exchanged models; contrast, code length and other statistics | `image_statistics.json` |
| `shuffle_all.py` | all images with shuffled patches | `shuffle_all.json` |
| `strength.py` | strength of every block, for broken images and for other images | `strength.json` |
| `growth.py` | growth of the distance with the rank; relation of the three terms | `growth.json` |
| `width_from_position.py` | how well the width follows from the position of the unbroken image; variance on the signal axes | `width_from_position.json` |
| `terms.py` | the three counts, alone and together | `terms.json` |
| `rulers.py` | the same positions with other rulers | `rulers.json` |
| `breaks.py` | seventeen ways to break an image | `breaks.json` |
| `choices.py` | every choice of the method, replaced one at a time; the terms with other weights | `choices.json` |
| `settings.py` | noise level, stage | `settings.json` |
| `train_images.py` | number of training images | `train_images.json` |
| `contamination.py` | out-of-distribution images among the training images that are kept | `contamination.json` |
| `kinds.py` | kind, source and storage as the noise grows | `kinds.json` |
| `storage.py` | all images of ImageNet-64 saved as the same JPEG first; the training images saved so, for `law.py --jpeg`; large photographs | `storage.json` |
| `noise.py` | 16 times the noise of the rule (images of other sources: `--seeds 0`) | `noise_x16.json` |
| `processed.py` | CIFAR-10-C, CIFAR-10.1, STL-10 | `processed.json` |
| `shared_benchmark.py` | one model for three in-distribution data sets (`--model edmc10 --seeds 0`, `--model dpceleba`) | `shared_benchmark.json` |
| `dinov2.py` | DINOv2 in the place of the generative model | `dinov2.json` |
| `time_per_image.py` | milliseconds per image | `time_per_image.json` |
| `../other_models/run.py`, `cfs.py`, `vae_bound.py` | other generative models | `other_models.json` |

Every script says at its top how it is called, what it needs and what it writes. The 20 pairs with sets that were not used while the method was made come from the main scripts with `--split unused_sets --models edmc10,l6svhn,dpceleba,in64` (`unused_sets.json`).

`python results/collect.py` gathers what the scripts have written under `$BRIDGE_ROOT/runs` into the files of `results/`. `python results/tables.py` prints the tables of the paper from them; `python results/tables.py main rulers` prints some of them. The values of the eight slower detectors, for every pair, are in `results/comparison_500.json`.

## Where the numbers come from

Everything about Unstable Bridge in `results/`, and CFS and CFS-kNN in `main.json`, `cfs_10000.json`, `unused_sets.json`, `storage.json`, `processed.json`, `contamination.json` and `noise_x16.json`, was written by the scripts of this folder.

Not from these scripts, but from those that they were rewritten from:

- CFS and CFS-kNN with the other generative models, and the likelihood bound of the VAEs, in `other_models.json`.
- The eight slower detectors in `comparison_500.json`. The scripts of `prior_detectors/slower/` were only run briefly in this form.
- The image arrays. `prep_64.py`, `prep_256.py` and `prep_latents.py` give the same images again (40 files of each set, latents of 24 images); the other scripts of `data_prep/` were not run in this form.

The training scripts were only run briefly in this form; the networks are those of the paper, trained with the scripts that they were rewritten from.

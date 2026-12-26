<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="assets/bridge-still.webp">
    <source media="(max-width: 500px)" srcset="assets/bridge-phone.webp">
    <img src="assets/bridge.webp" width="100%" alt="Unstable Bridge。夕暮れの吊り橋に、ヒマワリ、犬、数字、格子の画像が吊られて揺れている。左の塔には学習画像の馬、右の塔には並びを壊した馬が掛かっている。水面には、見慣れない画像の代わりに、途中まで壊れた馬が映っている。">
  </picture>
</p>

<h3 align="center">OOD Images Are Partly Broken Training Images</h3>

<p align="center">
  <a href="paper/UnstableBridge_JA.pdf"><b>論文（PDF）</b></a>&emsp;&ensp;<a href="paper/ja"><b>LaTeX</b></a>&emsp;&ensp;<a href="code"><b>コード</b></a>&emsp;&ensp;<a href="code/results"><b>結果の数値</b></a>
</p>

橋に吊られているのは、CIFAR-10で学習した生成モデルにとって、見慣れない画像です。水面に映っているのは、それと同じだけ壊した学習画像です。吊った位置は、画像の集合ごとに測った壊れ具合で、左の塔が0（学習画像）、右の塔が1（並びを壊した学習画像）です。

見慣れない画像は、生成モデルの中では、**途中まで壊れた学習画像**として見えています。この論文は、そのことを5つの拡散モデルと分布外の38組で確かめ、壊れ具合を測って、分布外の画像を見分けます。平均AUROCは97.6%で、先行研究の最良は87.7%です。判定は1枚0.37ミリ秒で、重みも、手で決める係数もありません。

## 見慣れない画像は、橋の途中にいる

学習画像の並びを壊す（縦と横を入れ替える、場所を並べ替えるなど）と、生成モデルの反応の広がりは、方向ごとに決まった倍率$`\lambda_k`$で変わります。見慣れない画像を**壊さずに**入れると、反応は同じ方向に、ほぼ$`\lambda_k^{\,p}`$倍だけ広がっていました（決定係数の中央値は0.85）。$`p`$は集合ごとに決まる1つの数で、38組すべてで0と1の間（0.13〜0.76）にあります。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/law-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/law-dark.svg">
    <img src="assets/law-light.svg" width="100%" alt="左は、両対数のグラフ。見慣れない集合の広がりは、学習画像の水平な線と、壊した学習画像の傾き1の線の間で、直線になる。右は、5つのモデルの橋。38組すべてが、学習画像の塔と、壊した学習画像の塔の間に吊られている。">
  </picture>
</p>

壊す前と後の学習画像を両岸とする橋を考えると、見慣れない画像は、どれもその途中にいます。この橋は、共分散行列の空間で、両岸を結ぶ最短の道です。

## 画像1枚の壊れ具合を測る

壊す量をこちらで決めて、測れているかを確かめました。場所を入れ替えた小片が多いほど、1枚ずつ測った壊れ具合$`p(x)`$は大きくなります。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/dose-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/dose-dark.svg">
    <img src="assets/dose-light.svg" width="100%" alt="横に9枚の馬の画像が並び、右へ行くほど多くの小片が入れ替わっている。その上の折れ線は、測った壊れ具合が0の近くから0.86まで増えることを示す。">
  </picture>
</p>

$`p(x)`$は、モデルを1回通したときの反応$`x`$から、閉じた式で決まります。学習画像の共分散を$`\mathbf{S}`$、壊した学習画像の共分散を$`\mathbf{C}`$とすると、次の$`b(x)`$が、橋の上の位置$`p(x)`$と1対1に対応します。

```math
\begin{aligned}
b(x)&=\frac{y^{\top}\mathbf{H}\,y}{|y|^{2}}\\
y&=\mathbf{S}^{-1/2}x\\
\exp\mathbf{H}&=\mathbf{S}^{-1/2}\,\mathbf{C}\,\mathbf{S}^{-1/2}
\end{aligned}
```

$`b(x)`$は、壊れ始めを最も鋭くとらえる検定でもあります（論文の命題1）。

## 学習画像を3回数えて、見分ける

判定する画像と同じくらい珍しい学習画像が何枚あるかを、3通りに数えて、対数を足します。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/three-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/three-dark.svg">
    <img src="assets/three-light.svg" width="100%" alt="スコアS(x)は、近くにいる枚数の対数、壊れた側に同じだけ寄った枚数の対数、同じだけ壊れた枚数の対数の和。">
  </picture>
</p>

3つとも学習画像の枚数なので、重みを決める必要がありません。分布外の画像は一度も使わず、判定する画像は、壊さずに1回だけ通します。

## 結果

| 手法 | CIFAR<br>‑10 | SVHN | CelebA | ImageNet<br>‑64 | Fashion<br>MNIST | 平均↑ | FPR95↓ | ミリ秒↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| NLL（尤度） | 57.4 | 99.3 | 80.9 | 54.6 | 32.8 | 65.0 | 62.2 | 1006 |
| IC（PNG） | 72.7 | 91.6 | 86.5 | 48.9 | 86.3 | 77.2 | 62.5 | 1007 |
| IC（JPEG2000） | 71.4 | 72.8 | 80.9 | 47.2 | 38.4 | 62.1 | 75.5 | 1008 |
| TT | 62.1 | 99.0 | 84.6 | 59.8 | 62.1 | 73.5 | 60.8 | 1006 |
| MSMA型 | 64.5 | 99.3 | 99.3 | 65.1 | 96.6 | 85.0 | 39.7 | 56 |
| DiffPath | 72.4 | **99.8** | 99.8 | 55.5 | 80.6 | 81.6 | 47.4 | 28 |
| GEPC | 49.9 | 92.0 | 99.0 | 52.0 | 83.9 | 75.4 | 62.4 | 34 |
| EigenScore | 72.8 | 86.3 | 87.4 | 45.2 | 93.8 | 77.1 | 64.1 | 438 |
| CFS | 74.4 | 90.0 | 99.5 | 66.3 | 97.3 | 85.5 | 45.4 | 0.51 |
| CFS‑kNN | 85.4 | 92.6 | 99.8 | 60.9 | 99.8 | 87.7 | 37.5 | 0.54 |
| **Unstable Bridge** | **96.9** | 99.6 | **100.0** | **91.5** | **100.0** | **97.6** | **11.0** | **0.37** |

左の5列は、分布内のデータセットごとのAUROCです。数値は%で、太字は列の中で最もよい値です。手法の形は、評価と同じデータセットの別の画像で決めました。評価の画像は使っていません。

- 手法を決めるときに使わなかった分布外の集合との20組では、91.8%に下がります。それでも、CFS-kNNの86.5%を上回ります。
- 検知器がもつ学習画像に、評価する分布外の集合の別の画像が10%混ざっても、97.5%から92.5%までしか下がりません（CFS-kNNは87.0%から56.9%）。
- 壊れ具合だけでも95.7%です。この項に要るのは2つの共分散行列だけで、学習画像は1枚ももたなくてかまいません。

<details>
<summary><b>評価の条件</b></summary>

<br>

- 分布内のデータセットごとに、その学習画像だけで学習した拡散モデルを使い、ほかのデータセットの自然画像38組を分布外とします。
- CFSから下は、各集合2000枚で、乱数の種3つの平均です。Unstable Bridgeの平均AUROCの95%信頼区間は、97.51〜97.66です。
- NLLからEigenScoreまでは、各集合500枚です。同じ500枚で、Unstable Bridgeの平均AUROCは97.7%です。
- 時間は、RTX 2080 Tiで画像1枚を判定する時間の、5つのモデルの平均です。CFSから下は半精度、ほかは単精度で測りました。

</details>

<details>
<summary><b>ほかの生成モデルでの結果</b></summary>

<br>

式も定数も変えずに、ほかの生成モデルにも当てはめました（平均AUROC、%）。

<table>
<tr><th align="left" nowrap>モデル</th><th align="left" nowrap>分布内</th><th align="left" nowrap>分布外</th><th align="right" nowrap>CFS</th><th align="right" nowrap>CFS‑kNN</th><th align="right" nowrap>Unstable Bridge</th></tr>
<tr><td nowrap>ADM（256）</td><td nowrap>ImageNet</td><td nowrap>4集合</td><td align="right">75.3</td><td align="right">63.6</td><td align="right"><b>86.6</b></td></tr>
<tr><td nowrap>ADM（256）</td><td nowrap>LSUNの寝室</td><td nowrap>ほかの部屋</td><td align="right">60.4</td><td align="right">56.0</td><td align="right"><b>84.4</b></td></tr>
<tr><td nowrap rowspan="2">EDM2‑XS（512）</td><td nowrap rowspan="2">ImageNet</td><td nowrap>近い</td><td align="right">65.4</td><td align="right">64.1</td><td align="right"><b>74.9</b></td></tr>
<tr><td nowrap>遠い</td><td align="right">73.4</td><td align="right">68.0</td><td align="right"><b>93.0</b></td></tr>
<tr><td nowrap rowspan="2">DiT‑XL/2（256）</td><td nowrap rowspan="2">ImageNet</td><td nowrap>近い</td><td align="right">63.1</td><td align="right">60.4</td><td align="right"><b>74.5</b></td></tr>
<tr><td nowrap>遠い</td><td align="right">69.8</td><td align="right">61.6</td><td align="right"><b>85.8</b></td></tr>
<tr><td nowrap>U‑ViT‑S/2</td><td nowrap>CIFAR‑10</td><td nowrap>9集合</td><td align="right">64.7</td><td align="right">76.7</td><td align="right"><b>86.4</b></td></tr>
<tr><td nowrap>フローマッチング</td><td nowrap>4つの平均</td><td nowrap>自然画像</td><td align="right">87.1</td><td align="right">93.3</td><td align="right"><b>94.4</b></td></tr>
<tr><td nowrap>VAE</td><td nowrap>4つの平均</td><td nowrap>自然画像</td><td align="right">81.5</td><td align="right">–</td><td align="right"><b>88.9</b></td></tr>
</table>

近い：SSB-hardとNINCO。遠い：iNaturalist、Textures、OpenImage-O。4集合：NINCOと遠い3つ。VAEのCFSの列は、尤度の下界を使った値です。

</details>

<details>
<summary><b>橋の上の位置が、見分けやすさを決める</b></summary>

<br>

$`p`$は、集合の広がりだけから、検知器を使わずに測った数です。それでも、どの集合が見分けやすいかは、$`p`$でおおよそ決まります。$`p`$とAUROCの順位相関は、38組で0.84、ほかの生成モデルを加えた129組で0.88です。壊した画像を使わないCFS-kNNのAUROCとも、38組で0.79の順位相関があります。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/place-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/place-dark.svg">
    <img src="assets/place-light.svg" width="100%" alt="横軸が橋の上の位置、縦軸がAUROCの散布図。左がUnstable Bridge、右がCFS-kNNで、どちらも位置が大きいほどAUROCが高い。">
  </picture>
</p>

</details>

## 壊れ具合は、何を表すか

見慣れたものに似た画像ほど、壊れていません。CIFAR-10のモデルにCIFAR-100の画像を入れて、クラスごとの壊れ具合の中央値を並べると、両端は次の4つずつになります。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/classes-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/classes-dark.svg">
    <img src="assets/classes-light.svg" width="100%" alt="最も壊れていない4クラスは、小型トラック0.00、バス0.11、キツネ0.11、オオカミ0.14。最も壊れている4クラスは、森0.48、雲0.49、キーボード0.53、洋服だんす0.55。">
  </picture>
</p>

この差は、学習した並びから生まれます。壊れ具合だけのAUROCは、学習の前は57.9%で、学習とともに87.0%まで上がります。小片を並べ替えた画像で学習したモデルでは、66.3%にとどまります。

<details>
<summary><b>壊し方を変えると、橋の行き先も変わる</b></summary>

<br>

向こう岸を、JPEGで保存し直した学習画像に替えると、JPEGで配られているPlaces365は、その橋の0.80の地点に現れます。大きいファイルから縮めたiNaturalistは、ほとんど動きません（−0.03）。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/shore-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/shore-dark.svg">
    <img src="assets/shore-light.svg" width="100%" alt="左は並びを壊した岸への橋で、Places365は0.28、iNaturalistは0.39。右はJPEGで保存し直した岸への橋で、Places365は0.80、iNaturalistは−0.03。">
  </picture>
</p>

</details>

## 限界

- 見慣れたものによく似た画像は、見分けにくいままです。CIFAR-10に対するCIFAR-100の小型トラックや、ImageNetに対するSSB-hardがそうです。
- 分布内の画像を見慣れたモデルが要ります。CelebAのモデルでCIFAR-10を分布内にすると、分布外のCelebAのほうが見慣れたものなので、壊れ具合だけのAUROCは46.6%になります。
- 加えるノイズが小さいので、画像の縮め方や保存の仕方の違いにも反応します。ImageNet-64では、保存の跡のない4集合に限ると90.0%です。

## 使い方

```python
import torch
from unstable_bridge import data
from unstable_bridge.score import Bank

device = torch.device("cuda")
net = data.reader("edmc10", device)                    # CIFAR-10のモデル

# 学習画像と、その並びを壊した版を読む
training = data.read(net, "cifar10_train", data.kept(50000), training=True)
bank = Bank(training, device)

# images: uint8 [n, 32, 32, 3]
scores = bank.score(data.read_images(net, images))
scores["Unstable Bridge"]                              # S(x)。大きいほど分布内らしい
-scores["-p"]                                          # 壊れ具合p(x)。0は学習画像、1は壊した学習画像
```

準備の手順と、すべての実験の走らせ方は、[`code/README.md`](code/README.md)にあります。論文の表は、`python code/results/tables.py`で表示できます。学習済みの重みと、データセットは含みません。

## ファイルの構成

- [`paper`](paper)：論文の[PDF](paper/UnstableBridge_JA.pdf)（本文8ページ、参考文献、付録）と、[LaTeXソース](paper/ja)
- [`code`](code)：Unstable Bridge、CFS、すべての実験、画像の一覧、[結果の数値](code/results)
- [`assets`](assets)：このページの図

名前は、SASUKEの第2ステージの障害物「アンステーブルブリッジ」からとりました。

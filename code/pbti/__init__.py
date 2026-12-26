"""PBTI (Partly Broken Training Images): out-of-distribution detection with a frozen generative model.

models.py    the networks, as D(y, sigma)
network.py   one pass of a network: the position v(x) of an image and the strengths z(x) of the blocks, also of the broken training images
score.py     the signal axes, how broken an image is, the distance to the training images, the score, AUROC and FPR95
data.py      configurations, image arrays, image lists
"""

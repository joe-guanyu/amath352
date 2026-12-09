"""
AMath 352, Homework 5, Mini-Project V: starter code.

Put this file in the same folder as the five portraits from Canvas
(adalovelace.png, brucelee.png, einstein.png, monroe.png, obama.png).
Each portrait is 400 x 400 pixels.

Written by Heather Wilber with Claude Code Opus 5.5

You are welcome to use, modify, or share this code in any 
way you would like. 
"""
import numpy as np
import matplotlib.pyplot as plt


def load_image(filename):
    """Load a PNG as an m x n x 3 array of double-precision floats in [0, 1]."""
    X = plt.imread(filename)        # PNGs load as single precision; convert to double below
    return X[:, :, :3].astype(float)


def show(X, title=""):
    """Display an m x n x 3 image (values outside [0, 1] are clipped for display only)."""
    plt.imshow(np.clip(X, 0, 1))
    plt.title(title)
    plt.axis("off")
    plt.show()


def swirl(X, strength=3.0, radius=150.0):
    """Swirl the middle of an image. Each output pixel copies the value of one input pixel."""
    m, n, _ = X.shape
    I, J = np.mgrid[0:m, 0:n]
    ci, cj = (m - 1) / 2, (n - 1) / 2
    r = np.hypot(I - ci, J - cj)                       # distance from the center
    angle = np.arctan2(I - ci, J - cj) + strength * np.clip(1 - r / radius, 0, 1) ** 2
    si = np.clip(np.rint(ci + r * np.sin(angle)).astype(int), 0, m - 1)
    sj = np.clip(np.rint(cj + r * np.cos(angle)).astype(int), 0, n - 1)
    return X[si, sj]


def emboss(X, shift=2):
    """Emboss: compare each pixel with the pixel `shift` rows up and `shift` columns to the left."""
    D = X - np.roll(X, (shift, shift), axis=(0, 1))   # difference with a shifted copy of X
    G = D.mean(axis=2, keepdims=True)                 # average the three layers
    return 0.5 + 2 * np.repeat(G, 3, axis=2)          # mid-gray plus the (scaled) difference


def gallery(X, filters, names, columns=4):
    """Show the image X and the result of each filter in the list `filters`, in a grid."""
    images = [X] + [f(X) for f in filters]
    titles = ["original"] + list(names)
    rows = int(np.ceil(len(images) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, Y, title in zip(axes, images, titles):
        ax.imshow(np.clip(Y, 0, 1))
        ax.set_title(title)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()

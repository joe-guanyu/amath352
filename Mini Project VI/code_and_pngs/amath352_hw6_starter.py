"""
AMath 352, Homework 6, Mini-Project VI: starter code.

Put this file in the same folder as bruce.png, checker.png, rotated_checker.png, and mystery.png.
"""
import numpy as np
import matplotlib.pyplot as plt


def load_gray(filename):
    """Load an image as a grayscale m x n array of double-precision floats in [0, 1]."""
    X = plt.imread(filename).astype(float)
    if X.ndim == 3:                                   # color: average the red, green, and blue layers
        X = X[:, :, :3].mean(axis=2)
    if X.max() > 1:                                   # some files store 0..255
        X = X / 255
    return X


def show_gray(G, title=""):
    """Display a grayscale image."""
    plt.imshow(G, cmap="gray")
    plt.title(title)
    plt.axis("off")
    plt.show()


def cauchy(x, y):
    """The Cauchy matrix with entries 1 / (x_i - y_j)."""
    return 1.0 / (x[:, None] - y[None, :])


def patch_matrix(G, p=8, stride=1):
    """Cut the grayscale image G into p x p patches, starting every `stride` pixels.

    Each patch is reshaped into a row of length p*p, so each row of P is one
    observation, as in Lecture 19. Returns P and the number of patch positions
    down and across, so a column of P @ v can be reshaped into a picture with
    .reshape(rows, cols).
    """
    m, n = G.shape
    starts_i = range(0, m - p + 1, stride)
    starts_j = range(0, n - p + 1, stride)
    P = np.array([G[i:i+p, j:j+p].reshape(-1) for i in starts_i for j in starts_j])
    return P, len(starts_i), len(starts_j)


def show_patches(V, p=8, ncols=8):
    """Show each column of V as a p x p image (for example, the first 16 right singular vectors)."""
    k = V.shape[1]
    nrows = int(np.ceil(k / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.5 * ncols, 1.6 * nrows))
    for j, ax in enumerate(np.atleast_1d(axes).ravel()):
        if j < k:
            ax.imshow(V[:, j].reshape(p, p), cmap="gray")
            ax.set_title(f"v{j+1}", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

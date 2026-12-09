import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--feature_key", default="f_global")
    parser.add_argument("--label_key", default="y")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    data = np.load(args.npz)
    if args.feature_key not in data:
        raise KeyError("feature_key {} not found. Available keys: {}".format(args.feature_key, list(data.keys())))
    if args.label_key not in data:
        raise KeyError("label_key {} not found. Available keys: {}".format(args.label_key, list(data.keys())))

    X = data[args.feature_key]
    y = data[args.label_key].reshape(-1)

    if args.max_samples > 0 and X.shape[0] > args.max_samples:
        rng = np.random.RandomState(args.seed)
        idx = rng.choice(X.shape[0], size=args.max_samples, replace=False)
        X = X[idx]
        y = y[idx]

    X = StandardScaler().fit_transform(X)
    perplexity = min(args.perplexity, max(5.0, (X.shape[0] - 1) / 3.0))

    emb = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=args.seed,
    ).fit_transform(X)

    if args.out is None:
        base = os.path.splitext(os.path.basename(args.npz))[0]
        args.out = os.path.join("viz", "{}_{}_tsne.png".format(base, args.feature_key))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    plt.figure(figsize=(7, 6), dpi=300)
    sc = plt.scatter(emb[:, 0], emb[:, 1], c=y, s=8, cmap="tab20", alpha=0.85, linewidths=0)
    plt.xticks([])
    plt.yticks([])
    plt.title(args.title or "t-SNE on {}".format(args.feature_key))
    cbar = plt.colorbar(sc, fraction=0.046, pad=0.04)
    cbar.set_label(args.label_key)
    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    print("Saved t-SNE figure to:", args.out)


if __name__ == "__main__":
    main()

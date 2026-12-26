"""All figures of the project (matplotlib, saved as PNG)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch

from data import CLASSES

KIND_LABEL = {"vanilla": "Vanilla AE", "conv": "Conv AE", "denoising": "Denoising AE", "vae": "VAE",
              "contractive": "Contractive AE", "aae": "Adversarial AE", "pca": "PCA", "raw": "Raw pixels"}
COLORS = {k: "C%d" % i for i, k in enumerate(["vanilla", "conv", "denoising", "vae", "contractive", "aae", "pca", "raw"])}


def _save(fig, path, dpi=100):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def show(ax, img, title=None):
    ax.imshow(img.squeeze().detach().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7)


# ------------------------------------------------------------------------------------------ data
def plot_samples(x, y, path, per_class=10):
    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 0.9, 9.6))
    for c in range(10):
        idx = (y == c).nonzero().flatten()[:per_class]
        for j in range(per_class):
            axes[c, j].axis("off")
            if j < len(idx):
                show(axes[c, j], x[idx[j]])
        axes[c, 0].text(-3, 14, CLASSES[c], ha="right", va="center", fontsize=8)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.99, bottom=0.01, wspace=0.03, hspace=0.03)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def plot_data_overview(y_train, y_test, x_train, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    w = 0.4
    ct, ce = np.bincount(y_train.cpu().numpy(), minlength=10), np.bincount(y_test.cpu().numpy(), minlength=10)
    ax[0].bar(np.arange(10) - w / 2, ct, w, label="train")
    ax[0].bar(np.arange(10) + w / 2, ce, w, label="test")
    ax[0].set_xticks(range(10)); ax[0].set_xticklabels(CLASSES, rotation=60, fontsize=7); ax[0].set_title("Class balance"); ax[0].legend(fontsize=7)
    ax[1].hist(x_train.flatten().cpu().numpy()[::10], bins=50, color="gray"); ax[1].set_title("Pixel value distribution"); ax[1].set_yscale("log")
    mean_img = x_train.mean(0)
    ax[2].imshow(mean_img.squeeze().cpu().numpy(), cmap="gray"); ax[2].axis("off"); ax[2].set_title("Mean training image")
    _save(fig, path)


def plot_architecture(path):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="black", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4))

    ax.text(0.1, 4.65, "Stage 1: unsupervised pre-training (all 54,000 training images, no labels)", fontsize=9, weight="bold")
    box(0.2, 3.0, 1.5, 1.2, "Image\n28 x 28", "#dddddd")
    box(2.3, 3.0, 2.6, 1.2, "Encoder\nConv 32 s2 - Conv 64 s2\n- Dense(d)", "#aec7e8")
    box(5.5, 3.0, 1.6, 1.2, "Latent\nz (d = 16 .. 128)", "#ffbb78")
    box(7.7, 3.0, 2.6, 1.2, "Decoder\nDense - ConvT 32 - ConvT 1", "#98df8a")
    box(10.9, 3.0, 1.9, 1.2, "Reconstruction\n28 x 28", "#dddddd")
    for a, b in [(1.7, 2.3), (4.9, 5.5), (7.1, 7.7), (10.3, 10.9)]:
        arrow(a, 3.6, b, 3.6)
    ax.text(5.6, 2.55, "variants: vanilla (MLP), conv, denoising (noisy input), VAE (KL term), contractive (Jacobian penalty),\nadversarial (discriminator on z)", fontsize=7.5)
    ax.text(0.1, 1.95, "Stage 2: classification", fontsize=9, weight="bold")
    box(2.3, 0.4, 2.6, 1.2, "Encoder (from stage 1)\nA: frozen   B: fine-tuned", "#aec7e8")
    box(5.5, 0.4, 1.6, 1.2, "Latent z", "#ffbb78")
    box(7.7, 0.4, 3.0, 1.2, "Dense(256) - Dropout\n- Dense(10)", "#c5b0d5")
    box(11.3, 0.4, 1.5, 1.2, "Class\nprobabilities", "#dddddd")
    for a, b in [(4.9, 5.5), (7.1, 7.7), (10.7, 11.3)]:
        arrow(a, 1.0, b, 1.0)
    ax.text(0.2, 0.9, "Approach C:\nmulti-task\nalpha * MSE + beta * CE", fontsize=7.5)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ autoencoders
def plot_reconstructions(models, x, path, n=8):
    """Row 0: originals, then one row per autoencoder."""
    rows = 1 + len(models)
    fig, axes = plt.subplots(rows, n, figsize=(n * 1.1, rows * 1.15))
    with torch.no_grad():
        for j in range(n):
            show(axes[0, j], x[j])
        axes[0, 0].set_title("original", fontsize=7, loc="left")
        for r, (name, m) in enumerate(models.items(), start=1):
            m.eval()
            rec = m.reconstruct(x[:n])
            for j in range(n):
                show(axes[r, j], rec[j])
            axes[r, 0].set_title(name, fontsize=7, loc="left")
    _save(fig, path, 90)


def plot_recon_vs_dim(summary, kinds, dims, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for kind in kinds:
        ys = [summary["%s_d%d" % (kind, d)]["test_mse"] for d in dims if "%s_d%d" % (kind, d) in summary]
        ax[0].plot(dims[:len(ys)], ys, "o-", label=KIND_LABEL[kind])
    ax[0].set_xscale("log", base=2); ax[0].set_xticks(dims); ax[0].set_xticklabels(dims)
    ax[0].set_xlabel("bottleneck size d"); ax[0].set_ylabel("test reconstruction MSE"); ax[0].set_yscale("log")
    ax[0].axhline(0.02, color="gray", ls=":"); ax[0].set_title("Reconstruction error vs bottleneck (target < 0.02)"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    for kind in kinds:
        ys = [summary["%s_d%d" % (kind, d)]["params"] / 1e6 for d in dims if "%s_d%d" % (kind, d) in summary]
        ax[1].plot(dims[:len(ys)], ys, "s-", label=KIND_LABEL[kind])
    ax[1].set_xscale("log", base=2); ax[1].set_xticks(dims); ax[1].set_xticklabels(dims)
    ax[1].set_xlabel("bottleneck size d"); ax[1].set_ylabel("parameters (millions)"); ax[1].set_title("Model size"); ax[1].grid(alpha=0.3)
    _save(fig, path)


def plot_ae_curves(histories, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for kind, h in histories.items():
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["train_mse"] for r in h], label=KIND_LABEL[kind])
        ax[1].plot(ep, [r["val_mse"] for r in h], label=KIND_LABEL[kind])
    for a, t in zip(ax, ("training reconstruction MSE", "validation reconstruction MSE (clean images)")):
        a.set_yscale("log"); a.set_xlabel("epoch"); a.set_title(t, fontsize=9); a.grid(alpha=0.3); a.legend(fontsize=7)
    _save(fig, path)


def plot_per_class_recon(errors, path, title):
    """errors: {kind: per-class mean MSE array of length 10}."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.8 / len(errors)
    for i, (kind, e) in enumerate(errors.items()):
        ax.bar(np.arange(10) + i * w, e, w, label=KIND_LABEL[kind])
    ax.set_xticks(np.arange(10) + 0.4 - w / 2); ax.set_xticklabels(CLASSES, rotation=45, fontsize=8)
    ax.set_ylabel("test reconstruction MSE"); ax.set_title(title); ax.legend(fontsize=7)
    _save(fig, path)


def plot_denoising_examples(dae, conv, x, noisy, path, n=8):
    fig, axes = plt.subplots(4, n, figsize=(n * 1.1, 4.8))
    with torch.no_grad():
        dae.eval(); conv.eval()
        rows = [("clean", x[:n]), ("noisy input", noisy[:n]), ("conv AE output", conv.reconstruct(noisy[:n])),
                ("denoising AE output", dae.reconstruct(noisy[:n]))]
    for r, (name, imgs) in enumerate(rows):
        for j in range(n):
            show(axes[r, j], imgs[j])
        axes[r, 0].set_title(name, fontsize=7, loc="left")
    _save(fig, path, 90)


def plot_interpolation(models, x, i, j, path, steps=10):
    fig, axes = plt.subplots(len(models), steps, figsize=(steps * 1.0, len(models) * 1.15))
    axes = np.atleast_2d(axes)
    with torch.no_grad():
        for r, (name, m) in enumerate(models.items()):
            m.eval()
            za, zb = m.encode(x[i:i + 1]), m.encode(x[j:j + 1])
            for k, t in enumerate(np.linspace(0, 1, steps)):
                show(axes[r, k], m.decode((1 - t) * za + t * zb))
            axes[r, 0].set_title(name, fontsize=7, loc="left")
    _save(fig, path, 90)


def plot_generated(models, d, path, n=10, device="cpu"):
    fig, axes = plt.subplots(len(models), n, figsize=(n * 1.0, len(models) * 1.15))
    axes = np.atleast_2d(axes)
    with torch.no_grad():
        for r, (name, m) in enumerate(models.items()):
            m.eval()
            imgs = m.decode(torch.randn(n, d, device=device))
            for k in range(n):
                show(axes[r, k], imgs[k])
            axes[r, 0].set_title(name + ": decoded samples z ~ N(0, I)", fontsize=7, loc="left")
    _save(fig, path, 90)


# ------------------------------------------------------------------------------------------ features
def plot_tsne_grid(features, y, path, n_points=3000, seed=0):
    """features: {name: (N, d) tensor}. One t-SNE per feature set, coloured by class."""
    from sklearn.manifold import TSNE
    names = list(features)
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.3, rows * 3.1))
    yy = y.cpu().numpy()
    idx = np.random.RandomState(seed).permutation(len(yy))[:n_points]
    for ax, name in zip(np.atleast_1d(axes).ravel(), names):
        z = features[name].cpu().numpy()[idx]
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        emb = TSNE(n_components=2, perplexity=min(30, len(z) // 4), init="pca", random_state=seed).fit_transform(z)
        ax.scatter(emb[:, 0], emb[:, 1], c=yy[idx], cmap="tab10", s=3)
        ax.set_title(KIND_LABEL.get(name, name), fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    for ax in np.atleast_1d(axes).ravel()[len(names):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(c), label=CLASSES[c]) for c in range(10)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, markerscale=0.8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=95)
    plt.close(fig)


def plot_probe_vs_dim(quality, kinds, dims, path, raw=None):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for metric, a, title in zip(("linear_probe_acc", "knn_acc", "silhouette"), ax,
                                ("Linear probe accuracy", "5-NN accuracy", "Silhouette score (test set)")):
        for kind in kinds + ["pca"]:
            ys = [quality["%s_d%d" % (kind, d)][metric] for d in dims if "%s_d%d" % (kind, d) in quality]
            if ys:
                a.plot(dims[:len(ys)], ys, "o-" if kind != "pca" else "k--", label=KIND_LABEL[kind])
        if raw is not None and metric != "silhouette":
            a.axhline(raw[metric], color="gray", ls=":", label="raw pixels (784-d)")
        a.set_xscale("log", base=2); a.set_xticks(dims); a.set_xticklabels(dims); a.set_xlabel("feature dimension d")
        a.set_title(title, fontsize=9); a.grid(alpha=0.3)
    ax[0].legend(fontsize=6)
    _save(fig, path)


def plot_bars(values, path, title, ylabel, ylim=None, colors=None, rotate=30, fmt="%.1f", scale=100):
    names = list(values)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(names)), 4))
    bars = ax.bar(names, [v * scale for v in values.values()], color=colors)
    for b, v in zip(bars, values.values()):
        ax.text(b.get_x() + b.get_width() / 2, v * scale, fmt % (v * scale), ha="center", va="bottom", fontsize=7)
    plt.setp(ax.get_xticklabels(), rotation=rotate, ha="right", fontsize=8)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    if ylim:
        ax.set_ylim(*ylim)
    _save(fig, path)


def plot_confusions(cms, path):
    fig, axes = plt.subplots(1, len(cms), figsize=(6.2 * len(cms), 5.6))
    for ax, (title, cm) in zip(np.atleast_1d(axes), cms.items()):
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6, color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(CLASSES, rotation=60, fontsize=7); ax.set_yticklabels(CLASSES, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    _save(fig, path, 90)


def plot_per_class_accuracy(accs, path):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / len(accs)
    for i, (name, a) in enumerate(accs.items()):
        ax.bar(np.arange(10) + i * w, np.array(a) * 100, w, label=name)
    ax.set_xticks(np.arange(10) + 0.4 - w / 2); ax.set_xticklabels(CLASSES, rotation=45, fontsize=8)
    ax.set_ylabel("test accuracy (%)"); ax.set_ylim(40, 100); ax.legend(fontsize=7); ax.set_title("Per-class accuracy")
    _save(fig, path)


def plot_classifier_curves(histories, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, h in histories.items():
        ep = [r["epoch"] for r in h]
        ax[0].plot(ep, [r["val_loss"] for r in h], label=name)
        ax[1].plot(ep, [r["val_acc"] * 100 for r in h], label=name)
    ax[0].set_ylabel("validation loss"); ax[1].set_ylabel("validation accuracy (%)")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend(fontsize=7)
    _save(fig, path)


def plot_label_fraction(table, path):
    """table: {method: {fraction: (mean, std)}}"""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name, d in table.items():
        fr = sorted(d)
        m = np.array([d[f][0] for f in fr]) * 100
        s = np.array([d[f][1] for f in fr]) * 100
        ax.errorbar([f * 100 for f in fr], m, yerr=s, marker="o", capsize=2, label=name)
    ax.set_xscale("log"); ax.set_xlabel("labelled training data (%)"); ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Semi-supervised: few labels, pre-training on all images"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    _save(fig, path)


def plot_multitask_heatmap(grid, alphas, betas, path):
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    arr = np.array([[grid["a%g_b%g" % (a, b)]["test_acc"] * 100 for b in betas] for a in alphas])
    im = ax.imshow(arr, cmap="viridis")
    ax.set_xticks(range(len(betas))); ax.set_xticklabels(betas); ax.set_yticks(range(len(alphas))); ax.set_yticklabels(alphas)
    ax.set_xlabel("beta (classification weight)"); ax.set_ylabel("alpha (reconstruction weight)")
    for i in range(len(alphas)):
        for j in range(len(betas)):
            ax.text(j, i, "%.1f" % arr[i, j], ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(im, ax=ax); ax.set_title("Multi-task: test accuracy (%)", fontsize=10)
    _save(fig, path)


# ------------------------------------------------------------------------------------------ anomaly
def plot_score_distributions(scores, thr, path, title):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    allv = np.concatenate(list(scores.values()))
    bins = np.linspace(0, np.percentile(allv, 99.5), 60)
    for name, v in scores.items():
        ax.hist(v, bins=bins, alpha=0.5, density=True, label=name)
    ax.axvline(thr, color="k", ls="--", label="threshold (95th percentile of clean)")
    ax.set_xlabel("anomaly score = reconstruction MSE"); ax.set_ylabel("density"); ax.set_title(title, fontsize=10); ax.legend(fontsize=7)
    _save(fig, path)


def plot_roc(curves, path, title):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for name, (fpr, tpr) in curves.items():
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "k:")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.set_title(title, fontsize=10); ax.legend(fontsize=6)
    _save(fig, path)


def plot_auc_table(auc, rows, cols, path, title):
    fig, ax = plt.subplots(figsize=(1.4 * len(cols) + 1.5, 0.5 * len(rows) + 1.4))
    arr = np.array([[auc[r][c] for c in cols] for r in rows])
    im = ax.imshow(arr, cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=8)
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, "%.3f" % arr[i, j], ha="center", va="center", fontsize=8)
    ax.set_title(title, fontsize=10); fig.colorbar(im, ax=ax)
    _save(fig, path)


def plot_corruption_examples(x, corrupted, models, path, n=6):
    names = list(corrupted)
    fig, axes = plt.subplots(len(names), n * 2, figsize=(n * 2 * 0.95, len(names) * 1.15))
    with torch.no_grad():
        m = list(models.values())[0]
        m.eval()
        for r, name in enumerate(names):
            xc = corrupted[name][:n]
            rec = m.reconstruct(xc)
            for j in range(n):
                show(axes[r, 2 * j], xc[j]); show(axes[r, 2 * j + 1], rec[j])
            axes[r, 0].set_title(name + " (input | reconstruction)", fontsize=7, loc="left")
    _save(fig, path, 90)


# ------------------------------------------------------------------------------------------ analysis
def plot_saliency(model, x, y, path, device="cpu"):
    """Absolute input gradient of the predicted-class logit, one image per class."""
    model.eval()
    idx = [(y == c).nonzero().flatten()[0].item() for c in range(10)]
    fig, axes = plt.subplots(2, 10, figsize=(14, 3.2))
    for k, i in enumerate(idx):
        xi = x[i:i + 1].clone().requires_grad_(True)
        logits = model(xi)
        c = logits.argmax(1).item()
        model.zero_grad()
        logits[0, c].backward()
        sal = xi.grad.abs().squeeze()
        show(axes[0, k], x[i], CLASSES[y[i].item()])
        axes[1, k].imshow(sal.cpu().numpy(), cmap="hot"); axes[1, k].axis("off")
        axes[1, k].set_title("pred: %s" % CLASSES[c], fontsize=6)
    fig.suptitle("Gradient saliency of the fine-tuned autoencoder classifier", fontsize=9)
    _save(fig, path, 90)


def plot_ablation(xs, series, path, title, xlabel, ylabels):
    """series: {ylabel: [values]}; one subplot per ylabel."""
    fig, ax = plt.subplots(1, len(series), figsize=(4.4 * len(series), 3.6))
    for a, (name, vals) in zip(np.atleast_1d(ax), series.items()):
        a.plot(range(len(xs)), vals, "o-")
        a.set_xticks(range(len(xs))); a.set_xticklabels(xs); a.set_xlabel(xlabel); a.set_title(name, fontsize=9); a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10)
    _save(fig, path)

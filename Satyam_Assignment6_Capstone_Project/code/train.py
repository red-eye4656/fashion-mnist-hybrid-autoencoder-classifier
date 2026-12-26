"""Training and evaluation routines: autoencoders, supervised classifiers, frozen-feature heads, multi-task
models, and feature-quality measures (linear probe, k-NN, silhouette)."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import silhouette_score

from data import iterate, set_seed
from models import AAE, EncoderClassifier, Head, MultiTaskNet, build_ae


class Logger:
    """Optional TensorBoard logging; silently disabled if tensorboard is not installed."""

    def __init__(self, log_dir=None):
        self.writer = None
        if log_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir)
            except Exception:
                self.writer = None

    def scalar(self, tag, value, step):
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def close(self):
        if self.writer is not None:
            self.writer.close()


# ------------------------------------------------------------------------------------------ helpers
@torch.no_grad()
def encode_all(model, x, bs=2000):
    model.eval()
    return torch.cat([model.encode(x[i:i + bs]) for i in range(0, len(x), bs)])


@torch.no_grad()
def reconstruct_all(model, x, bs=2000):
    model.eval()
    return torch.cat([model.reconstruct(x[i:i + bs]) for i in range(0, len(x), bs)])


@torch.no_grad()
def recon_errors(model, x, bs=2000):
    """Per-image mean squared reconstruction error of clean input."""
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        out.append(((model.reconstruct(xb) - xb) ** 2).flatten(1).mean(1))
    return torch.cat(out)


@torch.no_grad()
def predict(fn, x, bs=2000):
    return torch.cat([fn(x[i:i + bs]) for i in range(0, len(x), bs)])


def accuracy_of(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def stream(x, y, bs, seed):
    """Endless shuffled mini-batches (for step-based training)."""
    g = torch.Generator().manual_seed(seed)
    while True:
        for batch in iterate(x, y, bs, True, g):
            yield batch


# ------------------------------------------------------------------------------------------ autoencoders
def train_ae(kind, d, data, cfg, epochs=None, seed=None, x_train=None, log=None, tag=None, **kw):
    """Unsupervised training. Returns (model, history). History rows hold the training loss and the
    validation reconstruction MSE of clean images after every epoch."""
    a = cfg["autoencoders"]
    seed = cfg["seed"] if seed is None else seed
    set_seed(seed)
    dev = data["x_train"].device
    x_train = data["x_train"] if x_train is None else x_train
    x_val = data["x_val"]
    model = build_ae(kind, d, cfg, **kw).to(dev)
    epochs = a["epochs"] if epochs is None else epochs
    g = torch.Generator().manual_seed(seed)
    if isinstance(model, AAE):
        ae_params = [p for n, p in model.named_parameters() if not n.startswith("disc")]
        opt_ae = torch.optim.Adam(ae_params, lr=a["lr"])
        opt_d = torch.optim.Adam(model.disc.parameters(), lr=a["aae_disc_lr"])
        opt_g = torch.optim.Adam(model.encoder_parameters(), lr=a["lr"] * 0.5)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a["lr"])
    history = []
    best_val_mse = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, mse_sum, n = 0.0, 0.0, 0
        for xb in iterate(x_train, None, a["batch_size"], True, g):
            if isinstance(model, AAE):
                parts = model.train_step(xb, opt_ae, opt_d, opt_g, a["aae_adv_weight"])
                loss_sum += parts["mse"] * len(xb)
            else:
                loss, parts = model.loss(xb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(xb)
            mse_sum += parts["mse"] * len(xb)
            n += len(xb)
        val_mse = recon_errors(model, x_val).mean().item()
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": ep, "train_loss": loss_sum / n, "train_mse": mse_sum / n, "val_mse": val_mse,
                        "seconds": time.time() - t0})
        if log is not None and tag:
            log.scalar("%s/val_mse" % tag, val_mse, ep)
            log.scalar("%s/train_loss" % tag, loss_sum / n, ep)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


# ------------------------------------------------------------------------------------------ supervised models
def _groups(model, cfg):
    c = cfg["classifier"]
    if isinstance(model, EncoderClassifier):                 # lower learning rate for the pre-trained encoder
        return [{"params": list(model.ae.encoder_parameters()), "lr": c["encoder_lr"]},
                {"params": list(model.head.parameters()), "lr": c["lr"]}]
    return [{"params": list(model.parameters()), "lr": c["lr"]}]


def train_classifier(model, data, cfg, epochs=None, seed=None, log=None, tag=None):
    """End-to-end supervised training with model selection on the validation accuracy.
    Works for raw-pixel networks and for fine-tuned encoder classifiers. Returns a result dict."""
    c = cfg["classifier"]
    seed = cfg["seed"] if seed is None else seed
    set_seed(seed)
    epochs = c["epochs"] if epochs is None else epochs
    opt = torch.optim.Adam(_groups(model, cfg), weight_decay=c["weight_decay"])
    g = torch.Generator().manual_seed(seed)
    best, best_state, history = {"val_acc": -1.0}, None, []
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, correct, n = 0.0, 0, 0
        for xb, yb in iterate(data["x_train"], data["y_train"], c["batch_size"], True, g):
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        model.eval()
        with torch.no_grad():
            val_logits = predict(model, data["x_val"])
            val_loss = F.cross_entropy(val_logits, data["y_val"]).item()
        val_acc = accuracy_of(val_logits, data["y_val"])
        history.append({"epoch": ep, "train_loss": loss_sum / n, "train_acc": correct / n, "val_loss": val_loss,
                        "val_acc": val_acc, "seconds": time.time() - t0})
        if log is not None and tag:
            log.scalar("%s/val_acc" % tag, val_acc, ep)
        if val_acc > best["val_acc"]:
            best = {"val_acc": val_acc, "epoch": ep}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = predict(model, data["x_test"])
    return {"test_acc": accuracy_of(test_logits, data["y_test"]), "val_acc": best["val_acc"], "best_epoch": best["epoch"],
            "history": history, "test_logits": test_logits.cpu()}


def train_steps(model, x, y, data, cfg, steps, bs, seed):
    """Fixed-budget supervised training on a (small) labelled set; no model selection, final model is evaluated."""
    set_seed(seed)
    opt = torch.optim.Adam(_groups(model, cfg), weight_decay=cfg["classifier"]["weight_decay"])
    s = stream(x, y, bs, seed)
    model.train()
    for _ in range(steps):
        xb, yb = next(s)
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val_logits = predict(model, data["x_val"])
        test_logits = predict(model, data["x_test"])
    return {
        "val_acc": accuracy_of(val_logits, data["y_val"]),
        "test_acc": accuracy_of(test_logits, data["y_test"]),
        "test_logits": test_logits.cpu()
    }


# ------------------------------------------------------------------------------------------ frozen features
def standardize(z_train, *others):
    mu, sd = z_train.mean(0, keepdim=True), z_train.std(0, keepdim=True).clamp_min(1e-2)
    return [(z_train - mu) / sd] + [(z - mu) / sd for z in others]


def fit_head(z_train, y_train, z_val, y_val, z_test, y_test, cfg, epochs=None, steps=None, bs=None, seed=None):
    """Approach A: a Dense(256) - Dropout - Dense(10) head on frozen (standardised) features."""
    c = cfg["classifier"]
    seed = cfg["seed"] if seed is None else seed
    set_seed(seed)
    zt, zv, ze = standardize(z_train, z_val, z_test)
    head = Head(zt.size(1), c["head_hidden"], c["dropout"]).to(zt.device)
    opt = torch.optim.Adam(head.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    bs = bs or c["batch_size"]
    best = {"val_acc": -1.0}
    best_state = None
    if steps is not None:                                      # fixed budget, final model
        s = stream(zt, y_train, bs, seed)
        head.train()
        for _ in range(steps):
            xb, yb = next(s)
            loss = F.cross_entropy(head(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            best = {"val_acc": accuracy_of(head(zv), y_val), "epoch": steps}
    else:
        epochs = c["epochs"] if epochs is None else epochs
        g = torch.Generator().manual_seed(seed)
        for ep in range(1, epochs + 1):
            head.train()
            for xb, yb in iterate(zt, y_train, bs, True, g):
                loss = F.cross_entropy(head(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                va = accuracy_of(head(zv), y_val)
            if va > best["val_acc"]:
                best, best_state = {"val_acc": va, "epoch": ep}, {k: v.clone() for k, v in head.state_dict().items()}
        head.load_state_dict(best_state)
        head.eval()
    with torch.no_grad():
        logits = head(ze)
    return {"test_acc": accuracy_of(logits, y_test), "val_acc": best["val_acc"],
            "best_epoch": best.get("epoch"), "test_logits": logits.cpu(), "head": head}


def train_multitask(x_lab, y_lab, data, cfg, d, alpha, beta, steps, bs, seed, x_unlabeled=None, eval_every=0):
    """Approach C: loss = alpha * reconstruction MSE + beta * cross-entropy. With x_unlabeled every step also
    adds the reconstruction loss of an unlabelled batch (semi-supervised). Returns the test result of the final model,
    or of the step with the best validation accuracy when eval_every > 0."""
    set_seed(seed)
    dev = x_lab.device
    model = MultiTaskNet(d, cfg["classifier"]["head_hidden"], cfg["classifier"]["dropout"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["classifier"]["lr"], weight_decay=cfg["classifier"]["weight_decay"])
    sl = stream(x_lab, y_lab, bs, seed)
    su = stream(x_unlabeled, None, bs, seed + 1) if x_unlabeled is not None else None
    best, best_state = {"val_acc": -1.0}, None
    for step in range(1, steps + 1):
        model.train()
        xb, yb = next(sl)
        recon, logits = model(xb)
        loss = alpha * F.mse_loss(recon, xb) + beta * F.cross_entropy(logits, yb)
        if su is not None:
            xu = next(su)
            loss = loss + alpha * F.mse_loss(model.ae.reconstruct(xu), xu)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if eval_every and step % eval_every == 0:
            model.eval()
            with torch.no_grad():
                va = accuracy_of(predict(lambda t: model(t)[1], data["x_val"]), data["y_val"])
            if va > best["val_acc"]:
                best, best_state = {"val_acc": va, "step": step}, {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        model.eval()
        with torch.no_grad():
            best = {"val_acc": accuracy_of(
                predict(lambda t: model(t)[1], data["x_val"]), data["y_val"]
            )}
    model.eval()
    with torch.no_grad():
        logits = predict(lambda t: model(t)[1], data["x_test"])
        mse = recon_errors(model.ae, data["x_test"]).mean().item()
    return {"test_acc": accuracy_of(logits, data["y_test"]), "val_acc": best["val_acc"],
            "best_step": best.get("step"), "test_logits": logits.cpu(),
            "recon_mse": mse, "model": model}


# ------------------------------------------------------------------------------------------ feature quality
def linear_probe(z_train, y_train, z_test, y_test, epochs=15, seed=0):
    """Accuracy of a single linear layer (softmax regression) on standardised features."""
    set_seed(seed)
    zt, ze = standardize(z_train, z_test)
    lin = nn.Linear(zt.size(1), 10).to(zt.device)
    opt = torch.optim.Adam(lin.parameters(), lr=0.01)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for xb, yb in iterate(zt, y_train, 512, True, g):
            loss = F.cross_entropy(lin(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return accuracy_of(lin(ze), y_test)


@torch.no_grad()
def knn_accuracy(z_train, y_train, z_test, y_test, k=5, chunk=500):
    zt, ze = standardize(z_train, z_test)
    correct = 0
    for i in range(0, len(ze), chunk):
        d = torch.cdist(ze[i:i + chunk], zt)
        idx = d.topk(min(k, len(zt)), largest=False).indices
        votes = F.one_hot(y_train[idx], 10).sum(1)
        correct += (votes.argmax(1) == y_test[i:i + chunk]).sum().item()
    return correct / len(ze)


def silhouette(z, y, n=5000, seed=0):
    z, y = z.cpu().numpy(), y.cpu().numpy()
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(z))[:n]
    return float(silhouette_score(z[idx], y[idx]))


def feature_report(z_train, y_train, z_eval, y_eval):
    return {"linear_probe_acc": linear_probe(z_train, y_train, z_eval, y_eval),
            "knn_acc": knn_accuracy(z_train, y_train, z_eval, y_eval),
            "silhouette": silhouette(z_eval, y_eval)}


def pca_features(x_train, *others, d=64):
    """PCA on the flattened pixels (fitted on the training set); returns the projected sets."""
    xt = x_train.flatten(1)
    mean = xt.mean(0, keepdim=True)
    _, _, vt = torch.linalg.svd(xt[:20000] - mean, full_matrices=False) if len(xt) > 20000 else torch.linalg.svd(xt - mean, full_matrices=False)
    basis = vt[:d].T
    return [(x.flatten(1) - mean) @ basis for x in (x_train,) + others]

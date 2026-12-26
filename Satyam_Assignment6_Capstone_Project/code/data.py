"""Fashion-MNIST loading, stratified splits, mini-batch iteration and corruptions for anomaly detection."""
import gzip
import os
import urllib.request

import numpy as np
import torch

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
         "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_idx(path, images):
    with gzip.open(path) as f:
        buf = f.read()
    if images:
        return np.frombuffer(buf, np.uint8, offset=16).reshape(-1, 28, 28)
    return np.frombuffer(buf, np.uint8, offset=8)


def load_raw(root="data"):
    """Downloads the four idx files (about 30 MB) from the Fashion-MNIST GitHub repository once."""
    os.makedirs(root, exist_ok=True)
    out = {}
    for key, name in FILES.items():
        path = os.path.join(root, name)
        if not os.path.exists(path):
            urllib.request.urlretrieve(URL + name, path)
        out[key] = _read_idx(path, key.startswith("x"))
    return out


def stratified_split(y, n_val, seed):
    """Indices of a validation set with the same class proportions as y, and the rest for training."""
    rng = np.random.RandomState(seed)
    val = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        val.extend(idx[:int(round(n_val * len(idx) / len(y)))])
    val = np.array(sorted(val))
    train = np.setdiff1d(np.arange(len(y)), val)
    return train, val


def stratified_split_three(y, seed):
    """Stratified 70/15/15 split."""
    rng = np.random.RandomState(seed)
    train, val, test = [], [], []

    for c in np.unique(y):
        idx = np.where(y == c)[0].copy()
        rng.shuffle(idx)
        n_train = int(round(0.70 * len(idx)))
        n_val = int(round(0.15 * len(idx)))
        train.extend(idx[:n_train])
        val.extend(idx[n_train:n_train + n_val])
        test.extend(idx[n_train + n_val:])

    return tuple(
        np.array(sorted(part), dtype=np.int64)
        for part in (train, val, test)
    )


def make_splits(cfg, device, root="data", quick=False):
    """70/15/15 stratified split of all 70,000 Fashion-MNIST images."""
    raw = load_raw(root)
    x_all = np.concatenate([raw["x_train"], raw["x_test"]])
    y_all = np.concatenate([raw["y_train"], raw["y_test"]])

    if quick:
        q = cfg["quick"]
        rng = np.random.RandomState(cfg["seed"])
        pick = rng.permutation(len(x_all))[:q["n_train"] + q["n_val"] + q["n_test"]]
        x_all, y_all = x_all[pick], y_all[pick]
        n_test, n_val = q["n_test"], q["n_val"]
        test_idx = np.arange(n_test)
        remaining = np.arange(n_test, len(x_all))
        tr_rel, va_rel = stratified_split(y_all[remaining], n_val, cfg["seed"])
        tr_idx, va_idx = remaining[tr_rel], remaining[va_rel]
    else:
        tr_idx, va_idx, test_idx = stratified_split_three(y_all, cfg["seed"])

    f = lambda a: torch.from_numpy(a.astype(np.float32) / 255).unsqueeze(1).to(device)
    g = lambda a: torch.from_numpy(a.astype(np.int64)).to(device)

    return {
        "x_train": f(x_all[tr_idx]), "y_train": g(y_all[tr_idx]),
        "x_val": f(x_all[va_idx]), "y_val": g(y_all[va_idx]),
        "x_test": f(x_all[test_idx]), "y_test": g(y_all[test_idx])
    }

def labeled_subset(y, fraction, seed):
    """Stratified indices of `fraction` of the labelled training data (at least 2 images per class)."""
    y = y.cpu().numpy()
    rng = np.random.RandomState(seed)
    out = []
    for c in range(10):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        out.extend(idx[:max(2, int(round(len(idx) * fraction)))])
    return torch.tensor(sorted(out))


def iterate(x, y=None, batch_size=256, shuffle=True, generator=None):
    n = len(x)
    order = torch.randperm(n, generator=generator).to(x.device) if shuffle else torch.arange(n, device=x.device)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        yield (x[idx], y[idx]) if y is not None else x[idx]


# ---------------------------------------------------------------------------------------- corruptions
def add_gaussian_noise(x, sigma=0.3, gen=None):
    noise = torch.randn(x.shape, generator=gen, device="cpu").to(x.device)
    return (x + sigma * noise).clamp(0, 1)


def add_salt_pepper(x, amount=0.2, gen=None):
    r = torch.rand(x.shape, generator=gen, device="cpu").to(x.device)
    out = x.clone()
    out[r < amount / 2] = 0.0
    out[r > 1 - amount / 2] = 1.0
    return out


def occlude(x, size=12, gen=None):
    """Sets a random size x size square of every image to black."""
    out = x.clone()
    n = len(x)
    top = torch.randint(0, 28 - size + 1, (n,), generator=gen)
    left = torch.randint(0, 28 - size + 1, (n,), generator=gen)
    for i in range(n):
        out[i, :, top[i]:top[i] + size, left[i]:left[i] + size] = 0
    return out


def flip_upside_down(x, gen=None):
    return torch.flip(x, dims=[2])


CORRUPTIONS = {"gaussian noise": add_gaussian_noise, "salt & pepper": add_salt_pepper,
               "occlusion": occlude, "upside down": flip_upside_down}

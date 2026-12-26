"""Autoencoders (vanilla, convolutional, denoising, variational, contractive, adversarial) and classifiers.

All autoencoders expose:  encode(x) -> latent code (the mean for the VAE), decode(z), reconstruct(x),
loss(x) -> (scalar loss, dict of parts) and encoder_parameters(). Images are (N, 1, 28, 28) in [0, 1].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def n_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------------------------------ building blocks
def conv_encoder_body():
    return nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Flatten())   # 28 -> 14 -> 7


def conv_decoder_body(d):
    return nn.Sequential(nn.Linear(d, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
                         nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1), nn.ReLU(),
                         nn.ConvTranspose2d(32, 1, 3, 2, 1, output_padding=1), nn.Sigmoid())


class BaseAE(nn.Module):
    kind = "base"

    def __init__(self, d):
        super().__init__()
        self.d = d

    def reconstruct(self, x):
        return self.decode(self.encode(x))

    def forward(self, x):
        return self.reconstruct(x)

    def encoder_parameters(self):
        raise NotImplementedError


# ------------------------------------------------------------------------------------------ autoencoders
class VanillaAE(BaseAE):
    """Fully connected: 784 - 512 - 256 - d - 256 - 512 - 784."""
    kind = "vanilla"

    def __init__(self, d):
        super().__init__(d)
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, d))
        self.decoder = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(),
                                     nn.Linear(512, 784), nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28)))

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def encoder_parameters(self):
        return self.encoder.parameters()

    def loss(self, x):
        mse = F.mse_loss(self.reconstruct(x), x)
        return mse, {"mse": mse.item()}


class ConvAE(BaseAE):
    """Two strided convolutions, a dense bottleneck of size d and a mirrored transposed-convolution decoder.
    With noise_sigma > 0 it becomes the denoising autoencoder: noisy input, clean target."""
    kind = "conv"

    def __init__(self, d, noise_sigma=0.0):
        super().__init__(d)
        self.noise_sigma = noise_sigma
        self.body = conv_encoder_body()
        self.fc = nn.Linear(64 * 7 * 7, d)
        self.decoder = conv_decoder_body(d)
        if noise_sigma > 0:
            self.kind = "denoising"

    def encode(self, x):
        return self.fc(self.body(x))

    def decode(self, z):
        return self.decoder(z)

    def encoder_parameters(self):
        return list(self.body.parameters()) + list(self.fc.parameters())

    def loss(self, x):
        x_in = (x + self.noise_sigma * torch.randn_like(x)).clamp(0, 1) if (self.noise_sigma > 0 and self.training) else x
        mse = F.mse_loss(self.reconstruct(x_in), x)
        return mse, {"mse": mse.item()}


class VAE(BaseAE):
    """Convolutional variational autoencoder; loss = reconstruction (BCE) + beta * KL divergence."""
    kind = "vae"

    def __init__(self, d, beta=1.0):
        super().__init__(d)
        self.beta = beta
        self.body = conv_encoder_body()
        self.fc_mu = nn.Linear(64 * 7 * 7, d)
        self.fc_logvar = nn.Linear(64 * 7 * 7, d)
        self.decoder = conv_decoder_body(d)

    def encode_dist(self, x):
        h = self.body(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def encode(self, x):
        return self.encode_dist(x)[0]            # the mean is used as the feature vector

    def decode(self, z):
        return self.decoder(z)

    def encoder_parameters(self):
        return list(self.body.parameters()) + list(self.fc_mu.parameters()) + list(self.fc_logvar.parameters())

    def loss(self, x):
        mu, logvar = self.encode_dist(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        recon = self.decode(z)
        bce = F.binary_cross_entropy(recon, x, reduction="sum") / x.size(0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        return bce + self.beta * kl, {"mse": F.mse_loss(recon, x).item(), "kl": kl.item()}


class ContractiveAE(BaseAE):
    """Single sigmoid hidden layer (d units) with a decoder; the penalty is the squared Frobenius norm of the
    Jacobian of the hidden layer, which has a closed form: sum_i (h_i (1 - h_i))^2 * ||W_i||^2."""
    kind = "contractive"

    def __init__(self, d, lam=1e-3):
        super().__init__(d)
        self.lam = lam
        self.enc = nn.Linear(784, d)
        self.decoder = nn.Sequential(nn.Linear(d, 784), nn.Sigmoid(), nn.Unflatten(1, (1, 28, 28)))

    def encode(self, x):
        return torch.sigmoid(self.enc(x.flatten(1)))

    def decode(self, z):
        return self.decoder(z)

    def encoder_parameters(self):
        return self.enc.parameters()

    def loss(self, x):
        h = self.encode(x)
        recon = self.decode(h)
        rec = ((recon - x) ** 2).flatten(1).sum(1).mean()
        w2 = (self.enc.weight ** 2).sum(1)                                # ||W_i||^2 for every hidden unit
        penalty = (((h * (1 - h)) ** 2) * w2).sum(1).mean()
        return rec + self.lam * penalty, {"mse": F.mse_loss(recon, x).item(), "penalty": penalty.item()}


class Discriminator(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.LeakyReLU(0.2), nn.Linear(256, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1))

    def forward(self, z):
        return self.net(z)


class AAE(ConvAE):
    """Adversarial autoencoder: the convolutional autoencoder plus a discriminator that pushes the latent codes
    towards the prior N(0, I) (encoder = generator). Training is done by `train_step` (three updates per batch)."""
    kind = "aae"

    def __init__(self, d):
        super().__init__(d)
        self.disc = Discriminator(d)

    def train_step(self, x, opt_ae, opt_d, opt_g, adv_weight):
        bce = F.binary_cross_entropy_with_logits
        opt_ae.zero_grad()
        mse = F.mse_loss(self.reconstruct(x), x)
        mse.backward()
        opt_ae.step()
        z_fake = self.encode(x)
        z_real = torch.randn_like(z_fake)
        opt_d.zero_grad()
        d_loss = bce(self.disc(z_real), torch.ones(len(x), 1, device=x.device)) + \
            bce(self.disc(z_fake.detach()), torch.zeros(len(x), 1, device=x.device))
        d_loss.backward()
        opt_d.step()
        opt_g.zero_grad()
        g_loss = adv_weight * bce(self.disc(self.encode(x)), torch.ones(len(x), 1, device=x.device))
        g_loss.backward()
        opt_g.step()
        return {"mse": mse.item(), "disc": d_loss.item(), "gen": g_loss.item()}


def build_ae(kind, d, cfg=None, **kw):
    a = (cfg or {}).get("autoencoders", {})
    if kind == "vanilla":
        return VanillaAE(d)
    if kind == "conv":
        return ConvAE(d)
    if kind == "denoising":
        return ConvAE(d, noise_sigma=kw.get("sigma", a.get("denoise_sigma", 0.3)))
    if kind == "vae":
        return VAE(d, beta=kw.get("beta", a.get("vae_beta", 1.0)))
    if kind == "contractive":
        return ContractiveAE(d, lam=kw.get("lam", a.get("cae_lambda", 1e-3)))
    if kind == "aae":
        return AAE(d)
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------ classifiers
class Head(nn.Module):
    """Dense(256) - ReLU - Dropout - Dense(10), applied to the latent features."""

    def __init__(self, d, hidden=256, dropout=0.3, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, z):
        return self.net(z)


class RawCNN(nn.Module):
    """Baseline on raw pixels."""

    def __init__(self, n_classes=10, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                                 nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.net(x)


class RawMLP(nn.Module):
    def __init__(self, n_classes=10, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.net(x)


class EncoderClassifier(nn.Module):
    """Pre-trained encoder + classification head (approach B, fine-tuned end to end)."""

    def __init__(self, ae, hidden=256, dropout=0.3):
        super().__init__()
        self.ae = ae
        self.head = Head(ae.d, hidden, dropout)

    def forward(self, x):
        return self.head(self.ae.encode(x))


class MultiTaskNet(nn.Module):
    """Approach C: shared convolutional encoder, decoder for reconstruction and a classification head."""

    def __init__(self, d, hidden=256, dropout=0.3):
        super().__init__()
        self.ae = ConvAE(d)
        self.head = Head(d, hidden, dropout)

    def forward(self, x):
        z = self.ae.encode(x)
        return self.ae.decode(z), self.head(z)

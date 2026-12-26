"""Gradio demo: classify a clothing image with the fine-tuned autoencoder classifier, show the autoencoder
reconstruction and flag unusual images with the reconstruction-error anomaly score.

    python app.py --out_dir outputs            # needs the finished run (checkpoints and results)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import CLASSES
from models import EncoderClassifier, build_ae


def load_models(out_dir, config="configs/default.json", device="cpu"):
    cfg = json.load(open(config))
    out = Path(out_dir)
    main_d, anomaly_d = cfg["main_latent"], cfg["anomaly"]["latent"]
    ae = build_ae("conv", main_d, cfg)
    ae.load_state_dict(torch.load(out / "checkpoints" / ("conv_d%d.pt" % main_d), map_location=device))
    clf = EncoderClassifier(build_ae("conv", main_d, cfg), cfg["classifier"]["head_hidden"], cfg["classifier"]["dropout"])
    clf.load_state_dict(torch.load(out / "checkpoints" / ("clf_B_conv_d%d.pt" % main_d), map_location=device))
    detector = build_ae("conv", anomaly_d, cfg)
    detector.load_state_dict(torch.load(out / "checkpoints" / ("conv_d%d.pt" % anomaly_d), map_location=device))
    threshold = json.load(open(out / "results" / "anomaly.json"))["corruptions"]["conv"]["threshold"]
    return clf.eval(), ae.eval(), detector.eval(), threshold


def preprocess(img, invert=True):
    """Any PIL image -> (1, 1, 28, 28) float tensor in [0, 1]. Fashion-MNIST items are light on a dark background,
    so photos with a light background are inverted."""
    from PIL import Image
    g = img.convert("L")
    w, h = g.size
    side = max(w, h)
    canvas = Image.new("L", (side, side), 255 if invert else 0)
    canvas.paste(g, ((side - w) // 2, (side - h) // 2))
    arr = np.asarray(canvas.resize((28, 28), Image.BILINEAR), dtype=np.float32) / 255
    if invert:
        arr = 1 - arr
    return torch.from_numpy(arr).view(1, 1, 28, 28)


@torch.no_grad()
def analyse(models, img, invert=True):
    clf, ae, detector, threshold = models
    x = preprocess(img, invert)
    probs = torch.softmax(clf(x), 1)[0].numpy()
    recon = ae.reconstruct(x)[0, 0].numpy()
    score = float(((detector.reconstruct(x) - x) ** 2).mean())
    return {CLASSES[i]: float(probs[i]) for i in range(10)}, recon, x[0, 0].numpy(), score, score > threshold


def main():
    import gradio as gr
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    models = load_models(args.out_dir)

    def run(img, invert):
        if img is None:
            return None, None, None, "no image"
        probs, recon, inp, score, odd = analyse(models, img, invert)
        verdict = "UNUSUAL image (score %.4f above the threshold %.4f)" % (score, models[3]) if odd else \
            "typical image (score %.4f, threshold %.4f)" % (score, models[3])
        return probs, np.kron(inp, np.ones((8, 8))), np.kron(recon, np.ones((8, 8))), verdict

    demo = gr.Interface(
        fn=run,
        inputs=[gr.Image(type="pil", label="Clothing image"), gr.Checkbox(True, label="invert colours (photo with light background)")],
        outputs=[gr.Label(num_top_classes=5, label="Predicted class"), gr.Image(label="Input (28 x 28)"),
                 gr.Image(label="Autoencoder reconstruction"), gr.Textbox(label="Anomaly check")],
        title="Fashion-MNIST: autoencoder-based classifier with anomaly detection",
        description="The encoder was pre-trained without labels, fine-tuned for classification, and the same autoencoder's "
                    "reconstruction error flags images that do not look like the training data.")
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()

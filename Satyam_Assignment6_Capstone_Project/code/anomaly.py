"""Anomaly detection with autoencoders: the reconstruction error of an image is its anomaly score.

Two settings: (1) corrupted images (noise, salt & pepper, occlusion, upside down) against clean ones,
(2) a class that was held out of the training data against the classes the autoencoder has seen.
"""
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve

from data import CORRUPTIONS, CLASSES
from train import recon_errors, train_ae


def detector_metrics(normal, anomalous, threshold):
    """AUC plus precision / recall / F1 of the rule 'score > threshold means anomaly'."""
    y_true = np.r_[np.zeros(len(normal)), np.ones(len(anomalous))]
    y_score = np.r_[normal, anomalous]
    pred = (y_score > threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    fpr_ = float((normal > threshold).mean())
    return {"auc": float(roc_auc_score(y_true, y_score)), "precision": float(p), "recall": float(r), "f1": float(f1),
            "false_positive_rate": fpr_}


def roc_points(normal, anomalous):
    y_true = np.r_[np.zeros(len(normal)), np.ones(len(anomalous))]
    fpr, tpr, _ = roc_curve(y_true, np.r_[normal, anomalous])
    return fpr, tpr


def corruption_detection(models, data, cfg, seed=0):
    """models: {kind: trained autoencoder}. Returns metrics per kind and corruption, and the raw scores."""
    gen = torch.Generator().manual_seed(seed)
    pct = cfg["anomaly"]["percentile"]
    x_test = data["x_test"]
    results, scores = {}, {}
    for kind, model in models.items():
        thr = float(np.percentile(recon_errors(model, data["x_val"]).cpu().numpy(), pct))
        clean = recon_errors(model, x_test).cpu().numpy()
        results[kind], scores[kind] = {}, {"clean": clean}
        for name, fn in CORRUPTIONS.items():
            bad = recon_errors(model, fn(x_test, gen=gen)).cpu().numpy()
            results[kind][name] = detector_metrics(clean, bad, thr)
            scores[kind][name] = bad
        results[kind]["threshold"] = thr
    return results, scores


def holdout_detection(data, cfg, kinds, d, epochs, classes, log=None):
    """For every class c: train on all other classes, treat the images of c as anomalies."""
    pct = cfg["anomaly"]["percentile"]
    results, scores, roc = {}, {}, {}
    for c in classes:
        keep_tr = data["y_train"] != c
        keep_va = data["y_val"] != c
        keep_te = data["y_test"] != c
        for kind in kinds:
            model, _ = train_ae(kind, d, data, cfg, epochs=epochs, x_train=data["x_train"][keep_tr])
            thr = float(np.percentile(recon_errors(model, data["x_val"][keep_va]).cpu().numpy(), pct))
            normal = recon_errors(model, data["x_test"][keep_te]).cpu().numpy()
            odd = recon_errors(model, data["x_test"][~keep_te]).cpu().numpy()
            key = "%s|%s" % (kind, CLASSES[c])
            results[key] = detector_metrics(normal, odd, thr)
            results[key]["threshold"] = thr
            scores[key] = {"normal": normal, "anomaly": odd}
            roc[key] = roc_points(normal, odd)
    return results, scores, roc

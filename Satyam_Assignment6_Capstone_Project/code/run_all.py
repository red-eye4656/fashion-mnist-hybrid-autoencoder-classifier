"""Runs the whole capstone pipeline (Track C: autoencoder + classifier system on Fashion-MNIST).

    python run_all.py --quick                  # smoke test on a tiny subset (minutes on CPU)
    python run_all.py                          # full run (about 1 hour on a Colab T4 GPU)
    python run_all.py --stage ae               # one stage: data | ae | features | classify | semi | anomaly | ablation | viz | bundle

Finished work is cached in --out_dir (checkpoints and JSON files), so an interrupted run can be restarted.
"""
import argparse
import copy
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

import viz
from anomaly import corruption_detection, holdout_detection, roc_points
from data import CLASSES, CORRUPTIONS, add_gaussian_noise, labeled_subset, make_splits, set_seed
from models import EncoderClassifier, RawCNN, RawMLP, build_ae, n_parameters
from train import (Logger, encode_all, feature_report, fit_head, pca_features, recon_errors, train_ae, train_classifier,
                   train_multitask, train_steps)


# ------------------------------------------------------------------------------------------ setup
class Ctx:
    pass


def make_ctx(args):
    cfg = json.load(open(args.config))
    if args.quick:
        q, a = cfg["quick"], cfg["autoencoders"]
        a["epochs"], a["latent_dims"] = q["ae_epochs"], q["latent_dims"]
        cfg["classifier"]["epochs"], cfg["main_latent"] = q["clf_epochs"], q["main_latent"]
        cfg["semi"].update(steps=q["semi_steps"], fractions=q["semi_fractions"], seeds=q["semi_seeds"])
        cfg["multitask"].update(steps=q["mt_steps"], eval_every=q["mt_eval_every"])
        cfg["anomaly"].update(epochs=q["anomaly_epochs"], holdout_classes=q["holdout_classes"], latent=q["latent_dims"][-1])
        cfg["ablation"].update(noise_sigmas=cfg["ablation"]["noise_sigmas"][:2], vae_betas=cfg["ablation"]["vae_betas"][:2],
                               cae_lambdas=cfg["ablation"]["cae_lambdas"][:2])
    ctx = Ctx()
    ctx.cfg, ctx.quick = cfg, args.quick
    ctx.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])
    ctx.data = make_splits(cfg, ctx.dev, args.data_root, quick=args.quick)
    ctx.out = Path(args.out_dir)
    for sub in ("checkpoints", "results", "plots"):
        (ctx.out / sub).mkdir(parents=True, exist_ok=True)
    ctx.log = Logger(str(ctx.out / "tb")) if not args.quick else Logger(None)
    return ctx


def jsave(ctx, name, obj):
    with open(ctx.out / "results" / name, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def jload(ctx, name, default=None):
    p = ctx.out / "results" / name
    return json.load(open(p)) if p.exists() else default


def plot_path(ctx, name):
    return str(ctx.out / "plots" / name)


def ae_key(kind, d):
    return "%s_d%d" % (kind, d)


def get_ae(ctx, kind, d):
    m = build_ae(kind, d, ctx.cfg).to(ctx.dev)
    m.load_state_dict(torch.load(ctx.out / "checkpoints" / (ae_key(kind, d) + ".pt"), map_location=ctx.dev))
    return m.eval()


def confusion(logits, y):
    pred = logits.argmax(1).cpu().numpy()
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y.cpu().numpy(), pred), 1)
    return cm


def summarize_run(name, res, y_test, **extra):
    cm = confusion(res["test_logits"], y_test)
    out = {"name": name, "test_acc": res["test_acc"], "confusion": cm.tolist(),
           "per_class_acc": (cm.diagonal() / cm.sum(1)).tolist()}
    for k in ("val_acc", "best_epoch", "recon_mse"):
        if k in res:
            out[k] = res[k]
    out.update(extra)
    return out


# ------------------------------------------------------------------------------------------ stages
def stage_data(ctx):
    d = ctx.data
    viz.plot_samples(d["x_train"], d["y_train"], plot_path(ctx, "01_samples_grid.png"))
    viz.plot_data_overview(d["y_train"], d["y_test"], d["x_train"], plot_path(ctx, "02_data_overview.png"))
    viz.plot_architecture(plot_path(ctx, "03_architecture_diagram.png"))
    info = {k: len(v) for k, v in d.items() if k.startswith("x_")}
    jsave(ctx, "data_info.json", info)
    print(info)


def stage_ae(ctx):
    cfg = ctx.cfg
    a = cfg["autoencoders"]
    hist = jload(ctx, "ae_histories.json", {})
    summary = jload(ctx, "ae_summary.json", {})
    for d in a["latent_dims"]:
        for kind in a["kinds"]:
            key = ae_key(kind, d)
            path = ctx.out / "checkpoints" / (key + ".pt")
            if path.exists() and key in summary:
                continue
            t0 = time.time()
            model, h = train_ae(kind, d, ctx.data, cfg, log=ctx.log, tag=key)
            torch.save(model.state_dict(), path)
            hist[key] = h
            summary[key] = {"kind": kind, "d": d, "params": n_parameters(model),
                            "test_mse": recon_errors(model, ctx.data["x_test"]).mean().item(), "val_mse": min(row["val_mse"] for row in h),
                            "seconds": time.time() - t0}
            print("%-18s test MSE %.5f | %d params | %.0fs" % (key, summary[key]["test_mse"], summary[key]["params"], summary[key]["seconds"]))
            jsave(ctx, "ae_histories.json", hist)
            jsave(ctx, "ae_summary.json", summary)


def stage_features(ctx):
    cfg, data = ctx.cfg, ctx.data
    a = cfg["autoencoders"]
    q = {}
    xt, xv, xe = data["x_train"], data["x_val"], data["x_test"]
    yt, yv, ye = data["y_train"], data["y_val"], data["y_test"]
    q["raw_pixels"] = feature_report(xt.flatten(1), yt, xv.flatten(1), yv)
    for d in a["latent_dims"]:
        for kind in a["kinds"]:
            m = get_ae(ctx, kind, d)
            q[ae_key(kind, d)] = feature_report(encode_all(m, xt), yt, encode_all(m, xv), yv)
        ztr, zval = pca_features(xt, xv, d=d)
        q[ae_key("pca", d)] = feature_report(ztr, yt, zval, yv)
        print("d =", d, {k: round(v["linear_probe_acc"], 3) for k, v in q.items() if k.endswith("_d%d" % d)})
    jsave(ctx, "feature_quality.json", q)


def stage_classify(ctx):
    cfg, data = ctx.cfg, ctx.data
    c, main = cfg["classifier"], cfg["main_latent"]
    kinds = cfg["autoencoders"]["kinds"]
    res = {}
    yt = data["y_test"]
    ctx.log_tag = "clf"

    # baselines on raw pixels
    for name, net in (("raw CNN", RawCNN()), ("raw MLP", RawMLP())):
        r = train_classifier(net.to(ctx.dev), data, cfg, log=ctx.log, tag=name)
        res[name] = summarize_run(name, r, yt, approach="baseline", history=r["history"], params=n_parameters(net))
        print(name, round(r["test_acc"], 4))

    # approach A: frozen encoder + head (6 kinds at the main size, the conv AE at every size)
    frozen = [(k, main) for k in kinds] + [("conv", d) for d in cfg["autoencoders"]["latent_dims"] if d != main]
    for kind, d in frozen:
        m = get_ae(ctx, kind, d)
        r = fit_head(encode_all(m, data["x_train"]), data["y_train"], encode_all(m, data["x_val"]), data["y_val"],
                     encode_all(m, data["x_test"]), yt, cfg)
        name = "A frozen %s d%d" % (kind, d)
        res[name] = summarize_run(name, r, yt, approach="A", kind=kind, d=d)
        print(name, round(r["test_acc"], 4))

    # approach B: fine-tuned encoder + head
    for kind in kinds:
        net = EncoderClassifier(copy.deepcopy(get_ae(ctx, kind, main)), c["head_hidden"], c["dropout"]).to(ctx.dev)
        r = train_classifier(net, data, cfg, log=ctx.log, tag="B_" + kind)
        name = "B fine-tuned %s d%d" % (kind, main)
        res[name] = summarize_run(name, r, yt, approach="B", kind=kind, d=main, history=r["history"])
        if kind == "conv":
            torch.save(net.state_dict(), ctx.out / "checkpoints" / ("clf_B_conv_d%d.pt" % main))
        print(name, round(r["test_acc"], 4))

    # approach C: multi-task (alpha * reconstruction + beta * cross-entropy); alpha = 0 is the same network without reconstruction
    mt = cfg["multitask"]
    grid = {}
    for alpha in [0.0] + mt["alphas"]:
        for beta in mt["betas"] if alpha > 0 else [1.0]:
            r = train_multitask(data["x_train"], data["y_train"], data, cfg, main, alpha, beta, mt["steps"],
                                mt["batch_size"], cfg["seed"], eval_every=mt["eval_every"])
            key = "a%g_b%g" % (alpha, beta)
            grid[key] = {"test_acc": r["test_acc"], "recon_mse": r["recon_mse"], "alpha": alpha, "beta": beta}
            name = "C multi-task a=%g b=%g" % (alpha, beta)
            res[name] = summarize_run(name, r, yt, approach="C", alpha=alpha, beta=beta)
            print(name, round(r["test_acc"], 4), "recon", round(r["recon_mse"], 5))
    res["multitask_grid"] = grid
    jsave(ctx, "classification.json", res)


def stage_semi(ctx):
    cfg, data = ctx.cfg, ctx.data
    s, main = cfg["semi"], cfg["main_latent"]
    steps, bs = s["steps"], s["batch_size"]
    feats = {}
    aes = {k: get_ae(ctx, k, main) for k in ("conv", "denoising", "vae", "vanilla")}
    for k, m in aes.items():
        feats[k] = (encode_all(m, data["x_train"]), encode_all(m, data["x_val"]), encode_all(m, data["x_test"]))
    pz = pca_features(data["x_train"], data["x_val"], data["x_test"], d=main)
    results = {}

    def add(method, fraction, acc):
        results.setdefault(method, {}).setdefault(str(fraction), []).append(acc)

    for fraction in s["fractions"]:
        for seed in (s["seeds"] if fraction < 1.0 else s["seeds"][:1]):
            idx = labeled_subset(data["y_train"], fraction, seed).to(ctx.dev)
            xl, yl = data["x_train"][idx], data["y_train"][idx]
            add("raw CNN (labels only)", fraction, train_steps(RawCNN().to(ctx.dev), xl, yl, data, cfg, steps, bs, seed)["val_acc"])
            for k in aes:
                ztr, zva, zte = feats[k]
                r = fit_head(ztr[idx], yl, zva, data["y_val"], zte, data["y_test"], cfg, steps=steps, bs=bs, seed=seed)
                add("frozen %s AE (A)" % k, fraction, r["val_acc"])
            r = fit_head(pz[0][idx], yl, pz[1], data["y_val"], pz[2], data["y_test"], cfg, steps=steps, bs=bs, seed=seed)
            add("PCA features + head", fraction, r["val_acc"])
            net = EncoderClassifier(copy.deepcopy(aes["conv"]), cfg["classifier"]["head_hidden"], cfg["classifier"]["dropout"]).to(ctx.dev)
            add("fine-tuned conv AE (B)", fraction, train_steps(net, xl, yl, data, cfg, steps, bs, seed)["val_acc"])
            r = train_multitask(xl, yl, data, cfg, main, 1.0, 1.0, steps, bs, seed, x_unlabeled=data["x_train"])
            add("multi-task + unlabelled images (C)", fraction, r["val_acc"])
        print("fraction", fraction, {m: round(float(np.mean(v[str(fraction)])), 3) for m, v in results.items() if str(fraction) in v})
    jsave(ctx, "semi_supervised.json", results)


def stage_anomaly(ctx):
    cfg, data = ctx.cfg, ctx.data
    an = cfg["anomaly"]
    d = an["latent"]
    models = {k: get_ae(ctx, k, d) for k in an["kinds"]}
    res_c, scores = corruption_detection(models, data, cfg)
    p = lambda n: plot_path(ctx, n)
    conv = "conv" if "conv" in scores else list(scores)[0]
    sc = scores[conv]
    viz.plot_score_distributions(sc, res_c[conv]["threshold"], p("18_score_distributions_corruptions.png"),
                                 "Anomaly scores of the %s autoencoder: clean vs corrupted test images" % conv)
    viz.plot_roc({n: roc_points(sc["clean"], sc[n]) for n in CORRUPTIONS}, p("19_roc_corruptions.png"),
                 "ROC curves, %s autoencoder" % conv)
    auc = {viz.KIND_LABEL[k]: {n: res_c[k][n]["auc"] for n in CORRUPTIONS} for k in models}
    viz.plot_auc_table(auc, list(auc), list(CORRUPTIONS), p("20_auc_corruptions.png"), "Detection AUC for corrupted images")
    gen = torch.Generator().manual_seed(0)
    viz.plot_corruption_examples(data["x_test"], {n: fn(data["x_test"][:8], gen=gen) for n, fn in CORRUPTIONS.items()},
                                 {conv: models[conv]}, p("21_corruption_examples.png"))

    res_h, sc_h, roc_h = holdout_detection(data, cfg, an["kinds"], d, an["epochs"], an["holdout_classes"])
    first = "%s|%s" % (conv, CLASSES[an["holdout_classes"][0]])
    viz.plot_score_distributions({"seen classes": sc_h[first]["normal"], "held-out class (%s)" % first.split("|")[1]: sc_h[first]["anomaly"]},
                                 res_h[first]["threshold"], p("22_holdout_score_distribution.png"),
                                 "Held-out class detection, %s autoencoder" % conv)
    viz.plot_roc({k: roc_h[k] for k in roc_h if k.startswith(conv)}, p("23_holdout_roc.png"), "ROC, held-out classes (%s autoencoder)" % conv)
    cls = [CLASSES[c] for c in an["holdout_classes"]]
    auc_h = {viz.KIND_LABEL[k]: {c: res_h["%s|%s" % (k, c)]["auc"] for c in cls} for k in an["kinds"]}
    viz.plot_auc_table(auc_h, list(auc_h), cls, p("24_holdout_auc.png"), "AUC for a class never seen in training")
    jsave(ctx, "anomaly.json", {"corruptions": res_c, "holdout": res_h, "latent": d, "percentile": an["percentile"]})
    print({k: {n: round(v[n]["auc"], 3) for n in CORRUPTIONS} for k, v in res_c.items()})
    print({k: round(v["auc"], 3) for k, v in res_h.items()})


def ae_quality(ctx, model, noisy_sigma=None):
    data = ctx.data
    rep = feature_report(encode_all(model, data["x_train"]), data["y_train"], encode_all(model, data["x_val"]), data["y_val"])
    rep["test_mse"] = recon_errors(model, data["x_test"]).mean().item()
    if noisy_sigma:
        gen = torch.Generator().manual_seed(0)
        noisy = add_gaussian_noise(data["x_test"], noisy_sigma, gen)
        with torch.no_grad():
            rep["denoising_mse"] = ((model.reconstruct(noisy) - data["x_test"]) ** 2).mean().item()
            rep["noisy_input_mse"] = ((noisy - data["x_test"]) ** 2).mean().item()
    return rep


def stage_ablation(ctx):
    cfg = ctx.cfg
    main, ab = cfg["main_latent"], cfg["ablation"]
    out = {"denoising_sigma": {}, "vae_beta": {}, "cae_lambda": {}, "conv_reference": None}
    ref = get_ae(ctx, "conv", main)
    out["conv_reference"] = ae_quality(ctx, ref, 0.3)
    for sg in ab["noise_sigmas"]:
        m, _ = train_ae("denoising", main, ctx.data, cfg, sigma=sg)
        out["denoising_sigma"][str(sg)] = ae_quality(ctx, m, 0.3)
        print("sigma", sg, {k: round(v, 4) for k, v in out["denoising_sigma"][str(sg)].items()})
    for b in ab["vae_betas"]:
        m, _ = train_ae("vae", main, ctx.data, cfg, beta=b)
        out["vae_beta"][str(b)] = ae_quality(ctx, m)
        print("beta", b, {k: round(v, 4) for k, v in out["vae_beta"][str(b)].items()})
    for lam in ab["cae_lambdas"]:
        m, _ = train_ae("contractive", main, ctx.data, cfg, lam=lam)
        out["cae_lambda"][str(lam)] = ae_quality(ctx, m)
        print("lambda", lam, {k: round(v, 4) for k, v in out["cae_lambda"][str(lam)].items()})
    jsave(ctx, "ablation.json", out)
    p = lambda n: plot_path(ctx, n)
    for key, xs, name, xl, title in (("denoising_sigma", ab["noise_sigmas"], "28_ablation_denoising.png", "noise level sigma", "Denoising pre-training"),
                                     ("vae_beta", ab["vae_betas"], "29_ablation_vae_beta.png", "KL weight beta", "VAE regularisation"),
                                     ("cae_lambda", ab["cae_lambdas"], "30_ablation_cae_lambda.png", "contraction weight lambda", "Contractive penalty")):
        rows = out[key]
        series = {"linear probe accuracy": [rows[str(x)]["linear_probe_acc"] for x in xs],
                  "test reconstruction MSE": [rows[str(x)]["test_mse"] for x in xs],
                  "silhouette": [rows[str(x)]["silhouette"] for x in xs]}
        viz.plot_ablation(xs, series, p(name), title, xl, None)


def stage_viz(ctx):
    cfg, data = ctx.cfg, ctx.data
    kinds, dims, main = cfg["autoencoders"]["kinds"], cfg["autoencoders"]["latent_dims"], cfg["main_latent"]
    p = lambda n: plot_path(ctx, n)
    x, y = data["x_test"], data["y_test"]
    models = {k: get_ae(ctx, k, main) for k in kinds}
    named = {viz.KIND_LABEL[k]: m for k, m in models.items()}
    viz.plot_reconstructions(named, x, p("04_ae_reconstructions.png"))
    summary, hist = jload(ctx, "ae_summary.json"), jload(ctx, "ae_histories.json")
    viz.plot_recon_vs_dim(summary, kinds, dims, p("05_recon_vs_bottleneck.png"))
    viz.plot_ae_curves({k: hist[ae_key(k, main)] for k in kinds}, p("06_ae_training_curves.png"))
    per_class = {}
    for k in ("vanilla", "conv", "vae"):
        e = recon_errors(models[k], x)
        per_class[k] = [e[y == c].mean().item() for c in range(10)]
    viz.plot_per_class_recon(per_class, p("07_per_class_recon_error.png"), "Reconstruction error by class (d = %d)" % main)
    gen = torch.Generator().manual_seed(0)
    viz.plot_denoising_examples(models["denoising"], models["conv"], x, add_gaussian_noise(x[:8], 0.3, gen), p("08_denoising_examples.png"))

    feats = {k: encode_all(m, x) for k, m in models.items()}
    feats["pca"] = pca_features(data["x_train"], x, d=main)[1]
    feats["raw"] = x.flatten(1)
    viz.plot_tsne_grid(feats, y, p("09_tsne_latent_spaces.png"), n_points=cfg["quick"]["tsne_points"] if ctx.quick else 3000)
    q = jload(ctx, "feature_quality.json")
    viz.plot_probe_vs_dim(q, kinds, dims, p("10_probe_vs_dimension.png"), raw=q["raw_pixels"])
    sil = {viz.KIND_LABEL[k]: q[ae_key(k, main)]["silhouette"] for k in kinds + ["pca"]}
    viz.plot_bars(sil, p("11_silhouette_comparison.png"), "Silhouette score of the latent features (d = %d)" % main, "silhouette", scale=1, fmt="%.3f")

    cl = jload(ctx, "classification.json")
    runs = {k: v for k, v in cl.items() if k != "multitask_grid"}
    show = {}
    for k in ("raw CNN", "raw MLP"):
        show[k] = runs[k]["test_acc"]
    for k in kinds:
        show["A frozen %s" % k] = runs["A frozen %s d%d" % (k, main)]["test_acc"]
    for k in kinds:
        show["B tuned %s" % k] = runs["B fine-tuned %s d%d" % (k, main)]["test_acc"]
    best_c = max((v for k, v in runs.items() if v.get("approach") == "C" and v["alpha"] > 0), key=lambda v: v["val_acc"])
    show["C no reconstruction (alpha 0)"] = runs["C multi-task a=0 b=1"]["test_acc"]
    show["C best: %s" % best_c["name"].replace("C multi-task ", "")] = best_c["test_acc"]
    colors = ["gray"] * 2 + ["C0"] * len(kinds) + ["C1"] * len(kinds) + ["C2"] * 2
    viz.plot_bars(show, p("12_classification_comparison.png"), "Test accuracy: raw pixels vs learned features (d = %d)" % main,
                  "test accuracy (%)", ylim=(max(min(show.values()) * 100 - 5, 0), 100), colors=colors, rotate=45)
    best_auto = max((v for v in runs.values() if v.get("approach") in ("A", "B", "C")), key=lambda v: v["val_acc"])
    cms = {"raw CNN (baseline)": np.array(runs["raw CNN"]["confusion"]), best_auto["name"]: np.array(best_auto["confusion"])}
    viz.plot_confusions(cms, p("13_confusion_matrices.png"))
    best_a = max((v for v in runs.values() if v.get("approach") == "A"), key=lambda v: v["val_acc"])
    best_b = max((v for v in runs.values() if v.get("approach") == "B"), key=lambda v: v["val_acc"])
    viz.plot_per_class_accuracy({"raw CNN": runs["raw CNN"]["per_class_acc"], best_a["name"]: best_a["per_class_acc"],
                                 best_b["name"]: best_b["per_class_acc"], best_c["name"]: best_c["per_class_acc"]}, p("14_per_class_accuracy.png"))
    viz.plot_classifier_curves({"raw CNN": runs["raw CNN"]["history"], "raw MLP": runs["raw MLP"]["history"],
                                best_b["name"]: best_b["history"]}, p("15_classifier_curves.png"))
    semi = jload(ctx, "semi_supervised.json")
    table = {m: {float(f): (float(np.mean(v)), float(np.std(v))) for f, v in d.items()} for m, d in semi.items()}
    viz.plot_label_fraction(table, p("16_label_fraction_curves.png"))
    mt = cfg["multitask"]
    viz.plot_multitask_heatmap(cl["multitask_grid"], mt["alphas"], mt["betas"], p("17_multitask_heatmap.png"))

    ia, ib = (y == 0).nonzero()[0].item(), (y == 9).nonzero()[0].item()
    viz.plot_interpolation({"Conv AE": models["conv"], "VAE": models["vae"], "Vanilla AE": models["vanilla"]}, x, ia, ib, p("25_latent_interpolation.png"))
    viz.plot_generated({"VAE": models["vae"], "Adversarial AE": models["aae"], "Conv AE (no prior)": models["conv"]}, main,
                       p("26_generated_samples.png"), device=ctx.dev)
    net = EncoderClassifier(copy.deepcopy(models["conv"]), cfg["classifier"]["head_hidden"], cfg["classifier"]["dropout"]).to(ctx.dev)
    net.load_state_dict(torch.load(ctx.out / "checkpoints" / ("clf_B_conv_d%d.pt" % main), map_location=ctx.dev))
    viz.plot_saliency(net, x, y, p("27_saliency_maps.png"))
    print("figures:", len(list((ctx.out / "plots").glob("*.png"))))


def stage_bundle(ctx):
    out = ctx.out.resolve().parent / "results_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ctx.out.resolve().rglob("*"):
            if f.is_file() and "checkpoints" not in f.parts:
                z.write(f, Path(ctx.out.name) / f.relative_to(ctx.out.resolve()))
    print("bundle:", out, "%.0f KB" % (out.stat().st_size / 1024))


STAGES = {"data": stage_data, "ae": stage_ae, "features": stage_features, "classify": stage_classify, "semi": stage_semi,
          "anomaly": stage_anomaly, "ablation": stage_ablation, "viz": stage_viz, "bundle": stage_bundle}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--stage", default="all", choices=["all"] + list(STAGES))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    ctx = make_ctx(args)
    for s in (list(STAGES) if args.stage == "all" else [args.stage]):
        print("\n===== stage: %s =====" % s)
        t0 = time.time()
        STAGES[s](ctx)
        print("(%s: %.0fs)" % (s, time.time() - t0))
    ctx.log.close()


if __name__ == "__main__":
    main()

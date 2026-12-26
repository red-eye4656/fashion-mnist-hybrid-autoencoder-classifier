# Assignment 6: Hybrid Autoencoder + Classifier System

## Project overview
This project compares six autoencoder families and multiple classifier architectures on Fashion-MNIST. It evaluates reconstruction, latent feature quality, classification, semi-supervised learning, multitask learning, anomaly detection, and ablation studies.

## Dataset and partition
The original Fashion-MNIST training set (60,000 images) and official test set (10,000 images) were combined into a pool of 70,000 images. A stratified 70/15/15 partition was then created:

- Training: 49,000 images
- Validation: 10,500 images
- Test: 10,500 images

The new test partition is not the untouched official Fashion-MNIST test set.

## Main results
- Raw CNN: 92.12% test accuracy.
- Raw MLP: 88.90% test accuracy.
- Fine-tuned denoising AE: 91.43%.
- Fine-tuned convolutional AE: 91.18%.
- Best Conv AE reconstruction: latent 128, test MSE 0.003782, validation MSE 0.003740.
- VAE latent 128: 86.69% validation linear-probe accuracy.
- Conv AE anomaly AUC: 99.87% Gaussian noise and 99.99% salt-and-pepper corruption.

## Experiments
Six autoencoder families: vanilla, convolutional, denoising, variational, contractive, and adversarial. Latent dimensions: 16, 32, 64, and 128.

Additional experiments include classifier baselines, semi-supervised learning, multitask learning, anomaly detection, and ablations.

## Project structure
- code/: source, configuration, dataset files, notebook.
- models/checkpoints/: saved PyTorch checkpoints.
- outputs/plots/: experiment visualizations.
- outputs/results/: JSON metrics.
- outputs/tb/: TensorBoard logs.
- demo/: demonstration video.
- Technical_Report.pdf and Presentation.pptx.

## Reproducibility
Default random seed: 42. Review code/configs/default.json.

Run from the package root:

~~~bash
cd code
python run_all.py --stage all --out_dir ../outputs
~~~

Install dependencies:

~~~bash
pip install -r requirements.txt
~~~

## Methodology and validity
- Autoencoder training restores the checkpoint with the best recorded validation reconstruction loss.
- Classifier training uses validation accuracy for epoch-based checkpoint selection where configured.
- Fixed-step experiments follow prescribed training budgets.
- The new test partition comes from the merged 70,000-image pool; it is not the untouched official test set.
- Reconstruction, feature quality, classification, and anomaly metrics measure different properties.
- Ablation findings apply to the tested settings and are not universal optima.

## Demo
The demonstration video is included in demo/.

## Submission contents
Source code, notebook, configuration, dataset files, model checkpoints, experiment results, visualizations, TensorBoard logs, technical report, presentation, and demo video.


## External project assets

Large files are hosted separately to keep this submission ZIP within
the 50 MB upload limit.

- Model checkpoints (25 trained models): [ADD GOOGLE DRIVE LINK]
- Final demonstration video: [ADD GOOGLE DRIVE OR YOUTUBE LINK]

The Fashion-MNIST dataset is downloaded by the project's data loader.
It is not included in this submission archive.

## External submission files

- **Trained model checkpoints:** [Download model_checkpoints.zip](https://drive.google.com/file/d/11fLvz95XJ93Qq_nG_G3CxaKeN3W2pERj/view?usp=sharing)
- **Silent project demonstration video:** [Watch project demo](https://drive.google.com/file/d/1FfUk8e2-JEWDV7CNScnH4ak0nYx22dOR/view?usp=sharing)

The checkpoint archive is hosted separately on Google Drive to keep this
submission ZIP compact. The demo video is also available through the link above.

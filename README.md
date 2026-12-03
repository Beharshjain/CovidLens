# CovidLens

4-Class Chest X-Ray Classifier — COVID-19, Pneumonia, TB, Normal — with VGG19 + Grad-CAM

A chest X-ray classifier built with transfer learning. Give it a frontal chest X-ray and it predicts one of four classes — COVID-19, Pneumonia, Tuberculosis (TB) or Normal — and shows a Grad-CAM heatmap of where it was looking, so the prediction can be checked instead of just trusted.

This grew out of my Sep–Oct '25 college project on chest X-ray classification (Department of Electrical Engineering). The code, the training and the numbers here are the reworked version I can actually show and explain.

## How it works

- **Model:** VGG19 pre-trained on ImageNet, frozen, with a custom head — GlobalAveragePooling, Dense(256, ReLU), BatchNorm, Dropout(0.5), Dense(4, softmax). Only the head is trained.
- **Optimiser:** Adamax, learning rate 1e-4.
- **Input:** 224x224 RGB, VGG19 ImageNet preprocessing.
- **Split:** stratified 80/10/10 train/val/test, so every split keeps the same class balance. The test set is touched once, in `src/evaluate.py`.
- **Class imbalance:** handled with balanced class weights, not by duplicating images.
- **Augmentation:** horizontal flip only. A chest X-ray flipped left-right is still a valid X-ray. A vertical flip or rotation would put the heart and diaphragm in impossible places, so those are not used.
- **Explainability:** Grad-CAM on the last VGG19 convolution block (`block5_conv4`). If the hot region is not on the lungs, the prediction is not trustworthy even when the confidence is high.

## Data

Two public datasets, combined into four classes. Images are not in this repo — download them with the steps in `data/README.md`.

| Class | Source | Original class | Full size |
|---|---|---|---|
| COVID-19 | COVID-19 Radiography Database | COVID | 3,616 |
| Normal | COVID-19 Radiography Database | Normal | 10,192 |
| Pneumonia | COVID-19 Radiography Database | Viral Pneumonia | 1,345 |
| TB | Tuberculosis TB Chest X-Ray Dataset | Tuberculosis | 3,500 (IEEE DataPort release) |

Lung Opacity (6,012 images in the Radiography Database) is **not** used — it is a different condition from TB, and putting it in the TB class would have been wrong.

Citations: Chowdhury, Rahman, Khandakar et al., "Can AI help in screening Viral and COVID-19 pneumonia using X-ray?", *Computers in Biology and Medicine*, 2020. Rahman, Khandakar, Kadir et al., "Reliable Tuberculosis Detection using Chest X-ray with Deep Learning, Segmentation and Visualization", *IEEE Access*, 2020. Both datasets are for research / non-commercial use.

## Results — pilot run (this machine)

<!-- PILOT_RESULTS_START -->
Pilot run, run on this machine (CPU only, no GPU) — test accuracy **82.5%** (99/120), macro F1 **0.82**. Full report in `results/classification_report.txt`, `results/metrics.json` and `results/confusion_matrix.png`.

| Class | Precision | Recall | F1 | Correct |
|---|---|---|---|---|
| COVID-19 | 0.71 | 0.73 | 0.72 | 22/30 |
| Normal | 0.74 | 0.67 | 0.70 | 20/30 |
| Pneumonia | 0.93 | 0.93 | 0.93 | 28/30 |
| TB | 0.91 | 0.97 | 0.94 | 29/30 |

- Pilot set: 1,200 images, 300 per class (seed 42), split 80/10/10 — train 959, val 121, test 120 (30 per class).
- Training: frozen VGG19, features extracted once and cached, head trained 30 epochs, best val accuracy 90.9%. Feature extraction took about 5 minutes on this VM's CPU; the head itself trained in about a minute. See `notebooks/02_training.ipynb`.
- Hardware: this VM, CPU only, TensorFlow 2.22.0.
- One honest caveat: I ran the identical pilot three times and got 82.5%, 84.2% and 90.0% test accuracy. With only 120 test images and a randomly initialised head, a few images either way moves the headline number, so treat 82.5% as the committed run and the range as the real uncertainty. A bigger test set would shrink it.

These are pilot numbers, not full-training numbers. The full run is 21k+ images on a GPU (steps below) and will score differently. I am not repeating the 94.85% test accuracy from my Sep–Oct '25 college write-up here, because I could not re-verify that number in this repo — the honest number is the one in `results/`.
<!-- PILOT_RESULTS_END -->

## How to run

```bash
git clone https://github.com/Beharshjain/CovidLens.git
cd CovidLens
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. get the data (see data/README.md), then:
python -m src.data_prep        # builds data/splits/*.csv
python -m src.train            # trains, saves results/best_model.keras
python -m src.evaluate         # test metrics + confusion matrix
python -m src.predict --image data/raw/COVID-19/COVID-1.png --heatmap
python -m src.gradcam --image data/raw/Normal/Normal-1.png
streamlit run app/app.py       # web demo
```

Full training on a GPU (recommended — Colab): upload the repo, download the full datasets into `data/raw/` as described in `data/README.md`, then run the same five commands. On a Colab T4 the full run takes roughly an hour.

## Repo map

```
CovidLens/
  src/
    config.py      shared settings (image size, classes, split)
    data_prep.py   stratified 80/10/10 split -> data/splits/*.csv
    model.py       frozen VGG19 + custom head
    train.py       training with class weights + early stopping
    evaluate.py    test-set report + confusion matrix
    predict.py     single-image prediction (top-2 probabilities)
    gradcam.py     Grad-CAM heatmap for one image
  app/app.py       Streamlit demo (upload -> prediction + Grad-CAM)
  notebooks/
    01_eda.ipynb        real EDA on the pilot set
    02_training.ipynb   the pilot training run, step by step
  data/README.md   where the data comes from + how to download it
  docs/recruiter-qa.md   answers to the questions interviewers ask
  results/         only real outputs from the pilot run
```

## Limitations

- The four classes come from two different source datasets, so the model can partly learn the source (scanner, contrast) instead of the disease. This is the biggest weakness.
- A real patient can have more than one condition at once; this model forces one label.
- It has never seen paediatric X-rays or bedside AP views.
- The pilot ran on 1,200 images. That is enough to prove the pipeline, not enough to claim a clinical-grade model.

**Not for clinical use.** This is a research and education project. It is not a medical device and must not be used to diagnose or treat anyone.

# Data

Images are **not** in this repo. Download them once, then run `python -m src.data_prep`.

## Where the images come from

Two public datasets, combined into the four classes this project predicts:

| Our class | Source | Original class |
|---|---|---|
| COVID-19 | COVID-19 Radiography Database (Kaggle `tawsifurrahman/covid19-radiography-database`) | COVID (3,616 images) |
| Normal | same database | Normal (10,192 images) |
| Pneumonia | same database | Viral Pneumonia (1,345 images) |
| TB | Tuberculosis TB Chest X-Ray Dataset (Kaggle `tawsifurrahman/tuberculosis-tb-chest-xray-dataset`) | Tuberculosis (3,500 images in the IEEE DataPort release; the Kaggle copy lists 2,800 in its table - I used the images as downloaded, counts in `data/splits/` are the truth) |

Lung Opacity (6,012 images in the Radiography Database) is **not** used.
It is a different condition from TB, and mixing it into the TB class
would have been wrong.

## Download (full data)

Option A - Kaggle (needs a free Kaggle account + API key):

```bash
kaggle datasets download -d tawsifurrahman/covid19-radiography-database --unzip -p data/raw/_covid_db
kaggle datasets download -d tawsifurrahman/tuberculosis-tb-chest-xray-dataset --unzip -p data/raw/_tb_db
```

Option B - Hugging Face mirror (no login), used for the pilot run here:

```bash
# COVID-19 Radiography Database mirror
curl -L -o covid19_radiography.zip \
  https://huggingface.co/datasets/umairinayat/fyp-dataset/resolve/main/covid19_radiography.zip
unzip covid19_radiography.zip   # covid19_radiography/COVID/images, Normal/images, ...
# TB images: https://huggingface.co/datasets/mahithareddy312/chest-xray-tb-pneumonia
# (combined/TUBERCULOSIS/ - a mirror of the same Kaggle TB set)
```

Then arrange the folders exactly like this (only the `images/` files,
not the lung masks):

```
data/raw/
  COVID-19/       <- COVID/images/*.png
  Normal/         <- Normal/images/*.png
  Pneumonia/      <- Viral Pneumonia/images/*.png
  TB/             <- combined/TUBERCULOSIS/*.png
```

Then:

```bash
python -m src.data_prep   # writes data/splits/train.csv, val.csv, test.csv
```

## Licence / citation

- COVID-19 Radiography Database: CC BY-NC-SA 4.0. Chowdhury, Rahman,
  Khandakar et al., "Can AI help in screening Viral and COVID-19
  pneumonia using X-ray?", *Computers in Biology and Medicine*, 2020.
- TB Chest X-ray Database: Rahman, Khandakar, Kadir et al., "Reliable
  Tuberculosis Detection using Chest X-ray with Deep Learning,
  Segmentation and Visualization", *IEEE Access*, 2020.
  DOI: 10.21227/mps8-kb56.

Both are for research / non-commercial use. Nothing here is for
clinical use.

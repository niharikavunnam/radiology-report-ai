# Automated Multi-Modal Medical Report Generation from Radiology Scans

A student research prototype for chest X-ray upload, multi-label abnormality prediction using DenseNet121, and a cautious Findings/Impression draft.

## Important limitation
This starter is not a medical device and must not be used for diagnosis, triage, treatment, or patient-care decisions. Predictions may be wrong. Do not describe the generated text as a doctor's report. A qualified radiologist must review the original image and independently approve/edit every statement. The included report generator is a conservative template, not a trained T5/BART model.

## 1. VS Code setup
1. Install Python 3.10 or 3.11 and VS Code.
2. Open this folder in VS Code.
3. Create a terminal and run:
   - Windows: `py -m venv .venv`
   - Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
   - macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`
4. Install packages: `pip install -r requirements.txt`
5. Start the website: `python app.py`
6. Open `http://127.0.0.1:5000`.

The website login works before training, but analysis will clearly state that no trained model is available.

## 2. Download NIH ChestX-ray14
Official source: https://nihcc.app.box.com/v/ChestXray-NIHCC
Kaggle mirror: https://www.kaggle.com/datasets/nih-chest-xrays/data

Download the image archives and metadata CSV. Extract the images so that the folder looks like:
```
data/nih/
  Data_Entry_2017_v2020.csv
  images/
    00000001_000.png
    00000001_001.png
    ...
```
If the CSV has a different filename, `train.py` also checks `Data_Entry_2017.csv`.

## 3. Train the baseline
For a quick pipeline test:
`python train.py --epochs 1 --batch-size 4 --limit 200`

For a longer experiment after verifying the pipeline:
`python train.py --epochs 5 --batch-size 16`

The web app uses a published CheXNet DenseNet121 ChestX-ray14 checkpoint and downloads it on the first analysis if it is missing. The file is saved as `models/model.pth.tar` (about 84 MB); internet access is required. This is a public PyTorch reimplementation checkpoint, not a Stanford-validated medical product. If downloading manually, place the compatible checkpoint at `models/model.pth.tar`. Training with `train.py` writes compatible weights to this same path.

The optional training script saves its separate experimental weights to `models/densenet121_chestxray.pth`; it does not overwrite the app's published CheXNet checkpoint at `models/model.pth.tar`. The starter uses a random train/validation split for demonstration. For research-quality evaluation, split by patient ID to prevent images from the same patient leaking across splits, use a fixed held-out test set, and report per-class AUROC, precision, recall and F1. Tune thresholds on validation data only. NIH labels are report-mined and can be noisy.

## 4. Report-generation stage
Use the IU X-Ray / Open-I paired image-report dataset for a separate report-generation experiment:
https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university
Original source: https://openi.nlm.nih.gov/

The included `report_generator.py` creates a short, structured educational draft from CheXNet scores; it does NOT train T5/BART and is not a clinical report. To implement a separate multimodal generation experiment, preprocess the IU reports into paired image + Findings + Impression examples, split by patient/study, fine-tune a vision-language encoder-decoder, and add factuality evaluation. Never claim a template baseline is a trained generative model.

## 5. Dataset caveats
- NIH ChestX-ray14: 14 labels are weak labels mined from reports, not definitive expert diagnoses.
- IU X-Ray: check the dataset's CC BY-NC-ND 4.0 terms before redistribution or adaptation; the Kaggle listing identifies this license.
- MIMIC-CXR: https://physionet.org/content/mimic-cxr/2.1.0/ requires credentialed access, training and a signed data-use agreement.
- Do not upload identifiable patient images or protected health information to this student prototype.

## 6. Suggested project extensions
- Add patient-level data splitting and robust metrics.
- Add Grad-CAM with validation and a radiologist's review; a heatmap is not proof of disease.
- Fine-tune T5/BART using paired reports and evaluate clinical factuality, not only BLEU/ROUGE.
- Add an explicit review/edit/approve workflow and audit trail.
- Add CSRF protection, secure production secrets, rate limiting, access controls and encrypted storage before any deployment.


## 7. Train the multimodal T5 report generator
Download the IU/Open-I Kaggle dataset and extract:
```
data/iu/
  indiana_reports.csv
  indiana_projections.csv
  images/
    CXR*.png
```
The Kaggle download may use slightly different CSV/image folder names. If so, update `load_pairs()` in `train_report.py` to match the exact columns and paths in your copy. It expects `uid`, `filename`, `findings`, and `impression`.

Install the added packages:
`pip install transformers sentencepiece scikit-learn`

Smoke test:
`python train_report.py --epochs 1 --limit 100 --batch-size 2`

Training:
`python train_report.py --epochs 3 --batch-size 4`

This trains a DenseNet121 visual encoder and projects its spatial feature tokens into T5-small's encoder embedding space. It is a genuine image-conditioned training pipeline, but it is a baseline research implementation, not a clinically validated radiology foundation model. It can be computationally demanding. Start with a small subset to validate data paths and code before full training.

The Flask app currently uses the score-based template draft; the optional T5 checkpoint is not loaded by the analysis route. A future report-generation model must be validated separately; its outputs must not be treated as mutually validating clinical evidence.

## 8. Grad-CAM
The standalone Grad-CAM helper is not part of the current analysis page. Grad-CAM highlights influential model regions; it does not prove that a disease is present or localize pathology with clinical accuracy.

## 9. Important research-quality improvements before final evaluation
- Make patient-level splits for NIH using patient IDs parsed from image names, and study-level splits for IU.
- Avoid leakage between training, validation and test sets.
- Evaluate each NIH label separately using AUROC, precision, recall, F1 and calibrated thresholds.
- Evaluate generated reports with BLEU/ROUGE only as supplementary metrics; add expert clinical factuality review and unsupported-claim analysis.
- Validate heatmaps and reports with qualified radiologists. Never use this prototype for patient care.

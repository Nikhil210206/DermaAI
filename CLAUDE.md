# DermaAI

Skin disease screening web app. A photo goes in; the likely condition, confidence and alternatives come out. It is a student project (Samsung Innovation Campus, AI course, Chapter 9), for education only, never a diagnosis.

v1 (December 2025) is the live site. **v2 is a rebuild in progress, worked on directly in `main`** (no feature branches): new dataset, new disease list, honest evaluation, and Chapter 9 features. v2 should be presented as a rebuild of v1, with a before/after comparison.

## Status (update this section at the end of every work session)

Last updated: 2026-12-15

- [x] Datasets chosen, 13 classes settled, DermNet downloaded and checked
- [x] SkinDisNet and PAD-UFES-20 downloaded, inspected, mapped to the 13 classes
- [x] One clean dataset (`ml/splits.csv`): duplicates removed, no patient group in two splits
- [x] Classifier v2 baseline trained on the fixed split (results below)
- [x] Tried a regularised second run: no better (below). Run 1 stays the model
- [ ] Final test-set evaluation (run once, at the end)
- [x] AutoEncoder photo guard (`ml/photo_guard.py`), tested on 500 Imagenette non-skin photos (results below)
- [x] Grad-CAM heatmaps (`ml/gradcam.py`, results below)
- [x] Backend v2 (`backend/`), tested locally (results below). Not yet deployed: measure memory on Render first
- [ ] Frontend, notebook, README
- [ ] GAN for a rare class (stretch goal)

## Layout

- `backend/app.py`: FastAPI app (v2), `GET /` and `POST /predict`. Run it from inside `backend/`.
- `backend/predictor.py`: classifier, photo guard and heatmap for one photo. Only the convolution part runs in TensorFlow; the class layer, AutoEncoder and CAM heatmap are NumPy. Photo prep must match training: EXIF-upright, RGB, squashed to 264x264 bilinear, then resized to 240.
- `backend/model/`: model files the server loads, in git (about 33 MB). Rebuild them with `python ml/export_backend.py` after any retraining; it also checks the backend gives the same answers as the ML scripts.
- `backend/requirements.txt`: pinned for Render. `uvloop` does not install on Windows.
- `backend/render.yaml`: empty. Render is configured in its dashboard.
- `frontend/`: plain HTML, Tailwind from CDN, vanilla JS. The API URL is hard-coded in `script.js`.
- `ml/classes.py`: the 13 v2 classes in model output order, and the DermNet filename mapping.
- `ml/download_data.py`: gets DermNet; verifies and unpacks the Mendeley zips.
- `ml/build_dataset.py`: cleans and splits the data. Writes `ml/splits.csv` (in git) and an image cache (not in git).
- `ml/train_classifier.py`: trains EfficientNetB1. About 1 hour on a 16-core CPU. Saves `ml/models/classifier.keras` (not in git).
- `ml/evaluate.py val|test`: metrics to `ml/results/`. `val` sets the confidence temperature and cancer threshold; run `test` only once at the end.
- `ml/photo_guard.py`: trains the AutoEncoder guard on classifier features and sets every threshold from val skin photos. `assess()` is the retake / uncertain / ok rule the backend should copy. Saves `ml/models/guard.keras` and `ml/results/guard.json`.
- `ml/gradcam.py`: Grad-CAM with `tf.GradientTape`, batched. `GradCAM.batch()`, `overlay()` and `to_base64_png()` are what the backend should use. Writes `ml/results/gradcam.json` and an example grid (not in git).
- `ml/export_backend.py`: writes `backend/model/` (EfficientNet weights only, heads as NumPy arrays, `config.json` with classes and thresholds) and checks them on all val photos.
- `ml/model.h5`: v1 model, tracked in git even though `*.h5` is ignored. Keep it: it is the "before" model.
- `ml/train_model.py`, `merge_data.py`, `organise_data.py`: v1 scripts, kept for reference. Do not use them for v2.

Live: frontend https://derma-ai-ten.vercel.app, backend https://dermaai-0h90.onrender.com

## Setup on a new laptop

```
git clone https://github.com/Nikhil210206/DermaAI
cd DermaAI
pip install tensorflow scikit-learn pandas pillow matplotlib kagglehub fastapi uvicorn python-multipart jupyter
```

Run the app locally: `cd backend`, then `uvicorn app:app --reload`. `script.js` calls the live Render URL, so point it at `http://127.0.0.1:8000/predict` while testing and change it back afterwards.

## Data (git-ignored, never commit images)

`ml/data/` is not in git. On a new laptop, copy the folder over or rebuild it:

1. `python ml/download_data.py dermnet`
2. In a browser, click "Download All" on the SkinDisNet and PAD-UFES-20 pages. Put both zips, unopened, in `ml/data/archives/`. Mendeley has a human check; do not script around it.
3. `python ml/download_data.py mendeley`, then `python ml/download_data.py imagenette` (99 MB, only for the guard test)
4. `python ml/build_dataset.py` rebuilds the image cache. `git diff ml/splits.csv` should then show no changes.
5. Copy `ml/models/` too, or retrain.

| Dataset | Content | Licence |
|---|---|---|
| [SkinDisNet](https://data.mendeley.com/datasets/yj3md44hxg/2) | 1,710 smartphone photos, 416 patients, Bangladesh: eczema, scabies, ringworm, dermatitis. Also ships augmented copies: do not use them | CC BY-NC 4.0 |
| [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) | 2,298 smartphone photos, 1,373 patients, Brazil: moles, keratoses, skin cancers (cancers biopsy-proven) | CC BY 4.0 |
| [DermNet](https://www.kaggle.com/datasets/shubhamgoel27/dermnet) | 19,559 clinical photos, 23 mixed folders, no patient IDs | CC BY-NC-ND 4.0 |

### Classes

Acne, Eczema / Dermatitis, Psoriasis, Ringworm, Nail Fungus, Scabies, Warts, Hives, Herpes (cold sore / shingles), Mole, Benign Keratosis, Actinic Keratosis, Possible Skin Cancer.

- "Possible Skin Cancer" merges melanoma, basal cell and squamous cell carcinoma. For screening, "see a doctor" matters more than the exact type.
- Dropped: Dermatofibroma and Vascular Lesions (rare), Impetigo and Vitiligo (only 70 and 51 distinct photos in DermNet).

### Pitfalls already found

- **DermNet's own split leaks.** 541 images are in both `train` and `test`, and 476 appear under more than one label. Ignore its split, remove duplicates, make our own.
- **Same patient in two splits (fixed).** DermNet has no patient IDs. The first split only grouped near-identical photos, so the same patients were in train and val: 79.3% val top-1, but 92.5% for DermNet photos with a near-twin in train and roughly 52-73% for those without. `build_dataset.py` now clusters similar photos and drops remaining look-alikes. Do not quote the 79.3% as a result.
- **Other giveaway looks.** SkinDisNet has white cut-out backgrounds; PAD-UFES-20 has pen circles around some lesions; DermNet often has black backgrounds. Training augmentation mixes these across datasets, and `evaluate.py` checks whether a watermark or background changes the answer.
- **DermNet watermark.** Photos carry "©Dermnet.com" across the middle. The model can learn the watermark (the source) instead of the disease. Counter it with augmentation applied to all sources, for example random text overlays. Do not strip watermarks from the images.
- **Single-source classes.** Acne, Psoriasis, Nail Fungus, Warts, Hives and Herpes exist only in DermNet, so performance on ordinary phone photos is untested. Google's SCIN could be an outside test set for some. Ask the user before downloading it.
- **v1 data is gone.** The original training images are not available, and v1 trained on most of them, so v1 cannot be fairly tested on its own data.

## Evaluation rules

- Split by patient where IDs exist. Group near-duplicates in DermNet. Fix and save the seed. Choose models and thresholds on validation only; use the test set once at the end.
- Report top-1 and top-3 accuracy, per-class precision/recall/F1, a confusion matrix, skin cancer recall, and every metric **per dataset** as well as overall.
- Report results honestly, including weak classes and GAN results that do not help.

### v2 baseline, validation (2026-12-15)

EfficientNetB1, 240 px, 17 epochs, best epoch by val macro-F1. 1,401 val photos.

| | Top-1 | Top-3 |
|---|---|---|
| All | 66.0% (95% CI 61-71) | 90.3% |
| DermNet | 59.5% | 85.9% |
| PAD-UFES-20 | 78.4% | 97.6% |
| SkinDisNet | 73.4% | 97.1% |
| All, averaged over 5 flipped/rotated/cropped views | 67.5% | 91.5% |

- Skin cancer: 71% recall as top prediction. With the cancer warning threshold (set on val for 90% recall): 90% recall, 16% false alarms.
- Weakest: Warts 26% recall (confused with Herpes and Acne), Herpes 49%, Acne precision 33%, SkinDisNet Ringworm 41%.
- Shortcut checks: adding a watermark changes 6% of answers, filling white backgrounds 4%, with accuracy almost unchanged. Guessing only from the dataset would give 32%.
- These are val numbers, which also picked the epoch and threshold, so they are slightly optimistic. The test set has not been used.

**Run 2 (tried 2026-12-15, not kept):** mixup, frozen stem and blocks 1-3, dropout 0.5, AdamW weight decay 0.05, 24 epochs. Val top-1 65.5%, top-3 90.1%, macro-F1 61.4%: level with run 1. Less overfitting (91% train), but worse on PAD-UFES-20 (76.0%), Herpes and Moles. Averaging run 1 and run 2 added 0.1 points and would double memory. Its files are in `ml/models/run2_mixup` and `ml/results/run2_mixup` (not in git). The limit now looks like the data (few photos for some classes, very varied DermNet photos), not training settings.

First trial, a rough guide only (DermNet, v1 features + logistic regression, 5-fold): top-1 63%, top-3 89%. Skin cancer recall was 57%, so tune the final threshold to miss fewer cancers. Eczema, Psoriasis and Ringworm are confused most. The v1 features may have seen some of these photos.

## Chapter 9 features

| Unit | Feature |
|---|---|
| CNN | Fine-tuned EfficientNetB1, with Grad-CAM from layer `top_activation` (7x7x1280); kernels and feature maps in the notebook |
| AutoEncoder | Photo guard: 1280-512-64-512-1280 on pooled features, MSE loss, threshold at the 99th percentile of validation error. Reject non-skin, blurry or dark photos with "retake". Report AUROC and false-reject rate |
| GAN (stretch) | DCGAN for a rare class, with before/after recall. Training split only |

- Top-1 below about 0.4 returns "uncertain".

### Grad-CAM results (val, 2026-12-15)

- Layer `top_activation` is 8 x 8 x 1280 at 240 px input (not 7 x 7: that was v1 at 224 px).
- Because the head is pooling + one dense layer, Grad-CAM equals CAM. Checked: largest difference 5e-7.
- Faithfulness (150 val photos): blurring the hottest 20% of the photo drops the predicted class by 39 points on average, a random 20% by 10, the coldest 20% by 0.3.
- Example grid (`ml/results/gradcam_examples.jpg`, one correct and one wrong photo per class): heat is mostly on the lesion. In wrong answers it often shows why, for example a Herpes photo whose heat is on the neck and jacket. It does not follow the DermNet watermark. On PAD-UFES-20 photos, check whether heat follows pen marks.
- Run it batched: one photo at a time took about 40 minutes for the checks, batched 25 seconds.
- **Never commit images made from dataset photos** (DermNet is CC BY-NC-ND, and these are patients). For README screenshots, use the app on a photo the user owns or has rights to.

### Photo guard results (val, 2026-12-15)

Checks run in order: brightness and sharpness, then the AutoEncoder (threshold at the 97th percentile, not the planned 99th, which caught too little), then low confidence.

| Photos | Retake | Uncertain | AutoEncoder alone | AE AUROC |
|---|---|---|---|---|
| Val skin (should pass) | 4.8% | 9.7% | 3.0% | |
| Blurred skin | 100% | 0% | 54% | 0.955 |
| Very dark skin | 100% | 0% | 24% | 0.913 |
| Over-exposed skin | 92% | 3% | 34% | 0.891 |
| Blank images | 100% | 0% | 60% | 0.949 |
| Noise and gradients | 100% | 0% | 67% | 0.968 |
| Everyday photos (10 scikit-image samples) | 90% | 10% | 90% | 0.990 |
| Everyday photos (Imagenette, 50 per category) | 88.8% | 10.2% | 88.2% | 0.987 |

- The AutoEncoder alone misses most dark and blurry photos, because brightness and blur augmentation taught the classifier's features to ignore lighting and focus. That is why the simple quality checks come first; the AutoEncoder is what catches non-skin photos.
- Only 5 of the 500 Imagenette photos got a diagnosis. They are not skin at all, so this is the clearest guard result for the demo.
- Of the "uncertain" val photos, 63% were indeed misclassified. Accuracy on photos passed as ok: 69.8% (66.0% on all).
- The blurred, dark and over-exposed tests are made from val photos and are extreme. Mildly dark or soft photos will not all be caught.
- `ml/DermaAI_Chapter9.ipynb` will walk through every unit with outputs. It is what gets presented.

## Backend constraints

### v2 backend, local test (2026-12-15)

- Matches the ML scripts on all 1,401 val photos: same class, same retake / uncertain / ok answer, probabilities within 0.00001.
- About 1.1 s per photo on the laptop CPU. Heatmap 10-30 KB as a JPEG data URL.
- Memory on Windows: 536 MB after start, 618 MB after 25 requests. v1 used about 630 MB on Windows for a plain prediction, so v2 with guard and heatmap is about the same. Still measure on Render (Linux) before relying on it.
- Not yet tested with TensorFlow 2.20 / Keras 3.13 (Render's pins). The server rebuilds EfficientNetB1 in code and loads weights only, which avoids most version problems.
- **Pitfall found:** `EfficientNetB1(weights=None)` leaves out the last colour-scaling layer (`rescaling_1`) that the ImageNet build has. The weights load without error but 20% of answers change. `predictor.py` applies that scaling to the pixels (`pixel_mean`, `channel_scale` in `config.json`).
- `ml/models/guard.keras` (saved before the fix in `photo_guard.py`) cannot be loaded with `load_model`, because its Lambda layer had no output shape. Rebuild the guard with `build_autoencoder()` and use `load_weights`, as `export_backend.py` does.

- **Memory:** Render free tier has 512 MB. On Windows, a plain v1 prediction used about 630 MB and Grad-CAM through the full model about 800 MB. Compute Grad-CAM gradients through the layers after `top_activation` only, which adds almost nothing. Measure on Linux before deploying.
- **API:** keeps the v1 fields `disease`, `confidence`, `alternatives`, `disclaimer` and adds `status` (ok / uncertain / retake), `reason`, `message`, `top3`, `cancer_warning`, `heatmap` (data URL, null on retake) and `guard_score` (above 1 = not skin). On retake, `disease` is "Please retake the photo" and `confidence` 0, so the old frontend still shows something sensible. Frontend and backend deploy separately, so renaming fields can break the live site.
- **Versions:** Render pins TensorFlow 2.20 and Keras 3.13; the first dev laptop has 2.22 and 3.15. Check that a newly saved model loads with the pinned versions.
- Class names in the backend must match `ml/classes.py` in the same order.

## Working with the user

- Explain in simple, plain language.
- The user commits and pushes; give the commands instead of running them. Work on `main`; the user does not want branches. Render and Vercel may deploy automatically on every push, so only hand over backend or frontend changes for pushing once they work together locally.
- Never add AI attribution to this repo: no `Co-Authored-By` lines or "Generated with" text in commits, pull requests, code, the notebook or the README.
- Ask before downloading anything new.

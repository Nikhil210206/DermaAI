"""Evaluate the v2 classifier.

    python ml/evaluate.py val     # use while developing; also sets the thresholds
    python ml/evaluate.py test    # use once, for the final numbers

`val` writes ml/results/calibration.json (confidence temperature and skin cancer threshold).
`test` only reads it, so nothing is tuned on the test photos.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize_scalar
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, log_loss,
                             top_k_accuracy_score)

from classes import CLASSES
from train_classifier import MODELS, SIZE, load_split

RESULTS = Path(__file__).resolve().parent / "results"
CANCER = CLASSES.index("Possible Skin Cancer")
TARGET_CANCER_RECALL = 0.90


def predict(model, images):
    out = []
    for i in range(0, len(images), 64):
        batch = tf.image.resize(images[i:i + 64].astype("float32"), (SIZE, SIZE))
        out.append(model(batch, training=False).numpy())
    return np.concatenate(out)


def apply_temperature(prob, t):
    logit = np.log(np.clip(prob, 1e-8, 1)) / t
    e = np.exp(logit - logit.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def calibrate(prob, y):
    t = minimize_scalar(lambda t: log_loss(y, apply_temperature(prob, t), labels=range(len(CLASSES))),
                        bounds=(0.2, 5), method="bounded").x
    cancer_scores = np.sort(apply_temperature(prob, t)[y == CANCER, CANCER])
    threshold = cancer_scores[int(len(cancer_scores) * (1 - TARGET_CANCER_RECALL))]
    return {"temperature": float(t), "cancer_threshold": float(threshold)}


def cancer_metrics(flag, y):
    true = y == CANCER
    return {"recall": float(flag[true].mean()), "false_alarm_rate": float(flag[~true].mean()),
            "precision": float(true[flag].mean()) if flag.any() else None}


def group_interval(correct, groups, n=2000):
    """95% interval, resampling patients rather than photos."""
    rng = np.random.default_rng(0)
    _, g = np.unique(groups, return_inverse=True)
    hit, size = np.bincount(g, correct), np.bincount(g)
    pick = rng.integers(0, len(size), (n, len(size)))
    return [float(v) for v in np.percentile(hit[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])]


def add_watermark(images):
    """A DermNet-like stamp, to check whether a watermark alone changes the answer."""
    s = images.shape[1]
    im = Image.new("RGBA", (s, s))
    ImageDraw.Draw(im).text((s / 2, s / 2), "©Dermnet.com", anchor="mm",
                            font=ImageFont.load_default(size=24), fill=(170, 170, 170, 130))
    o = np.asarray(im).astype("float32")
    a = o[..., 3:] / 255
    return (images * (1 - a) + o[..., :3] * a).astype("uint8")


def fill_white(images):
    """Replace cut-out white backgrounds with a plain dark grey."""
    return np.where(images.min(-1, keepdims=True) >= 248, np.uint8(70), images)


def main(split):
    model = tf.keras.models.load_model(MODELS / "classifier.keras", compile=False)
    x, y, df = load_split(split)
    raw = predict(model, x)

    RESULTS.mkdir(exist_ok=True)
    calibration_file = RESULTS / "calibration.json"
    if split == "val":
        calibration_file.write_text(json.dumps(calibrate(raw, y), indent=2) + "\n")
    cal = json.loads(calibration_file.read_text())
    prob = apply_temperature(raw, cal["temperature"])
    pred = prob.argmax(1)
    correct = pred == y

    # How far could a model get by only recognising which dataset a photo came from?
    _, y_train, df_train = load_split("train")
    usual = {s: np.bincount(y_train[df_train.source == s]).argmax() for s in df_train.source.unique()}
    source_only = float((df.source.map(usual).to_numpy() == y).mean())

    out = {
        "split": split, "photos": len(y),
        "top1": float(correct.mean()), "top1_95ci": group_interval(correct, df.group),
        "top3": float(top_k_accuracy_score(y, prob, k=3, labels=range(len(CLASSES)))),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "dataset_guess_only_top1": source_only,
        "calibration": cal,
        "skin_cancer": {"top_prediction": cancer_metrics(pred == CANCER, y),
                        "warning_threshold": cancer_metrics(prob[:, CANCER] >= cal["cancer_threshold"], y)},
        "per_source": {}, "shortcut_checks": {},
    }
    for s in sorted(df.source.unique()):
        m = (df.source == s).to_numpy()
        row = {"photos": int(m.sum()), "top1": float(correct[m].mean()),
               "top3": float(top_k_accuracy_score(y[m], prob[m], k=3, labels=range(len(CLASSES)))),
               "recall": {CLASSES[c]: float(correct[m & (y == c)].mean()) for c in np.unique(y[m])}}
        if (y[m] == CANCER).any():
            row["skin_cancer_warning"] = cancer_metrics(prob[m, CANCER] >= cal["cancer_threshold"], y[m])
        out["per_source"][s] = row

    for name, m, change in [("watermark_added", df.source != "dermnet", add_watermark),
                            ("white_background_filled", df.source == "skindisnet", fill_white)]:
        m = m.to_numpy()
        new = predict(model, change(x[m])).argmax(1)
        out["shortcut_checks"][name] = {"same_answer": float((new == pred[m]).mean()),
                                        "top1_before": float(correct[m].mean()),
                                        "top1_after": float((new == y[m]).mean())}

    out["per_class"] = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    out["confusion_matrix"] = confusion_matrix(y, pred).tolist()
    (RESULTS / f"{split}.json").write_text(json.dumps(out, indent=2) + "\n")

    print(json.dumps({k: v for k, v in out.items() if k not in ("per_class", "confusion_matrix")}, indent=1))
    print(classification_report(y, pred, target_names=CLASSES, digits=2, zero_division=0))
    cm = np.array(out["confusion_matrix"])
    np.fill_diagonal(cm, 0)
    for k in np.argsort(cm.ravel())[::-1][:8]:
        a, b = divmod(k, len(CLASSES))
        print(f"{CLASSES[a]} -> {CLASSES[b]}: {cm[a, b]}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("val", "test"):
        raise SystemExit(__doc__)
    main(sys.argv[1])

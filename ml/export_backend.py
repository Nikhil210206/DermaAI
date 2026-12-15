"""Copy the trained models into backend/model/ in a form the server can load safely.

    python ml/export_backend.py

Writes:
  backend/model/efficientnet.weights.h5  convolution part of the classifier (weights only)
  backend/model/heads.npz                class layer + AutoEncoder guard, as plain arrays
  backend/model/config.json              classes, temperature, cancer and guard thresholds

Why weights only: a whole saved .keras model can fail to load when the server's Keras version
differs (Render pins 3.13). The server rebuilds EfficientNetB1 in code and loads the numbers.

Then it loads them back through backend/predictor.py and checks, on val photos, that the
server gives the same probabilities, guard errors, retake/uncertain/ok answers and heatmaps
as the ML scripts.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

from classes import CLASSES
from evaluate import RESULTS, apply_temperature
from gradcam import GradCAM
from photo_guard import FEATURES, assess, build_autoencoder
from train_classifier import MODELS, SIZE, load_split

OUT = Path(__file__).resolve().parents[1] / "backend" / "model"
sys.path.insert(0, str(OUT.parent))
from predictor import Predictor  # noqa: E402


def export():
    OUT.mkdir(exist_ok=True)
    clf = tf.keras.models.load_model(MODELS / "classifier.keras", compile=False)
    conv = tf.keras.Model(clf.input, clf.get_layer("top_activation").output)
    conv.save_weights(OUT / "efficientnet.weights.h5")

    # Rebuild the guard in code and load its trained numbers (no code is loaded from the file).
    _, guard, _ = build_autoencoder(np.load(FEATURES)["train"])
    guard.load_weights(MODELS / "guard.keras")
    norm = guard.get_layer("standardise")
    dense = [l for l in guard.layers if isinstance(l, tf.keras.layers.Dense)]
    assert [d.units for d in dense] == [512, 64, 512, 1280], [d.units for d in dense]
    arrays = {"kernel": clf.get_layer("predictions").kernel.numpy(),
              "bias": clf.get_layer("predictions").bias.numpy(),
              "guard_mean": np.asarray(norm.mean).reshape(-1),
              "guard_std": np.maximum(np.sqrt(np.asarray(norm.variance).reshape(-1)),
                                      tf.keras.backend.epsilon())}
    for i, d in enumerate(dense):
        arrays[f"guard_w{i}"], arrays[f"guard_b{i}"] = d.kernel.numpy(), d.bias.numpy()
    np.savez(OUT / "heads.npz", **{k: v.astype("float32") for k, v in arrays.items()})

    cal = json.loads((RESULTS / "calibration.json").read_text())
    g = json.loads((RESULTS / "guard.json").read_text())["config"]
    config = {
        "model": "DermaAI v2: EfficientNetB1 fine-tuned (run 1, 2026-12-15)",
        "classes": CLASSES,
        "photo_size": g["image_size"],
        "model_input_size": SIZE,
        # EfficientNet's own colour normalisation (see Predictor.conv_maps)
        "pixel_mean": np.asarray(clf.get_layer("normalization").mean).reshape(-1).tolist(),
        "channel_scale": np.asarray(clf.get_layer("rescaling_1").scale).reshape(-1).tolist(),
        "temperature": cal["temperature"],
        "cancer_threshold": cal["cancer_threshold"],
        "guard": {k: g[k] for k in ("too_dark", "too_bright", "blurry", "guard_threshold", "low_confidence")},
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return clf, guard


def check(clf, guard):
    p = Predictor(OUT)
    x, _, _ = load_split("val")
    maps = np.concatenate([p.conv_maps(x[i:i + 64]) for i in range(0, len(x), 64)])
    probs, error = p.heads(maps)

    ref_raw = np.concatenate([clf(tf.image.resize(x[i:i + 64].astype("float32"), (SIZE, SIZE)),
                                  training=False).numpy() for i in range(0, len(x), 64)])
    ref_probs = apply_temperature(ref_raw, p.cfg["temperature"])
    ref_error = guard.predict(maps.mean(axis=(1, 2)), verbose=0)
    cfg = dict(p.cfg["guard"])
    ref_status = [s for s, _ in assess(x, ref_error, ref_raw, cfg)]
    status = [p.status(x[i], error[i], probs[i])[0] for i in range(len(x))]

    gc = GradCAM(clf)
    some = np.arange(0, len(x), 10)
    ref_cams, classes, _ = gc.batch(x[some])
    cams = np.stack([p.cam(maps[i], c) for i, c in zip(some, classes)])

    report = {
        "photos": len(x),
        "max_probability_difference": float(np.abs(probs - ref_probs).max()),
        "same_top_class": float((probs.argmax(1) == ref_probs.argmax(1)).mean()),
        "max_guard_error_difference": float(np.abs(error - ref_error).max()),
        "same_status": float(np.mean(np.array(status) == np.array(ref_status))),
        "status_shares": {s: float(np.mean(np.array(status) == s)) for s in ("ok", "uncertain", "retake")},
        "max_heatmap_difference": float(np.abs(cams - ref_cams).max()),
    }
    print(json.dumps(report, indent=1))
    assert report["same_top_class"] == 1.0 and report["max_probability_difference"] < 1e-3
    assert report["same_status"] > 0.998 and report["max_heatmap_difference"] < 1e-3
    print("backend matches the ML scripts")


if __name__ == "__main__":
    check(*export())
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:28}{f.stat().st_size / 1e6:8.1f} MB")

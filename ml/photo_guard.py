"""Chapter 9, unit 3.1: AutoEncoder photo guard.

    python ml/photo_guard.py            # extract features, train, set threshold, evaluate on val

The classifier turns every photo into 1,280 numbers (its "features" layer). An AutoEncoder,
trained on skin photos only, squeezes those to 64 numbers and rebuilds them. A photo it
rebuilds badly does not look like the skin photos it learnt from, so the app asks the user to
retake it instead of giving a diagnosis.

A photo goes through three checks, in order:
  1. quality   too dark, too bright or blurry -> "retake" with the reason
  2. guard     AutoEncoder rebuild error too high (does not look like skin) -> "retake"
  3. confident top probability below 0.55 -> "uncertain": show the top 3, not one answer
Why step 1: the classifier was trained with brightness and blur augmentation, so its features
deliberately ignore lighting and focus. The AutoEncoder sees those features, so on its own it
misses most dark and blurry photos. It is what catches photos that are not skin at all.

Every threshold comes from the val skin photos; no non-skin photos are needed to set them.
Writes ml/models/guard.keras and ml/results/guard.json (thresholds and test results).
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from PIL import Image, ImageFilter
from scipy import ndimage
from sklearn.metrics import roc_auc_score

from evaluate import RESULTS
from train_classifier import MODELS, SIZE, SEED, load_split

FEATURES = MODELS / "features.npz"
EPOCHS = 50
PERCENTILE = 97          # AutoEncoder: about 3 in 100 good skin photos are rejected
LOW_CONFIDENCE = 0.55    # raised from 0.4 on 2026-12-15 (chosen on val): fewer confident wrong answers
QUALITY_PERCENTILES = {"too_dark": 0.5, "too_bright": 99.5, "blurry": 1}


def feature_model():
    clf = tf.keras.models.load_model(MODELS / "classifier.keras", compile=False)
    return tf.keras.Model(clf.input, [clf.get_layer("features").output, clf.output])


def features(model, images):
    feats, probs = [], []
    for i in range(0, len(images), 64):
        batch = tf.image.resize(np.asarray(images[i:i + 64], "float32"), (SIZE, SIZE))
        f, p = model(batch, training=False)
        feats.append(f.numpy())
        probs.append(p.numpy())
    return np.concatenate(feats), np.concatenate(probs)


def image_quality(images):
    """Mean brightness (0-255) and sharpness (Laplacian variance at half size) per photo."""
    gray = np.asarray(images, "float32").mean(-1)
    brightness = gray.mean((1, 2))
    sharpness = np.array([ndimage.laplace(ndimage.zoom(g, 0.5, order=1)).var() for g in gray])
    return brightness, sharpness


def assess(images, guard_error, probs, cfg):
    """Return 'ok', 'uncertain' or 'retake' and a reason, per photo (the backend's rule)."""
    brightness, sharpness = image_quality(images)
    out = []
    for b, s, e, p in zip(brightness, sharpness, guard_error, probs):
        if b < cfg["too_dark"]:
            out.append(("retake", "too dark"))
        elif b > cfg["too_bright"]:
            out.append(("retake", "too bright"))
        elif s < cfg["blurry"]:
            out.append(("retake", "blurry"))
        elif e > cfg["guard_threshold"]:
            out.append(("retake", "does not look like a skin photo"))
        elif p.max() < cfg["low_confidence"]:
            out.append(("uncertain", "low confidence"))
        else:
            out.append(("ok", ""))
    return out


def build_autoencoder(train_features):
    norm = tf.keras.layers.Normalization(name="standardise")
    norm.adapt(train_features)
    inp = tf.keras.Input((train_features.shape[1],))
    z = norm(inp)
    h = tf.keras.layers.Dense(512, activation="relu")(z)
    code = tf.keras.layers.Dense(64, activation="relu", name="bottleneck")(h)
    h = tf.keras.layers.Dense(512, activation="relu")(code)
    out = tf.keras.layers.Dense(train_features.shape[1], name="rebuilt")(h)
    # The rebuild is compared with the standardised input, so every feature counts equally.
    error = tf.keras.layers.Lambda(lambda t: tf.reduce_mean(tf.square(t[0] - t[1]), axis=1),
                                   output_shape=lambda shapes: shapes[0][:1], name="error")([out, z])
    trainer = tf.keras.Model(inp, out)
    return trainer, tf.keras.Model(inp, error, name="photo_guard"), norm


# ---------- photos the guard should reject ----------

def _pil(images, fn):
    return np.stack([np.asarray(fn(Image.fromarray(x))) for x in images])


def blurred(images, radius=8):
    return _pil(images, lambda im: im.filter(ImageFilter.GaussianBlur(radius)))


def dark(images, factor=0.12):
    return (images * factor).astype("uint8")


def overexposed(images, factor=3.5):
    return np.clip(images.astype("float32") * factor, 0, 255).astype("uint8")


def synthetic(n, size, rng):
    """Blank colours, noise and gradients: obviously not a photo of skin."""
    out = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            x = np.ones((size, size, 3)) * rng.uniform(0, 255, 3)
        elif kind == 1:
            x = rng.uniform(0, 255, (size, size, 3))
        else:
            ramp = np.linspace(0, 1, size)[:, None, None]
            x = ramp * rng.uniform(0, 255, 3) + (1 - ramp) * rng.uniform(0, 255, 3)
            x = np.broadcast_to(x, (size, size, 3))
        out.append(x.astype("uint8"))
    return np.stack(out)


def sample_photos(size):
    """Everyday photos that ship with scikit-image (cat, coffee, rocket, ...)."""
    from skimage import data
    names = ["chelsea", "coffee", "rocket", "astronaut", "hubble_deep_field", "immunohistochemistry",
             "motorcycle_left", "retina", "colorwheel", "logo", "cat"]
    out = []
    for name in names:
        try:
            x = getattr(data, name)()
        except Exception:
            continue
        x = np.asarray(Image.fromarray(x[..., :3] if x.ndim == 3 else np.stack([x] * 3, -1)).convert("RGB")
                       .resize((size, size)))
        out.append(x)
    return np.stack(out)


def imagenette_photos(size, per_class=50):
    """50 photos from each of Imagenette's 10 categories (its val folder): 500 non-skin photos."""
    root = Path(__file__).resolve().parent / "data/imagenette/imagenette2-160/val"
    if not root.exists():
        print("Imagenette not found, skipping. Get it with: python ml/download_data.py imagenette")
        return None
    rng = np.random.default_rng(SEED)
    out = []
    for folder in sorted(root.iterdir()):
        files = sorted(folder.glob("*.JPEG"))
        for f in rng.choice(files, per_class, replace=False):
            out.append(np.asarray(Image.open(f).convert("RGB").resize((size, size), Image.BILINEAR)))
    return np.stack(out)


def main():
    model = feature_model()
    if FEATURES.exists():
        cache = np.load(FEATURES)
        f_train, f_val, p_val = cache["train"], cache["val"], cache["val_probs"]
    else:
        print("extracting features (a few minutes)...", flush=True)
        f_train, _ = features(model, load_split("train")[0])
        f_val, p_val = features(model, load_split("val")[0])
        np.savez(FEATURES, train=f_train, val=f_val, val_probs=p_val)

    tf.keras.utils.set_random_seed(SEED)
    trainer, guard, norm = build_autoencoder(f_train)
    trainer.compile(tf.keras.optimizers.Adam(1e-3), loss="mse")
    target_train, target_val = norm(f_train).numpy(), norm(f_val).numpy()
    history = trainer.fit(f_train, target_train, epochs=EPOCHS, batch_size=128,
                          validation_data=(f_val, target_val), verbose=0)
    err_val = guard.predict(f_val, verbose=0)
    x_val, y_val, _ = load_split("val")
    brightness, sharpness = image_quality(x_val)
    cfg = {"guard_threshold": float(np.percentile(err_val, PERCENTILE)),
           "too_dark": float(np.percentile(brightness, QUALITY_PERCENTILES["too_dark"])),
           "too_bright": float(np.percentile(brightness, QUALITY_PERCENTILES["too_bright"])),
           "blurry": float(np.percentile(sharpness, QUALITY_PERCENTILES["blurry"])),
           "low_confidence": LOW_CONFIDENCE, "image_size": int(x_val.shape[1])}
    guard.save(MODELS / "guard.keras")
    print(f"AutoEncoder loss: train {history.history['loss'][-1]:.3f}, val {history.history['val_loss'][-1]:.3f}")
    print("thresholds:", {k: round(v, 3) for k, v in cfg.items()})

    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(x_val), 300, replace=False)
    shapes = synthetic(150, x_val.shape[1], rng)
    tests = {
        "blurred skin photos": blurred(x_val[pick]),
        "very dark skin photos": dark(x_val[pick]),
        "over-exposed skin photos": overexposed(x_val[pick]),
        "blank images": shapes[0::3],
        "noise and gradient images": np.concatenate([shapes[1::3], shapes[2::3]]),
        "everyday photos (scikit-image samples)": sample_photos(x_val.shape[1]),
        "everyday photos (Imagenette, 500)": imagenette_photos(x_val.shape[1]),
    }
    tests = {k: v for k, v in tests.items() if v is not None}

    def summary(imgs, err, probs):
        decisions = assess(imgs, err, probs, cfg)
        status = np.array([d[0] for d in decisions])
        reasons = {}
        for st, why in decisions:
            if st != "ok":
                reasons[why] = reasons.get(why, 0) + 1
        return {"photos": len(imgs), "retake": float((status == "retake").mean()),
                "uncertain": float((status == "uncertain").mean()),
                "autoencoder_alone": float((err > cfg["guard_threshold"]).mean()), "reasons": reasons}

    val = summary(x_val, err_val, p_val)
    ok = np.array([d[0] == "ok" for d in assess(x_val, err_val, p_val, cfg)])
    val["accuracy_when_ok"] = float((p_val.argmax(1) == y_val)[ok].mean())
    val["accuracy_all"] = float((p_val.argmax(1) == y_val).mean())
    report = {"config": cfg, "val_skin_photos": val, "tests": {}}
    print(f"\n{'photos':42}{'n':>5}{'retake':>8}{'uncertain':>10}{'AE only':>9}{'AE AUROC':>10}")
    print(f"{'val skin photos (should pass)':42}{len(x_val):5}{val['retake']:8.1%}{val['uncertain']:10.1%}"
          f"{val['autoencoder_alone']:9.1%}")
    for name, imgs in tests.items():
        f, p = features(model, imgs)
        err = guard.predict(f, verbose=0)
        row = summary(imgs, err, p)
        row["autoencoder_auroc"] = float(roc_auc_score(np.r_[np.zeros(len(err_val)), np.ones(len(err))],
                                                       np.r_[err_val, err]))
        report["tests"][name] = row
        print(f"{name:42}{len(imgs):5}{row['retake']:8.1%}{row['uncertain']:10.1%}"
              f"{row['autoencoder_alone']:9.1%}{row['autoencoder_auroc']:10.3f}")
    print(f"\nval accuracy: all photos {val['accuracy_all']:.1%}, photos passed as ok {val['accuracy_when_ok']:.1%}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "guard.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

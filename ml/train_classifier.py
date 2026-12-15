"""Fine-tune EfficientNetB1 on the v2 dataset (run build_dataset.py first).

    python ml/train_classifier.py                 # full training
    python ml/train_classifier.py --speed-test    # time a few steps

The best epoch by validation macro-F1 is saved to ml/models/classifier.keras.
The test split is never touched here; see evaluate.py.

Each dataset has its own look (DermNet: watermark and black backgrounds, SkinDisNet: white
backgrounds, PAD-UFES-20: pen circles). Augmentation spreads those marks over every dataset
so the model cannot use them to guess the disease.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import f1_score

from classes import CLASSES

ML = Path(__file__).resolve().parent
MODELS = ML / "models"
SIZE = 240
BATCH = 32
SEED = 42
HEAD_EPOCHS = 3
FINE_EPOCHS = 14
LABEL_SMOOTHING = 0.1


def load_split(split):
    df = pd.read_csv(ML / "splits.csv")
    images = np.load(ML / "data/cache/images.npy", mmap_mode="r")
    if len(images) != len(df):
        raise SystemExit("Image cache does not match splits.csv. Run: python ml/build_dataset.py")
    idx = np.flatnonzero(df.split == split)
    part = df.iloc[idx].reset_index(drop=True)
    return np.asarray(images[idx]), part.label.map(CLASSES.index).to_numpy(), part


def make_overlays(size, n=256):
    """Random text stamps and pen circles as RGBA images."""
    rng = np.random.default_rng(SEED)
    letters = list("abcdefghijklmnopqrstuvwxyz.©ABCDEFGHIJ ")
    text, pen = [], []
    for _ in range(n):
        im = Image.new("RGBA", (size, size))
        word = "".join(rng.choice(letters, rng.integers(6, 15)))
        grey = int(rng.integers(110, 256))
        ImageDraw.Draw(im).text(
            (size * rng.uniform(0.3, 0.7), size * rng.uniform(0.35, 0.65)), word, anchor="mm",
            font=ImageFont.load_default(size=int(rng.integers(14, 36))),
            fill=(grey, grey, grey, int(rng.integers(60, 170))))
        text.append(np.asarray(im))

        im = Image.new("RGBA", (size, size))
        cx, cy = size * rng.uniform(0.35, 0.65, 2)
        rx, ry = size * rng.uniform(0.12, 0.38, 2)
        start = int(rng.integers(0, 360))
        ImageDraw.Draw(im).arc((cx - rx, cy - ry, cx + rx, cy + ry), start, start + int(rng.integers(150, 360)),
                               fill=(int(rng.integers(20, 90)), int(rng.integers(20, 70)),
                                     int(rng.integers(80, 170)), int(rng.integers(140, 230))),
                               width=int(rng.integers(2, 6)))
        pen.append(np.asarray(im))
    return np.stack(text), np.stack(pen)


def build_augment(size):
    text, pen = (tf.constant(o) for o in make_overlays(size))

    def chance(p):
        return tf.random.uniform([]) < p

    def stamp(x, bank):
        o = tf.cast(bank[tf.random.uniform([], 0, tf.shape(bank)[0], tf.int32)], tf.float32)
        alpha = o[..., 3:] / 255.0
        return x * (1 - alpha) + o[..., :3] * alpha

    def swap_background(x, mask):
        colour = tf.random.uniform([1, 1, 3], 0, 255)
        return tf.where(mask, colour + tf.random.normal(tf.shape(x), 0, 6), x)

    def augment(x, y):
        x = tf.cast(x, tf.float32)
        if chance(0.6):
            x = swap_background(x, tf.reduce_min(x, -1, keepdims=True) >= 248)
        if chance(0.4):
            x = swap_background(x, tf.reduce_max(x, -1, keepdims=True) <= 14)
        if chance(0.5):
            x = stamp(x, text)
        if chance(0.15):
            x = stamp(x, pen)
        # random crop with changing zoom and aspect ratio
        area = tf.random.uniform([], 0.55, 1.0)
        ratio = tf.exp(tf.random.uniform([], -0.25, 0.25))
        full = tf.cast(size, tf.float32)
        h = tf.cast(tf.clip_by_value(full * tf.sqrt(area / ratio), 64, full), tf.int32)
        w = tf.cast(tf.clip_by_value(full * tf.sqrt(area * ratio), 64, full), tf.int32)
        x = tf.image.resize(tf.image.random_crop(x, [h, w, 3]), (SIZE, SIZE))
        x = tf.image.rot90(x, tf.random.uniform([], 0, 4, tf.int32))
        x = tf.image.random_flip_left_right(x)
        # phone cameras: light, colour and focus vary
        x = tf.image.random_brightness(x, 35)
        x = tf.image.random_contrast(x, 0.75, 1.3)
        x = x * tf.random.uniform([1, 1, 3], 0.88, 1.12)
        if chance(0.2):
            small = tf.random.uniform([], 90, 180, tf.int32)
            x = tf.image.resize(tf.image.resize(x, (small, small)), (SIZE, SIZE))
        return tf.clip_by_value(tf.ensure_shape(x, (SIZE, SIZE, 3)), 0, 255), y

    return augment


def resize_only(x, y):
    return tf.image.resize(tf.cast(x, tf.float32), (SIZE, SIZE)), y


def build_model():
    base = tf.keras.applications.EfficientNetB1(include_top=False, weights="imagenet",
                                                input_shape=(SIZE, SIZE, 3))
    x = tf.keras.layers.GlobalAveragePooling2D(name="features")(base.output)
    x = tf.keras.layers.Dropout(0.4, name="dropout")(x)
    out = tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="predictions")(x)
    return tf.keras.Model(base.input, out, name="dermaai_v2"), base


class SaveBest(tf.keras.callbacks.Callback):
    """Keep the epoch with the best validation macro-F1."""

    def __init__(self, val_ds, y_val, path):
        super().__init__()
        self.val_ds, self.y_val, self.path, self.best, self.rows = val_ds, y_val, path, 0.0, []

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.val_ds, verbose=0).argmax(1)
        f1 = f1_score(self.y_val, pred, average="macro")
        acc = float((pred == self.y_val).mean())
        self.rows.append({"train_loss": logs["loss"], "train_acc": logs["accuracy"],
                          "val_acc": acc, "val_macro_f1": f1})
        pd.DataFrame(self.rows).to_csv(self.path.with_name("history.csv"), index_label="epoch")
        saved = f1 > self.best
        if saved:
            self.best = f1
            self.model.save(self.path)
        print(f"[{time.strftime('%H:%M')}] epoch {len(self.rows)}: train {logs['accuracy']:.3f} | "
              f"val acc {acc:.3f} | val macro-F1 {f1:.3f}{'  saved' if saved else ''}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed-test", action="store_true")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)

    x, y, _ = load_split("train")
    xv, yv, _ = load_split("val")
    onehot = np.eye(len(CLASSES), dtype="float32")
    train_ds = (tf.data.Dataset.from_tensor_slices(np.arange(len(x)))
                .shuffle(len(x), seed=SEED)
                .map(lambda i: (tf.ensure_shape(tf.numpy_function(lambda j: x[j], [i], tf.uint8), x.shape[1:]),
                                tf.gather(onehot[y], i)), num_parallel_calls=8)
                .map(build_augment(x.shape[1]), num_parallel_calls=8)
                .batch(BATCH, drop_remainder=True).prefetch(4))
    val_ds = (tf.data.Dataset.from_tensor_slices((xv, onehot[yv]))
              .map(resize_only, num_parallel_calls=8).batch(64).prefetch(2))

    # Softened class weights: help small classes without drowning the large ones.
    counts = np.bincount(y, minlength=len(CLASSES))
    weights = np.sqrt(counts.mean() / counts)
    class_weight = dict(enumerate(weights / weights.mean()))

    model, base = build_model()
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING)
    steps = len(x) // BATCH

    def set_trainable(flag):
        base.trainable = flag
        for layer in base.layers:  # batch norm keeps its ImageNet statistics
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

    if args.speed_test:
        sample = next(iter(train_ds))[0].numpy().astype("uint8")
        Image.fromarray(np.vstack([np.hstack(sample[i:i + 8]) for i in range(0, 32, 8)])).save(
            ML / "data/cache/augmented_sample.jpg")
        for flag in (False, True):
            set_trainable(flag)
            model.compile(tf.keras.optimizers.Adam(1e-5), loss, metrics=["accuracy"])
            model.fit(train_ds.take(3), verbose=0)
            t = time.time()
            model.fit(train_ds.take(15), verbose=0)
            s = (time.time() - t) / 15
            print(f"{'fine-tune' if flag else 'head only'}: {s:.2f} s/step, {s * steps / 60:.1f} min/epoch")
        return

    MODELS.mkdir(exist_ok=True)
    best = SaveBest(val_ds, yv, MODELS / "classifier.keras")
    print(f"train {len(x)}, val {len(xv)}, {steps} steps per epoch", flush=True)

    set_trainable(False)
    model.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    model.fit(train_ds, epochs=HEAD_EPOCHS, class_weight=class_weight, callbacks=[best], verbose=0)

    set_trainable(True)
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        1e-5, FINE_EPOCHS * steps, warmup_target=2.5e-4, warmup_steps=steps)
    model.compile(tf.keras.optimizers.AdamW(schedule, weight_decay=1e-4), loss, metrics=["accuracy"])
    model.fit(train_ds, epochs=FINE_EPOCHS, class_weight=class_weight, callbacks=[best], verbose=0)
    print(f"done, best val macro-F1 {best.best:.3f}")


if __name__ == "__main__":
    main()

"""Chapter 9, units 1.1-1.4: Grad-CAM heatmaps for the CNN classifier.

    python ml/gradcam.py      # checks on val photos + example grid in ml/results/

Grad-CAM (Selvaraju et al., 2017) shows which part of a photo drove a prediction:
  1. take the last convolution layer's output A (top_activation: 8 x 8 positions x 1280 maps)
  2. gradient of the class score (before softmax) with respect to A, using tf.GradientTape
  3. average each map's gradient over the 8 x 8 positions -> one weight per map
  4. weighted sum of the maps, keep positive values (ReLU), scale to 0-1, enlarge to photo size

For this model the gradient only has to pass through the small head after top_activation
(pooling, dropout, dense), so it costs almost no extra memory on the server. Because that head
is "average pooling + one dense layer", Grad-CAM gives exactly the same map as the older CAM
method (weights = dense layer weights); check_matches_cam() confirms this.
"""
import base64
import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf
from PIL import Image

LAST_CONV = "top_activation"


class GradCAM:
    def __init__(self, classifier):
        self.size = classifier.input_shape[1]
        conv = tf.keras.Model(classifier.input, classifier.get_layer(LAST_CONV).output)
        # Compiled once; calling the network op by op per photo is very slow on a CPU.
        self.conv = tf.function(lambda x: conv(x, training=False), reduce_retracing=True)
        dense = classifier.get_layer("predictions")
        self.kernel, self.bias = dense.kernel, dense.bias

    def _logits(self, conv_maps):
        pooled = tf.reduce_mean(conv_maps, axis=(1, 2))   # same as the "features" layer
        return pooled @ self.kernel + self.bias           # class scores before softmax

    def _maps(self, images):
        x = tf.image.resize(tf.cast(images, tf.float32), (self.size, self.size))
        return self.conv(x)

    def batch(self, images, class_index=None, chunk=32):
        """images: N x H x W x 3 uint8. Returns (heatmaps N x 8 x 8 in 0-1, classes, probabilities).
        class_index: None (use the predicted class), one int, or one int per photo."""
        cams, classes, probs = [], [], []
        for start in range(0, len(images), chunk):
            conv_maps = self._maps(images[start:start + chunk])
            with tf.GradientTape() as tape:
                tape.watch(conv_maps)
                logits = self._logits(conv_maps)
                if class_index is None:
                    c = tf.argmax(logits, axis=1, output_type=tf.int32)
                else:
                    c = tf.broadcast_to(tf.constant(class_index, tf.int32)[..., None]
                                        if np.ndim(class_index) == 0 else
                                        tf.constant(class_index[start:start + chunk], tf.int32),
                                        [len(logits)])
                # Each photo's score only depends on its own maps, so one tape serves the batch.
                score = tf.reduce_sum(tf.gather(logits, c, axis=1, batch_dims=1))
            grads = tape.gradient(score, conv_maps)                 # N x 8 x 8 x 1280
            weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)  # one weight per map
            cam = tf.nn.relu(tf.reduce_sum(conv_maps * weights, axis=-1)).numpy()
            top = cam.max(axis=(1, 2), keepdims=True)
            cams.append(np.divide(cam, top, out=np.zeros_like(cam), where=top > 0))
            classes.append(c.numpy())
            probs.append(tf.nn.softmax(logits).numpy())
        return np.concatenate(cams), np.concatenate(classes), np.concatenate(probs)

    def __call__(self, image, class_index=None):
        """One photo, H x W x 3 uint8. Returns (heatmap 8 x 8 in 0-1, class index, probabilities)."""
        cams, classes, probs = self.batch(image[None], class_index)
        return cams[0], int(classes[0]), probs[0]

    def cam_formula(self, images, classes):
        """The original CAM method: dense weights times maps, with no gradients at all."""
        conv_maps = self._maps(images).numpy()
        w = self.kernel.numpy()[:, classes].T                        # N x 1280
        cam = np.maximum(np.einsum("nhwk,nk->nhw", conv_maps, w), 0)
        top = cam.max(axis=(1, 2), keepdims=True)
        return np.divide(cam, top, out=np.zeros_like(cam), where=top > 0)


def enlarge(cam, size):
    """Smoothly enlarge the 8 x 8 map to the photo size (height, width)."""
    return np.asarray(Image.fromarray(np.uint8(cam * 255)).resize(size[::-1], Image.BICUBIC)) / 255.0


def colourise(heat):
    """Blue (low) -> green -> yellow -> red (high), without needing matplotlib."""
    r = np.clip(1.5 - np.abs(4 * heat - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * heat - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * heat - 1), 0, 1)
    return np.uint8(np.stack([r, g, b], -1) * 255)


def overlay(image, cam, alpha=0.45):
    """Photo with the heatmap on top; weak areas are left almost untouched."""
    heat = enlarge(cam, image.shape[:2])
    a = (alpha * np.clip(heat * 1.5, 0, 1))[..., None]
    return np.uint8(image * (1 - a) + colourise(heat) * a)


def to_base64_png(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------- checks and examples (run this file) ----------------

def check_matches_cam(gc, images):
    cams, classes, _ = gc.batch(images)
    return float(np.abs(cams - gc.cam_formula(images, classes)).max())


def deletion_test(gc, images, share=0.2, seed=42):
    """Blur the hottest 20% of a photo, a random 20%, or the coldest 20%, and see how much the
    predicted class loses. If the heatmap is faithful, hot areas should matter most."""
    from PIL import ImageFilter
    rng = np.random.default_rng(seed)
    cams, classes, probs = gc.batch(images)
    before = probs[np.arange(len(images)), classes]
    changed = {"hottest 20%": [], "random 20%": [], "coldest 20%": []}
    for img, cam in zip(images, cams):
        heat = enlarge(cam, img.shape[:2])
        blurred = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(12)))
        masks = {"hottest 20%": heat >= np.quantile(heat, 1 - share),
                 "random 20%": enlarge(rng.random((8, 8)), img.shape[:2]) >= 1 - share,
                 "coldest 20%": heat <= np.quantile(heat, share)}
        for name, mask in masks.items():
            changed[name].append(np.where(mask[..., None], blurred, img))
    drops = {}
    for name, imgs in changed.items():
        _, _, p = gc.batch(np.stack(imgs), classes)
        drops[name] = float(np.mean(before - p[np.arange(len(images)), classes]))
    return drops


def example_grid(gc, images, labels, names, path, seed=0):
    """For every class: one val photo predicted correctly and one predicted wrongly."""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed)
    cams, preds, _ = gc.batch(images)
    tile, rows = 200, []
    for c, name in enumerate(names):
        row = []
        for want_correct in (True, False):
            idx = np.flatnonzero((labels == c) & ((preds == c) == want_correct))
            if len(idx) == 0:
                row += [np.full((tile, tile, 3), 255, np.uint8)] * 2
                continue
            i = rng.choice(idx)
            cam, p = cams[i], preds[i]
            small = np.asarray(Image.fromarray(images[i]).resize((tile, tile)))
            row += [small, overlay(small, cam)]
            if not want_correct:
                guess = Image.fromarray(row[-1])
                ImageDraw.Draw(guess).text((4, tile - 14), f"said: {names[p][:24]}", fill="white")
                row[-1] = np.asarray(guess)
        label = Image.new("RGB", (170, tile), "white")
        ImageDraw.Draw(label).text((6, tile // 2 - 6), name[:26], fill="black")
        rows.append(np.hstack([np.asarray(label)] + row))
    head = Image.new("RGB", (rows[0].shape[1], 22), "white")
    d = ImageDraw.Draw(head)
    for k, text in enumerate(["photo (correct)", "heatmap", "photo (wrong)", "heatmap"]):
        d.text((170 + k * tile + 6, 5), text, fill="black")
    Image.fromarray(np.vstack([np.asarray(head)] + rows)).save(path, quality=88)


def main():
    import json
    from classes import CLASSES
    from evaluate import RESULTS
    from train_classifier import MODELS, load_split

    gc = GradCAM(tf.keras.models.load_model(MODELS / "classifier.keras", compile=False))
    x, y, _ = load_split("val")
    rng = np.random.default_rng(42)
    sample = x[rng.choice(len(x), 150, replace=False)]

    report = {"matches_cam_max_difference": check_matches_cam(gc, sample[:20]),
              "probability_drop_when_blurring": deletion_test(gc, sample)}
    print(json.dumps(report, indent=1))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "gradcam.json").write_text(json.dumps(report, indent=2) + "\n")
    example_grid(gc, x, y, CLASSES, RESULTS / "gradcam_examples.jpg")
    print("example grid:", RESULTS / "gradcam_examples.jpg")


if __name__ == "__main__":
    main()

"""DermaAI v2 inference: classifier, photo guard and heatmap for one uploaded photo.

The model files in backend/model/ are written by ml/export_backend.py. This file must give the
same answers as ml/photo_guard.py and ml/gradcam.py; export_backend.py checks that it does.

Memory: only the convolution part of the network runs in TensorFlow. Everything after the
last convolution layer (pooling, the 13 class scores, the AutoEncoder guard and the heatmap) is
a few small matrix products in NumPy. Because the model ends with "average pooling + one dense
layer", Grad-CAM equals CAM (checked in ml/gradcam.py), so the heatmap needs no gradients.
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

MODEL_DIR = Path(__file__).resolve().parent / "model"
CANCER = "Possible Skin Cancer"
RETAKE_MESSAGES = {
    "too dark": "The photo is too dark. Retake it in good light.",
    "too bright": "The photo is too bright. Avoid direct flash or strong sunlight.",
    "blurry": "The photo is blurry. Hold the camera steady and tap to focus.",
    "does not look like a skin photo": "This does not look like a close-up photo of skin. "
                                       "Take a clear photo of the affected skin area.",
}


def read_photo(data: bytes, size: int):
    """Upright RGB photo, and the square size x size copy the model sees (as in training)."""
    photo = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return photo, np.asarray(photo.resize((size, size), Image.BILINEAR))


def image_quality(square):
    """Mean brightness (0-255) and sharpness (Laplacian variance at half size)."""
    gray = square.astype("float32").mean(-1)
    sharpness = ndimage.laplace(ndimage.zoom(gray, 0.5, order=1)).var()
    return float(gray.mean()), float(sharpness)


def _enlarge(cam, height, width):
    return np.asarray(Image.fromarray(np.uint8(cam * 255)).resize((width, height), Image.BICUBIC)) / 255.0


def _colourise(heat):
    """Blue (low) -> green -> yellow -> red (high)."""
    r = np.clip(1.5 - np.abs(4 * heat - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * heat - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * heat - 1), 0, 1)
    return np.uint8(np.stack([r, g, b], -1) * 255)


def heatmap_image(photo, cam, max_side=400, alpha=0.45):
    """The uploaded photo (kept in its own shape) with the heatmap on top, as a JPEG data URL."""
    scale = max_side / max(photo.size)
    shown = photo.resize((max(1, round(photo.width * scale)), max(1, round(photo.height * scale))),
                         Image.BILINEAR) if scale < 1 else photo
    img = np.asarray(shown)
    heat = _enlarge(cam, *img.shape[:2])
    a = (alpha * np.clip(heat * 1.5, 0, 1))[..., None]
    out = Image.fromarray(np.uint8(img * (1 - a) + _colourise(heat) * a))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class Predictor:
    def __init__(self, model_dir=MODEL_DIR):
        import tensorflow as tf

        self.cfg = json.loads((model_dir / "config.json").read_text())
        self.classes = self.cfg["classes"]
        self.cancer = self.classes.index(CANCER)
        size = self.cfg["model_input_size"]
        base = tf.keras.applications.EfficientNetB1(include_top=False, weights=None,
                                                    input_shape=(size, size, 3))
        base.load_weights(model_dir / "efficientnet.weights.h5")
        self._tf = tf
        self._conv = tf.function(lambda x: base(x, training=False), reduce_retracing=True)
        self.w = dict(np.load(model_dir / "heads.npz"))

    # ---- the parts, usable on a batch (export_backend.py checks them on val photos) ----

    def conv_maps(self, squares):
        """N x S x S x 3 uint8 squares -> N x 8 x 8 x 1280 (layer top_activation)."""
        tf = self._tf
        size = self.cfg["model_input_size"]
        x = tf.image.resize(tf.cast(np.asarray(squares), tf.float32), (size, size))
        # Keras only adds EfficientNet's last colour-scaling layer when it is built with ImageNet
        # weights, and the server builds it without. That layer multiplies each colour channel,
        # after mean subtraction, by a fixed number; doing the same to the pixels is identical.
        mean = 255 * np.asarray(self.cfg["pixel_mean"], "float32")
        x = (x - mean) * np.asarray(self.cfg["channel_scale"], "float32") + mean
        return self._conv(x).numpy()

    def heads(self, maps):
        """Class probabilities (after temperature) and the AutoEncoder rebuild error."""
        w = self.w
        features = maps.mean(axis=(1, 2))
        logits = (features @ w["kernel"] + w["bias"]) / self.cfg["temperature"]
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs = e / e.sum(1, keepdims=True)
        z = (features - w["guard_mean"]) / w["guard_std"]
        h = np.maximum(z @ w["guard_w0"] + w["guard_b0"], 0)
        h = np.maximum(h @ w["guard_w1"] + w["guard_b1"], 0)
        h = np.maximum(h @ w["guard_w2"] + w["guard_b2"], 0)
        rebuilt = h @ w["guard_w3"] + w["guard_b3"]
        return probs, ((rebuilt - z) ** 2).mean(1)

    def cam(self, maps_one, class_index):
        cam = np.maximum(maps_one @ self.w["kernel"][:, class_index], 0)
        return cam / cam.max() if cam.max() > 0 else cam

    def status(self, square, guard_error, probs):
        """Same order as ml/photo_guard.py assess(): quality, AutoEncoder, low confidence."""
        g = self.cfg["guard"]
        brightness, sharpness = image_quality(square)
        if brightness < g["too_dark"]:
            return "retake", "too dark"
        if brightness > g["too_bright"]:
            return "retake", "too bright"
        if sharpness < g["blurry"]:
            return "retake", "blurry"
        if guard_error > g["guard_threshold"]:
            return "retake", "does not look like a skin photo"
        if probs.max() < g["low_confidence"]:
            return "uncertain", "low confidence"
        return "ok", ""

    # ---- one upload -> API answer ----

    def predict(self, data: bytes, want_heatmap=True):
        photo, square = read_photo(data, self.cfg["photo_size"])
        maps = self.conv_maps(square[None])
        probs, error = self.heads(maps)
        probs, error = probs[0], float(error[0])
        status, reason = self.status(square, error, probs)
        guard_score = round(error / self.cfg["guard"]["guard_threshold"], 3)

        if status == "retake":
            return {"status": status, "reason": reason, "message": RETAKE_MESSAGES[reason],
                    "disease": "Please retake the photo", "confidence": 0.0, "alternatives": [],
                    "top3": [], "cancer_warning": False, "heatmap": None, "guard_score": guard_score}

        order = np.argsort(probs)[::-1]
        top = int(order[0])
        cancer_warning = bool(probs[self.cancer] >= self.cfg["cancer_threshold"])
        if status == "uncertain":
            message = "The AI is not sure. These are its three closest matches."
        else:
            message = ""
        if cancer_warning:
            message = (message + " " if message else "") + (
                "Some signs can look like skin cancer. Please show this to a doctor soon.")
        return {
            "status": status,
            "reason": reason,
            "message": message,
            "disease": self.classes[top],
            "confidence": round(float(probs[top]), 4),
            # v1 format: 2nd and 3rd guesses above 5%, as text
            "alternatives": [{"disease": self.classes[i], "probability": f"{probs[i] * 100:.1f}%"}
                             for i in order[1:3] if probs[i] > 0.05],
            "top3": [{"disease": self.classes[i], "probability": round(float(probs[i]), 4)}
                     for i in order[:3]],
            "cancer_warning": cancer_warning,
            "heatmap": heatmap_image(photo, self.cam(maps[0], top)) if want_heatmap else None,
            "guard_score": guard_score,
        }

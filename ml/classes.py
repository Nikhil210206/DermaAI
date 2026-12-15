"""The 13 DermaAI v2 classes, and how each dataset's labels map to them.

Run `python ml/classes.py` to count the DermNet photos in each class.
"""
import re
from pathlib import Path

# Order matters: this is the model's output order. Never reorder after training.
CLASSES = [
    "Acne",
    "Eczema / Dermatitis",
    "Psoriasis",
    "Ringworm",
    "Nail Fungus",
    "Scabies",
    "Warts",
    "Hives",
    "Herpes (cold sore / shingles)",
    "Mole",
    "Benign Keratosis",
    "Actinic Keratosis",
    "Possible Skin Cancer",
]

# Seborrheic dermatitis is left out: only 79 photos, and it is not in the DermNet rules.
SKINDISNET_LABELS = {
    "Atopic Dermatitis": "Eczema / Dermatitis",
    "Contact Dermatitis": "Eczema / Dermatitis",
    "Eczema": "Eczema / Dermatitis",
    "Scabies": "Scabies",
    "Tinea Corporis": "Ringworm",
}

PAD_LABELS = {
    "NEV": "Mole",
    "SEK": "Benign Keratosis",
    "ACK": "Actinic Keratosis",
    "BCC": "Possible Skin Cancer",
    "SCC": "Possible Skin Cancer",
    "MEL": "Possible Skin Cancer",
}

DERMNET_DIR = (Path(__file__).resolve().parent
               / "data/kagglehub/datasets/shubhamgoel27/dermnet/versions/1")

# DermNet's 23 folders mix several diseases, but each filename names the exact one.
# (class, filename pattern, folder pattern). Photos matching no rule are not used.
DERMNET_RULES = [
    ("Acne", r"^acne-(?!keloidalis)", r"."),
    ("Eczema / Dermatitis", r"^eczema(?!-herpeticum)|^dyshidrosis|^pompholyx|^\d+atopic|^\d*eczema",
     r"Eczema Photos|Atopic"),
    ("Psoriasis", r"^psoriasis", r"Psoriasis pictures"),
    # versicolor is a different disease; laboratory = microscope; incognito = steroid-altered
    ("Ringworm", r"^tinea-(?!versicolor|laboratory|incognito)", r"Tinea"),
    ("Nail Fungus", r"onychomycosis", r"Nail"),
    ("Scabies", r"^scabies", r"Scabies"),
    ("Warts", r"^warts?-?(?!.*mouth)", r"Warts Moll"),
    ("Hives", r"^hives|urticaria-acute|uriticaria|^pressure-urt|^cold-urt|^dermagraphism",
     r"Urticaria"),
    ("Herpes (cold sore / shingles)", r"^herpes-(zoster|simplex|type-1|cutaneous)", r"Warts Moll"),
    ("Mole", r"^(melanocytic-nevi|atypical-nevi(?!-dermoscopy)|congenital-nevus"
             r"|blue-nevus(?!-ota)|halo-nevus|spitz)", r"Melanoma"),
    ("Benign Keratosis", r"^seborrheic-kerat|^stucco", r"Seborr"),
    ("Actinic Keratosis", r"^actinic-keratosis", r"Actinic"),
    ("Possible Skin Cancer",
     r"^basal-cell|^squamous-cell|^malignant-melanoma|^lentigo-maligna|^bowens",
     r"Actinic|Melanoma"),
]


def dermnet_class(path):
    """Return the v2 class for a DermNet photo, or None if it is not used."""
    path = Path(path)
    for name, file_pattern, folder_pattern in DERMNET_RULES:
        if re.search(file_pattern, path.stem, re.I) and re.search(folder_pattern, path.parent.name):
            return name
    return None


if __name__ == "__main__":
    import hashlib
    from collections import Counter

    files, unique, seen = Counter(), Counter(), set()
    for p in sorted(DERMNET_DIR.rglob("*.jpg")):
        name = dermnet_class(p)
        if name is None:
            continue
        files[name] += 1
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique[name] += 1
    if not files:
        raise SystemExit("DermNet not found. Run: python ml/download_data.py dermnet")
    print(f"{'class':32}{'files':>7}{'unique':>8}")
    for name in CLASSES:
        print(f"{name:32}{files[name]:7}{unique[name]:8}")
    print(f"{'total':32}{sum(files.values()):7}{sum(unique.values()):8}")

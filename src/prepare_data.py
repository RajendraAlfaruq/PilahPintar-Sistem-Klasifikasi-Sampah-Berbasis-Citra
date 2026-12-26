import hashlib
import json

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from config import DATA_DIR, OUTPUT_DIR, SEED, TARGET_PER_CLASS, TEST_RATIO, VAL_RATIO

SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP"}


def get_pixel_hash(path):
    """Kembalikan hash piksel gambar, atau None jika rusak / format tidak didukung."""
    try:
        with Image.open(path) as image:
            if image.format not in SUPPORTED_FORMATS:
                return None
            rgb_image = image.convert("RGB")
            content = str(rgb_image.size).encode() + rgb_image.tobytes()
    except (OSError, SyntaxError, ValueError):
        return None
    return hashlib.md5(content).hexdigest()


def scan_dataset():
    records = []
    for path in sorted(DATA_DIR.glob("*/*")):
        if path.is_file():
            records.append({
                "path": path.relative_to(DATA_DIR).as_posix(),
                "label": path.parent.name,
                "hash": get_pixel_hash(path),
            })
    if not records:
        raise SystemExit(f"Tidak ada gambar di {DATA_DIR}")
    return pd.DataFrame(records)


def remove_bad_images(data):
    broken = data[data["hash"].isna()]
    valid = data.dropna(subset=["hash"])

    # Gambar sama dengan label berbeda: labelnya tidak bisa dipercaya, buang semua
    label_count = valid.groupby("hash")["label"].transform("nunique")
    conflicts = valid[label_count > 1]
    consistent = valid[label_count == 1]

    duplicates = consistent[consistent.duplicated("hash")]
    clean = consistent.drop_duplicates("hash")

    print(f"Total file            : {len(data)}")
    print(f"Rusak/tidak didukung  : {len(broken)}")
    print(f"Konflik label         : {len(conflicts)}")
    print(f"Duplikat dibuang      : {len(duplicates)}")
    print(f"Gambar bersih         : {len(clean)}")

    removed = pd.concat([
        broken.assign(reason="rusak"),
        conflicts.assign(reason="konflik label"),
        duplicates.assign(reason="duplikat"),
    ])
    removed[["path", "label", "reason"]].to_csv(OUTPUT_DIR / "removed_images.csv", index=False)
    return clean[["path", "label"]]


def split_data(data):
    holdout_ratio = VAL_RATIO + TEST_RATIO
    train, holdout = train_test_split(
        data, test_size=holdout_ratio, stratify=data["label"], random_state=SEED
    )
    val, test = train_test_split(
        holdout,
        test_size=TEST_RATIO / holdout_ratio,
        stratify=holdout["label"],
        random_state=SEED,
    )
    return train, val, test


def balance_train(train):
    """Undersampling kelas besar, oversampling kelas kecil.

    Baris hasil oversampling menunjuk file yang sama. Variasinya berasal dari
    augmentasi acak saat training.
    """
    balanced = []
    for _, group in train.groupby("label"):
        if len(group) >= TARGET_PER_CLASS:
            balanced.append(group.sample(TARGET_PER_CLASS, random_state=SEED))
        else:
            extra = group.sample(TARGET_PER_CLASS - len(group), replace=True, random_state=SEED)
            balanced.append(pd.concat([group, extra]))
    return pd.concat(balanced).sample(frac=1, random_state=SEED)


def show_distribution(table, title, filename):
    print(f"\n{title}\n{table.to_string()}")
    table.plot.bar(figsize=(12, 5), title=title)
    plt.ylabel("Jumlah gambar")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    clean = remove_bad_images(scan_dataset())
    train, val, test = split_data(clean)
    balanced_train = balance_train(train)

    show_distribution(
        clean["label"].value_counts().sort_index().to_frame("jumlah"),
        "Distribusi dataset bersih",
        "distribusi_dataset.png",
    )
    show_distribution(
        pd.DataFrame({
            "latih_sebelum": train["label"].value_counts(),
            "latih_sesudah": balanced_train["label"].value_counts(),
        }).sort_index(),
        "Data latih sebelum dan sesudah penyeimbangan",
        "distribusi_penyeimbangan.png",
    )

    balanced_train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val.to_csv(OUTPUT_DIR / "val.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    class_names = sorted(clean["label"].unique())
    (OUTPUT_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2))

    print(f"\nLatih: {len(balanced_train)} | Validasi: {len(val)} | Uji: {len(test)}")
    print(f"Hasil disimpan di {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

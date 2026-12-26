"""Tentukan batas keyakinan tiap model dari data validasi (bukan data uji)."""
import json

import keras
import numpy as np

from config import MODEL_DIR
from dataset import make_dataset

TARGET_ACCURACY = 0.98


def main():
    data = make_dataset("val")
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in data])
    thresholds = {}

    for name in ("mobilenetv2", "cnn"):
        model = keras.models.load_model(MODEL_DIR / f"{name}.keras")
        probabilities = model.predict(data, verbose=0)
        confidence = probabilities.max(axis=1)
        correct = probabilities.argmax(axis=1) == labels

        chosen = None
        print(f"\n{name}\nbatas | diterima | akurasi")
        for threshold in np.arange(0.50, 0.96, 0.05):
            accepted = confidence >= threshold
            if not accepted.any():
                break
            accuracy = correct[accepted].mean()
            print(f"{threshold:.2f}  | {accepted.mean():7.1%}  | {accuracy:.1%}")
            if chosen is None and accuracy >= TARGET_ACCURACY:
                chosen = float(round(threshold, 2))
        thresholds[name] = chosen or 0.95

    (MODEL_DIR / "threshold.json").write_text(json.dumps(thresholds))
    print(f"\nBatas dipakai: {thresholds}")


if __name__ == "__main__":
    main()

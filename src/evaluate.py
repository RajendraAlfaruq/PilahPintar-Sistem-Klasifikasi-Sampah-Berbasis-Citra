import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

from config import MODEL_DIR, REPORT_DIR
from dataset import load_class_names, make_dataset

MODEL_NAMES = ["cnn", "mobilenetv2"]


def predict(model, data):
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in data])
    predictions = model.predict(data, verbose=0).argmax(axis=1)
    return labels, predictions


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    class_names = load_class_names()
    class_ids = range(len(class_names))
    val_data = make_dataset("val")
    test_data = make_dataset("test")
    results = []

    for name in MODEL_NAMES:
        model_path = MODEL_DIR / f"{name}.keras"
        if not model_path.exists():
            print(f"{name}: model belum ada, dilewati")
            continue
        model = keras.models.load_model(model_path)

        val_labels, val_predictions = predict(model, val_data)
        labels, predictions = predict(model, test_data)

        report = classification_report(
            labels, predictions, labels=class_ids, target_names=class_names,
            digits=4, zero_division=0,
        )
        print(f"\n=== {name} (data uji) ===\n{report}")
        (REPORT_DIR / f"{name}_classification_report.txt").write_text(report)

        ConfusionMatrixDisplay.from_predictions(
            labels, predictions, labels=class_ids, display_labels=class_names,
            xticks_rotation=45, cmap="Blues", colorbar=False,
        )
        figure = plt.gcf()
        figure.set_size_inches(10, 10)
        plt.title(f"Confusion matrix - {name}")
        figure.tight_layout()
        figure.savefig(REPORT_DIR / f"{name}_confusion_matrix.png", dpi=150)
        plt.close(figure)

        results.append({
            "model": name,
            "val_macro_f1": f1_score(val_labels, val_predictions, average="macro"),
            "test_accuracy": accuracy_score(labels, predictions),
            "test_macro_f1": f1_score(labels, predictions, average="macro"),
            "parameter": model.count_params(),
            "ukuran_mb": model_path.stat().st_size / 1e6,
        })

    if results:
        comparison = pd.DataFrame(results).round(4)
        print(f"\n=== Perbandingan ===\n{comparison.to_string(index=False)}")
        comparison.to_csv(REPORT_DIR / "perbandingan.csv", index=False)


if __name__ == "__main__":
    main()

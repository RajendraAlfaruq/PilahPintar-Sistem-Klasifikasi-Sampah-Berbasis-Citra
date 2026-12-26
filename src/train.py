"""Pemakaian: python src/train.py cnn  |  python src/train.py mobilenetv2"""
import argparse
import shutil

import keras
import matplotlib.pyplot as plt
import pandas as pd

from config import (CNN_EPOCHS, FINE_TUNE_EPOCHS, FINE_TUNE_LAYERS, HEAD_EPOCHS,
                    MODEL_DIR, OUTPUT_DIR, REPORT_DIR, SEED)
from dataset import load_class_names, make_dataset
from models import build_cnn, build_mobilenet


def fit(model, train_data, val_data, learning_rate, epochs, model_path,
        patience, best_loss=None):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path, save_best_only=True, initial_value_threshold=best_loss
        ),
        keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4),
    ]
    history = model.fit(
        train_data, validation_data=val_data, epochs=epochs,
        callbacks=callbacks, verbose=1,
    )
    return pd.DataFrame(history.history)


def plot_history(history, name, fine_tune_start=None):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric in zip(axes, ("accuracy", "loss")):
        axis.plot(history[metric], label="latih")
        axis.plot(history[f"val_{metric}"], label="validasi")
        if fine_tune_start:
            axis.axvline(fine_tune_start, color="gray", linestyle="--", label="fine-tuning")
        axis.set_title(f"{name} - {metric}")
        axis.set_xlabel("epoch")
        axis.legend()
    figure.tight_layout()
    figure.savefig(REPORT_DIR / f"{name}_history.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["cnn", "mobilenetv2"])
    name = parser.parse_args().model

    keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(OUTPUT_DIR / "class_names.json", MODEL_DIR)

    class_count = len(load_class_names())
    train_data = make_dataset("train", training=True)
    val_data = make_dataset("val")
    model_path = MODEL_DIR / f"{name}.keras"
    fine_tune_start = None

    if name == "cnn":
        model = build_cnn(class_count)
        history = fit(model, train_data, val_data, 1e-3, CNN_EPOCHS, model_path, patience=10)
    else:
        model, base = build_mobilenet(class_count)
        print("\n== Tahap head ==")
        head_history = fit(model, train_data, val_data, 1e-3, HEAD_EPOCHS,
                           model_path, patience=4)

        print("\n== Fine-tuning ==")
        base.trainable = True
        for layer in base.layers[:-FINE_TUNE_LAYERS]:
            layer.trainable = False
        tune_history = fit(model, train_data, val_data, 1e-5, FINE_TUNE_EPOCHS,
                           model_path, patience=5,
                           best_loss=head_history["val_loss"].min())

        fine_tune_start = len(head_history)
        history = pd.concat([head_history, tune_history], ignore_index=True)

    history.to_csv(REPORT_DIR / f"{name}_history.csv", index=False)
    plot_history(history, name, fine_tune_start)
    print(f"\nModel terbaik disimpan di {model_path}")


if __name__ == "__main__":
    main()

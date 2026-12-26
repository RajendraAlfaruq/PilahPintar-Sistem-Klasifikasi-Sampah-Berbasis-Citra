import json

import pandas as pd
import tensorflow as tf

from config import BATCH_SIZE, DATA_DIR, OUTPUT_DIR, SEED
from preprocessing import load_image


def load_class_names():
    return json.loads((OUTPUT_DIR / "class_names.json").read_text())


def make_dataset(split, training=False):
    """Buat tf.data dari train.csv, val.csv, atau test.csv."""
    table = pd.read_csv(OUTPUT_DIR / f"{split}.csv")
    class_names = load_class_names()
    paths = [str(DATA_DIR / path) for path in table["path"]]
    labels = [class_names.index(label) for label in table["label"]]

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(
        lambda path, label: (load_image(tf.io.read_file(path)), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.cache()
    if training:
        dataset = dataset.shuffle(1000, seed=SEED)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

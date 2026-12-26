import keras
from keras import layers

from config import IMAGE_SIZE

INPUT_SHAPE = (*IMAGE_SIZE, 3)


def build_augmentation():
    """Hanya aktif saat training, otomatis mati saat prediksi."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.2),
        ],
        name="augmentation",
    )


def build_cnn(class_count):
    inputs = keras.Input(shape=INPUT_SHAPE)
    x = build_augmentation()(inputs)
    x = layers.Rescaling(1 / 255)(x)

    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="cnn")


def build_mobilenet(class_count):
    """Kembalikan (model, base) agar base bisa dibuka saat fine-tuning."""
    base = keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE, include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = keras.Input(shape=INPUT_SHAPE)
    x = build_augmentation()(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)  # rentang [-1, 1]
    x = base(x, training=False)  # BatchNormalization tetap mode inferensi
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mobilenetv2"), base

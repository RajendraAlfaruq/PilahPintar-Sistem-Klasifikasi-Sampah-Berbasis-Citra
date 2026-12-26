"""Dipakai saat training dan di web, supaya preprocessing-nya sama persis."""
import tensorflow as tf

from config import IMAGE_SIZE


def load_image(image_bytes):
    """Ubah isi file gambar menjadi tensor RGB uint8 berukuran IMAGE_SIZE.

    Penskalaan piksel tidak dilakukan di sini karena sudah ada di dalam model.
    """
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, IMAGE_SIZE)
    return tf.cast(tf.round(image), tf.uint8)

"""
model/diffusion/model.py
------------------------
Conditional GAN Model (Replacing Diffusion).

This contains a Generator and Discriminator conditioned on input features.
"""

import tensorflow as tf

NOISE_DIM = 64
COND_DIM = 22
DATE_DIM = 3

def build_generator():
    """Generator taking noise and condition as input."""
    # Concatenated input shape: NOISE_DIM + COND_DIM
    gen_layers = [
        tf.keras.layers.Dense(256, activation="relu", input_shape=(NOISE_DIM + COND_DIM,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(DATE_DIM, activation="sigmoid", name="date_output")
    ]
    model = tf.keras.Sequential(gen_layers, name="CGAN_Generator")
    return model

def build_discriminator():
    """Discriminator taking condition and generated date as input."""
    # Concatenated input shape: COND_DIM + DATE_DIM
    disc_layers = [
        tf.keras.layers.Dense(128, activation="relu", input_shape=(COND_DIM + DATE_DIM,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid", name="real_fake_prob")
    ]
    model = tf.keras.Sequential(disc_layers, name="CGAN_Discriminator")
    return model

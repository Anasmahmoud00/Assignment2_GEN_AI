"""
model/diffusion/train.py
------------------------
Training loop for the CGAN model (replacing diffusion).

Run:
    python model/diffusion/train.py

Saves weights to: model/weights/diffusion/generator.weights.h5
                  model/weights/diffusion/discriminator.weights.h5
"""

import os
import sys
import numpy as np
import tensorflow as tf

root_path = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.append(root_path)

from src.dataset  import load_data
from src.utils    import set_seed
from src.evaluate import plot_loss
from model.diffusion.model import build_generator, build_discriminator, NOISE_DIM

EPOCHS      = 100
BATCH_SIZE  = 256
LR          = 0.0002
SEED        = 42

if os.path.exists("data/data.txt"):
    DATA_PATH = "data/data.txt"
else:
    DATA_PATH = "data.txt"

WEIGHTS_DIR = "model/weights/diffusion"

bce_loss_obj = tf.keras.losses.BinaryCrossentropy()

def discriminator_loss(real_output, fake_output):
    real_loss = bce_loss_obj(tf.ones_like(real_output), real_output)
    fake_loss = bce_loss_obj(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss

def generator_loss(fake_output):
    return bce_loss_obj(tf.ones_like(fake_output), fake_output)

@tf.function
def train_step(conditions, real_dates, generator, discriminator, g_optimizer, d_optimizer):
    batch_size = tf.shape(conditions)[0]
    noise = tf.random.normal([batch_size, NOISE_DIM])

    # Train Discriminator
    with tf.GradientTape() as d_tape:
        gen_input = tf.concat([noise, conditions], axis=1)
        fake_dates = generator(gen_input, training=True)

        real_input = tf.concat([conditions, real_dates], axis=1)
        fake_input = tf.concat([conditions, fake_dates], axis=1)

        real_output = discriminator(real_input, training=True)
        fake_output = discriminator(fake_input, training=True)

        d_loss = discriminator_loss(real_output, fake_output)

    d_grads = d_tape.gradient(d_loss, discriminator.trainable_variables)
    d_optimizer.apply_gradients(zip(d_grads, discriminator.trainable_variables))

    # Train Generator
    noise_2 = tf.random.normal([batch_size, NOISE_DIM])
    with tf.GradientTape() as g_tape:
        gen_input_2 = tf.concat([noise_2, conditions], axis=1)
        fake_dates_2 = generator(gen_input_2, training=True)
        
        fake_input_2 = tf.concat([conditions, fake_dates_2], axis=1)
        fake_output_2 = discriminator(fake_input_2, training=False)

        g_loss = generator_loss(fake_output_2)

    g_grads = g_tape.gradient(g_loss, generator.trainable_variables)
    g_optimizer.apply_gradients(zip(g_grads, generator.trainable_variables))

    return d_loss, g_loss

def train():
    set_seed(SEED)

    data_all = load_data(DATA_PATH)
    X_train = data_all[0]
    Y_train = data_all[1]
    
    print(f"Training CGAN (in diffusion folder) on {len(X_train)} samples ...\n")

    generator = build_generator()
    discriminator = build_discriminator()

    g_optimizer = tf.keras.optimizers.Adam(LR, beta_1=0.5)
    d_optimizer = tf.keras.optimizers.Adam(LR, beta_1=0.5)

    g_losses = []
    d_losses = []

    for epoch in range(1, EPOCHS + 1):
        g_epoch_loss = 0.0
        d_epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(X_train), BATCH_SIZE):
            end_idx = i + BATCH_SIZE
            cond_batch = tf.constant(X_train[i : end_idx])
            date_batch = tf.constant(Y_train[i : end_idx])

            d_loss_val, g_loss_val = train_step(
                cond_batch, date_batch,
                generator, discriminator,
                g_optimizer, d_optimizer
            )
            
            d_epoch_loss += float(d_loss_val)
            g_epoch_loss += float(g_loss_val)
            n_batches += 1

        d_epoch_loss /= n_batches
        g_epoch_loss /= n_batches

        d_losses.append(d_epoch_loss)
        g_losses.append(g_epoch_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:>3}/{EPOCHS}  D-loss: {d_epoch_loss:.4f}  G-loss: {g_epoch_loss:.4f}")

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    
    generator.save_weights(os.path.join(WEIGHTS_DIR, "generator.weights.h5"))
    discriminator.save_weights(os.path.join(WEIGHTS_DIR, "discriminator.weights.h5"))
    
    plot_loss(
        train_losses=g_losses,
        val_losses=d_losses,
        model_name="CGAN (Diffusion replaced)",
        save_path="plots/diffusion_cgan_loss.png"
    )

    return generator

if __name__ == "__main__":
    train()

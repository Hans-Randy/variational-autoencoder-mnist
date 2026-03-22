"""
This script implements a Variational Autoencoder (VAE) using
TensorFlow/Keras on the Fashion MNIST dataset. It includes
data loading, preprocessing, building the encoder/decoder,
training, generating samples, and visualizing the latent space.
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import (Input, Conv2D, Dense, Flatten, Reshape, Conv2DTranspose, Layer)
from tensorflow.keras.models import Model
import tensorflow_probability as tfp

# Load Fashion MNIST dataset from TensorFlow/Keras
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Store training data (60,000 samples) in train dictionary
train_hansrandy = {
    'images': x_train,
    'labels': y_train
}

# Store testing data (10,000 samples) in test dictionary
test_hansrandy = {
    'images': x_test,
    'labels': y_test
}

print("Data loaded successfully.")
print(f"Training samples: {train_hansrandy['images'].shape[0]}")
print(f"Testing samples: {test_hansrandy['images'].shape[0]}")

# ============================================================
# Data Pre-processing
# ============================================================
# Normalize pixel values to range [0, 1]
train_hansrandy['images'] = train_hansrandy['images'].astype('float32') / 255.0
test_hansrandy['images'] = test_hansrandy['images'].astype('float32') / 255.0

# Reshape to add channel dimension (28, 28) -> (28, 28, 1)
train_hansrandy['images'] = train_hansrandy['images'].reshape(-1, 28, 28, 1)
test_hansrandy['images'] = test_hansrandy['images'].reshape(-1, 28, 28, 1)

# Display the shapes
print(f"\ntrain_hansrandy['images'] shape: {train_hansrandy['images'].shape}")
print(f"test_hansrandy['images'] shape: {test_hansrandy['images'].shape}")

# ============================================================
# Build Variational Autoencoder with latent dimension size of 2
# ============================================================

# Define latent dimension
latent_dim = 2

# ------------------------------------------------------------
# Implement custom SampleLayer
# ------------------------------------------------------------
class SampleLayer(Layer):
    """
    Custom Keras layer that samples from the latent space.
    Takes mean (z_mu) and log variance (z_log_sigma) as input
    and outputs a sampled latent vector z using the reparameterization trick:
        z = mu + sigma * epsilon
    where epsilon ~ N(0, 1)
    """
    def call(self, inputs):
        # Unpack the mean and log variance from input list
        z_mu, z_log_sigma = inputs

        # Get the batch size and dimension from z_mu
        batch = tf.shape(z_mu)[0]
        dim = tf.shape(z_mu)[1]

        # Generate random noise epsilon from standard normal distribution
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))

        # Apply reparameterization trick: z = mu + sigma * epsilon
        # sigma = exp(log_sigma), so z = mu + exp(log_sigma) * epsilon
        z = z_mu + tf.exp(z_log_sigma) * epsilon

        return z

# ------------------------------------------------------------
# Build the Encoder
# ------------------------------------------------------------
# Input layer - size of input image (28, 28, 1)
input_img = Input(shape=(28, 28, 1), name='encoder_input')

# Layer 1: Conv2D with 32 filters, 3x3 kernel, relu, same padding
x = Conv2D(32, (3, 3), activation='relu', padding='same', name='enc_conv1')(input_img)

# Layer 2: Conv2D with 64 filters, 3x3 kernel, relu, same padding, stride 2x2
x = Conv2D(64, (3, 3), activation='relu', padding='same', strides=(2, 2), name='enc_conv2')(x)

# Layer 3: Conv2D with 64 filters, 3x3 kernel, relu, same padding
x = Conv2D(64, (3, 3), activation='relu', padding='same', name='enc_conv3')(x)

# Layer 4: Conv2D with 64 filters, 3x3 kernel, relu, same padding
x = Conv2D(64, (3, 3), activation='relu', padding='same', name='enc_conv4')(x)

# Layer 5: Flatten then Dense with 32 neurons, relu activation
x = Flatten(name='enc_flatten')(x)
x = Dense(32, activation='relu', name='enc_dense')(x)

# LatentSpace.A: Dense layer with 2 neurons for z_mu
z_mu_hansrandy = Dense(latent_dim, name='z_mu')(x)

# LatentSpace.B: Dense layer with 2 neurons for z_log_sigma
z_log_sigma_hansrandy = Dense(latent_dim, name='z_log_sigma')(x)

# Output: SampleLayer to sample from latent space
z_hansrandy = SampleLayer(name='z_sample')([z_mu_hansrandy, z_log_sigma_hansrandy])

# Build the encoder model
encoder = Model(input_img, z_hansrandy, name='encoder')

# Display encoder summary
print("\n" + "=" * 60)
print("ENCODER SUMMARY")
print("=" * 60)
encoder.summary()

# ------------------------------------------------------------
# Build the Decoder
# ------------------------------------------------------------
# Input: size of latent dimension (2)
decoder_input = Input(shape=(latent_dim,), name='decoder_input')

# Layer 1: Dense layer - neurons = output shape of encoder Layer 4 before flatten
# Encoder Layer 4 output shape is (14, 14, 64), so flattened = 14*14*64 = 12544
x_dec = Dense(14 * 14 * 64, activation='relu', name='dec_dense')(decoder_input)

# Layer 2: Reshape to image dimensions matching encoder Layer 4 output
x_dec = Reshape((14, 14, 64), name='dec_reshape')(x_dec)

# Layer 3: Conv2DTranspose with 32 filters, 3x3, relu, same padding, stride 2x2
x_dec = Conv2DTranspose(32, (3, 3), activation='relu', padding='same',
                         strides=(2, 2), name='dec_convT')(x_dec)

# Layer 4: Conv2D with 1 filter, 3x3, sigmoid activation, same padding
x_dec = Conv2D(1, (3, 3), activation='sigmoid', padding='same', name='dec_output')(x_dec)

# Build the decoder model
decoder_hansrandy = Model(decoder_input, x_dec, name='decoder')

# Display decoder summary
print("\n" + "=" * 60)
print("DECODER SUMMARY")
print("=" * 60)
decoder_hansrandy.summary()

# ------------------------------------------------------------
# Build the full VAE model
# ------------------------------------------------------------
# Connect encoder output (z_hansrandy) to decoder
y = decoder_hansrandy(z_hansrandy)

# Build the VAE model from encoder input to decoder output
vae_hansrandy = Model(input_img, y, name='vae')

# Display VAE summary
print("\n" + "=" * 60)
print("VAE SUMMARY")
print("=" * 60)
vae_hansrandy.summary()

# ============================================================
# Define KL Divergence Loss
# ============================================================
# KL divergence measures how much the learned distribution differs
# from a standard normal distribution N(0,1)
kl_loss = -0.5 * tf.reduce_mean(
    z_mu_hansrandy - tf.square(z_mu_hansrandy) - tf.exp(z_log_sigma_hansrandy) + 1
)

# ============================================================
# Add KL loss to the model
# ============================================================
vae_hansrandy.add_loss(kl_loss)

# ============================================================
# Compile the model
# ============================================================
vae_hansrandy.compile(optimizer='adam', loss='mean_squared_error')
print("\nModel compiled with Adam optimizer and MSE loss.")

# ============================================================
# Train the VAE
# ============================================================
print("\nStarting training...")
history = vae_hansrandy.fit(
    train_hansrandy['images'],
    train_hansrandy['images'],  # Autoencoder: input = target
    epochs=10,
    batch_size=256,
    validation_data=(test_hansrandy['images'], test_hansrandy['images']),
    verbose=1
)
print("Training complete.")

# Plot training loss
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('VAE Training Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig('training_loss.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Generate samples from VAE using decoder
# ============================================================
print("\nGenerating samples from VAE...")

n = 10  # 10x10 grid of samples
figure_size = 28
batch_size = 256

# Use tensorflow_probability to create a normal distribution
norm = tfp.distributions.Normal(0, 1)

# Create grid of values from the latent space using quantiles
grid_x = norm.quantile(np.linspace(0.05, 0.95, n))
grid_y = norm.quantile(np.linspace(0.05, 0.95, n))

# Initialize empty figure canvas
figure = np.zeros((figure_size * n, figure_size * n))

# Generate images for each point in the grid
for i, yi in enumerate(grid_x):
    for j, xi in enumerate(grid_y):
        # Create a latent space sample
        z_sample = np.array([[xi, yi]])
        # Tile to match batch size requirement
        z_sample = np.tile(z_sample, batch_size).reshape(batch_size, 2)
        # Decode the sample to generate an image
        x_decoded = decoder_hansrandy.predict(z_sample, batch_size=batch_size, verbose=0)
        # Take the first decoded image and reshape
        img = x_decoded[0].reshape(figure_size, figure_size)
        # Place image in the figure grid
        figure[i * figure_size: (i + 1) * figure_size,
               j * figure_size: (j + 1) * figure_size] = img

# Display the generated samples
plt.figure(figsize=(20, 20))
plt.imshow(figure, cmap='gray')
plt.title('VAE Generated Samples (10x10 Grid)')
plt.axis('off')
plt.savefig('vae_generated_samples.png', dpi=150, bbox_inches='tight')
plt.show()
print("Generated samples saved to 'vae_generated_samples.png'")

# ============================================================
# Display (plot) the latent space of z_mu of the test dataset
# ============================================================
print("\nVisualizing latent space...")

# Build a model to extract z_mu from encoder
# Using the encoder's input and the z_mu layer output
z_mu_model = Model(input_img, z_mu_hansrandy, name='z_mu_model')

# Predict the latent space representations for test data
z_mu_test = z_mu_model.predict(test_hansrandy['images'], verbose=0)

# Plot the latent space using scatter plot, colored by label
plt.figure(figsize=(12, 10))
scatter = plt.scatter(
    z_mu_test[:, 0],       # First latent dimension
    z_mu_test[:, 1],       # Second latent dimension
    c=test_hansrandy['labels'],  # Color by class label
    cmap='rainbow',
    alpha=0.6,
    s=5
)

# Add colorbar to show label mapping
cbar = plt.colorbar(scatter)
cbar.set_label('Fashion MNIST Labels', fontsize=12)

# Fashion MNIST class names for reference
class_names = [
    '0: T-shirt/top', '1: Trouser', '2: Pullover', '3: Dress',
    '4: Coat', '5: Sandal', '6: Shirt', '7: Sneaker',
    '8: Bag', '9: Ankle boot'
]
cbar.set_ticks(range(10))
cbar.set_ticklabels(class_names)

plt.title('VAE Latent Space Visualization (z_mu) - Test Dataset', fontsize=14)
plt.xlabel('Latent Dimension 1 (z_mu[0])', fontsize=12)
plt.ylabel('Latent Dimension 2 (z_mu[1])', fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig('latent_space_visualization.png', dpi=150, bbox_inches='tight')
plt.show()
print("Latent space visualization saved to 'latent_space_visualization.png'")

print("\n" + "=" * 60)
print("VARIATIONAL AUTOENCODER COMPLETE")
print("=" * 60)

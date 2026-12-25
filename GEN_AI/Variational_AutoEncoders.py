import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers

print("Tensorflow: ", tf.__version__)

# Load MNIST  

(x_train_raw, y_train), (x_test_raw, y_test) = (
        keras.datasets.mnist.load_data()
        )
print(x_train_raw.shape, x_test_raw.shape)

# Inspect the Images and Pixels

plt.imshow(x_train_raw[0], cmap="gray")
plt.title(f"Actual digit: {y_train[0]}")
plt.axis("off")
plt.show()

print(x_train_raw[0])
print(x_train_raw[0].min(), x_train_raw[0].max())

# Normalize and flatten 

x_train = x_train_raw.astype("float32") / 255.0
x_test = x_test_raw.astype("float32") / 255.0
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

print(x_train.shape, x_test.shape)
print(x_train.min(), x_train.max())

plt.imshow(x_train[0].reshape(28,28), cmap="gray")
plt.axis("off")
plt.show()

# Create the Encoder Input and Hidden Layer

latent_dim = 2
encoder_input = keras.Input(shape=(784,))
hidden = layers.Dense(256, activation="relu")(encoder_input)
print(encoder_input.shape, hidden.shape)

# Predict Mean and Log variance

mean = layers.Dense(latent_dim, name="mean")(hidden)
log_var = layers.Dense(latent_dim, name="log_variance")(hidden)
print(mean.shape, log_var.shape)

# Sample and complete the Encoder

class Sampling(layers.Layer):
    def call(self, inputs):
        mean, log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * epsilon

z = Sampling()([mean, log_var])
encoder = keras.Model(encoder_input, [mean, log_var, z],
                      name="encoder")
encoder.summary()

for i in range(3):
    m, v, sample = encoder.predict(x_train[:1], verbose=0)
    print("Mean: ", m, "Log Variance: ", v, "Sample: ", sample)

# Decoder and reconstruction

latent_input = keras.Input(shape=(latent_dim,))
decoder_hidden = layers.Dense(256, activation="relu")(latent_input)
decoder_output = layers.Dense(784, activation="sigmoid")(decoder_hidden)
decoder = keras.Model(latent_input, decoder_output, name="decoder")
decoder.summary()

# Experiment, Generate an image before training

sample_z = np.array([[1.0, 0.5]], dtype="float32")
generated_image = decoder.predict(sample_z, verbose=0)

plt.imshow(generated_image[0].reshape(28, 28),
           cmap="gray", vmin=0, vmax=1)
plt.title("Image Generated before training")
plt.axis("off")
plt.show()

# Understand the Loss Function, Construct the trainable VAE

class VAE(keras.Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.rec_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.loss_tracker, self.rec_tracker, self.kl_tracker]

    def train_step(self, data):
        x, _, _ = keras.utils.unpack_x_y_sample_weight(data)
        with tf.GradientTape() as tape:
            mean, log_var, z = self.encoder(x, training=True)
            reconstruction = self.decoder(z, training=True)
            r = tf.clip_by_value(reconstruction, 1e-7, 1 - 1e-7)
            bce = -(x * tf.math.log(r) +
                    (1 - x) * tf.math.log(1 - r))
            rec = tf.reduce_mean(tf.reduce_sum(bce, axis=1))
            kl = -0.5 * tf.reduce_mean(tf.reduce_sum(
                1 + log_var - tf.square(mean) - tf.exp(log_var),
                axis=1))
            loss = rec + kl
        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        batch_n = tf.cast(tf.shape(x)[0], tf.float32)
        self.loss_tracker.update_state(loss, sample_weight=batch_n)
        self.rec_tracker.update_state(rec, sample_weight=batch_n)
        self.kl_tracker.update_state(kl, sample_weight=batch_n)
        return {m.name: m.result() for m in self.metrics}


vae = VAE(encoder, decoder)
print("VAE Model Created Successfully!")

# Complie and train


vae.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001))
history = vae.fit(x_train, epochs=10, batch_size=128, shuffle=True)
print("VAE Training Completed Successfully!")


plt.plot(history.history["loss"], label="Total loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Generate an Image after Training

generated_image = decoder.predict(sample_z, verbose=0)
plt.imshow(generated_image[0].reshape(28, 28),
           cmap="gray", vmin=0, vmax=1)
plt.title("Image Generated After Training")
plt.axis("off")
plt.show()

# Generate ten new images

random_vectors = np.random.normal(0, 1, (10, latent_dim))
new_images = decoder.predict(random_vectors.astype("float32"), verbose=0)
plt.figure(figsize=(15, 3))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    plt.imshow(new_images[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
    plt.axis("off")
    plt.show()

# Compare Original and reconstructed images

original_images = x_test[:10]
_, _, z_values = encoder.predict(original_images, verbose=0)
reconstructed = decoder.predict(z_values, verbose=0)
plt.figure(figsize=(15, 4))
for i in range(10):
    plt.subplot(2, 10, i + 1)
    plt.imshow(original_images[i].reshape(28, 28), cmap="gray")
    plt.axis("off")
    plt.subplot(2, 10, i + 11)
    plt.imshow(reconstructed[i].reshape(28, 28), cmap="gray")
    plt.axis("off")

plt.suptitle("Original vs Reconstructed Images")
plt.show()

# Visualize Latent Space 


z_mean, _, _ = encoder.predict(x_test, verbose=0)
plt.figure(figsize=(9, 7))
plt.scatter(z_mean[:, 0], z_mean[:, 1], c=y_test,
            cmap="tab10", s=5, vmin=-0.5, vmax=9.5)
plt.colorbar(ticks=range(10))
plt.xlabel("Latent dimension 1")
plt.ylabel("Latent dimension 2")
plt.title("VAE Latent Space")
plt.show()

# Generate a Latent Space manifold


n = 15
figure = np.zeros((n * 28, n * 28))
grid_x = np.linspace(-3, 3, n)
grid_y = np.linspace(-3, 3, n)[::-1]
points = np.array([[x, y] for y in grid_y for x in grid_x],
                  dtype="float32")
images = decoder.predict(points, verbose=0)
for i in range(n):
    for j in range(n):
        figure[i*28:(i+1)*28, j*28:(j+1)*28] = (
          images[i*n+j].reshape(28, 28))

plt.figure(figsize=(10, 10))
plt.imshow(figure, cmap="gray", vmin=0, vmax=1)
plt.axis("off")
plt.show()

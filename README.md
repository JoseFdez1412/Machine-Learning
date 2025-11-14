# Fashion-MNIST GAN (TensorFlow 2.10)

This project implements a simple Generative Adversarial Network (GAN) in TensorFlow/Keras to generate grayscale images of clothing items based on the Fashion-MNIST dataset.

The code:

Loads and preprocesses Fashion-MNIST.

Builds a generator and a discriminator using convolutional neural networks.

Trains a custom GAN model using a subclassed tf.keras.Model and a manual train_step.

Generates new clothing images from random noise.

Saves and reloads the trained models.

1. Project Structure

Typical minimal structure for this project:

.
├─ gan_fashion_mnist.py        # Main script / notebook code
├─ generated_images/           # Generated samples after training
├─ images/                     # (Optional) Samples saved during training via callbacks
├─ checkpoints/                # (Optional) Saved generator/discriminator checkpoints
├─ generator.h5                # Saved generator model (after training)
├─ discriminator.h5            # Saved discriminator model (after training)
└─ README.md                   # This file


If you are working in a Jupyter notebook, the code blocks in the notebook correspond to the sections described here.

2. Requirements

Python: 3.8+ (3.9/3.10 also work in many setups)

TensorFlow: 2.10.x (GPU-enabled if possible)

Other Python packages:

numpy

matplotlib

tensorflow (includes Keras)

(Optional) jupyter / notebook

Example installation (inside a virtualenv or conda env):

pip install "tensorflow==2.10.1" matplotlib


Note: This project intentionally avoids tensorflow_datasets to prevent dependency issues on some Windows setups and uses keras.datasets.fashion_mnist instead.

3. How It Works (High-Level)
3.1 Data loading & preprocessing

Uses keras.datasets.fashion_mnist to load 60,000 training images (28×28, grayscale).

Adds a channel dimension → shape (60000, 28, 28, 1).

Normalizes images to [0, 1] using a tf.data.Dataset pipeline:

from_tensor_slices

map for normalization

cache

shuffle

batch

prefetch

3.2 Generator

Input: 128-dimensional random noise vector (latent_dim = 128).

Dense layer → reshaped to (7, 7, 128).

Two upsampling blocks:

UpSampling2D → doubles spatial resolution (7→14→28).

Conv2D + LeakyReLU for learned upsampling and detail creation.

Additional Conv2D layers refine details at 28×28.

Final Conv2D with 1 filter + sigmoid → output image (28, 28, 1) in [0, 1].

3.3 Discriminator

Input: real or generated image (28, 28, 1).

Stack of Conv2D + LeakyReLU + Dropout blocks with increasing filters:

32 → 64 → 128 → 256 filters.

Flatten + Dense(1, sigmoid) outputs a single probability of “fake vs real”.

3.4 Training Loop

Uses a custom subclassed model FashionGAN(Model) with a manual train_step:

Step 1 – Train Discriminator (D):

Generate fake images from random noise using the generator.

Compute predictions on real and fake images.

Build labels (0 for real, 1 for fake) and apply noisy labels (label smoothing).

Compute d_loss (binary crossentropy) and update discriminator weights.

Step 2 – Train Generator (G):

Generate fake images from random noise.

Pass them through the (frozen) discriminator.

Compute g_loss (trying to fool the discriminator, i.e. making D predict “real”).

Update generator weights.

Optimizers:

Adam with small learning rates (e.g. 1e-4 for G, 1e-5 for D).

Losses:

BinaryCrossentropy for both G and D.

3.5 Saving & Testing

After training, the script:

Generates a batch of random images and visualizes them in a 4×4 grid.

Saves images under generated_images/.

Saves generator.h5 and discriminator.h5.

Includes an example of loading the saved models with load_model and generating images again for testing.

4. Running the Project

You can run this as a Python script:

python gan_fashion_mnist.py


Or copy the code into a Jupyter notebook and execute each section/cell in order.

5. Training Configuration

Key hyperparameters defined in the code:

latent_dim = 128

batch_size = 128

epochs = 200 (configured in the fashgan.fit(...) call)

g_opt = Adam(learning_rate=1e-4)

d_opt = Adam(learning_rate=1e-5)

You can tune:

Number of epochs (recommendation: 2000)

Learning rates

Batch size

Architecture depth/width for both generator and discriminator

6. Outputs

After a full run, you should obtain:

generated_images/ with several .png images generated from random noise.

generator.h5 and discriminator.h5 (full models) saved in the project root.

Optional: additional grids or checkpoints if you add callbacks (e.g. model monitor, checkpoints).

7. Extending the Project

Possible next steps:

Replace Fashion-MNIST with your own clothing images (after preprocessing them to 28×28 or 64×64).

Add a monitoring callback to save sample images at the end of each epoch.

Experiment with:

Conv2DTranspose instead of UpSampling2D + Conv2D.

Different loss functions (e.g. Wasserstein GAN).

Conditional GANs (cGAN), where label information (e.g. clothing type) is used as additional input to G and D.

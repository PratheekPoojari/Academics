import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in Grayscale
img = cv2.imread(r"/mnt/DATA/Academics/dark.jpg", 0)

# Normalize image (0 to 1)
img_norm = img / 255.0

gamma_values = [0.5, 1.0, 2.0]

plt.figure(figsize = (15, 5))

plt.subplot(1, 4, 1)
plt.imshow(img, cmap = 'gray')
plt.title("Original Image")
plt.axis("Off")

for i, gamma in enumerate(gamma_values):
    power = np.power(img_norm, gamma)
    power = np.uint8(power * 255)

    plt.subplot(1, 4, i+2)
    plt.imshow(power, cmap = 'gray')
    plt.title(f"Gamma = {gamma}")
    plt.axis("off")

plt.tight_layout()
plt.show()

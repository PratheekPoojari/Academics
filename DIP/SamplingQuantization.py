import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread(r"/mnt/DATA/Academics/clg_logo.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

plt.imshow(img)
plt.title("Original Image")
plt.axis("off")
plt.show(block = False)

height, width = img.shape[:2]
resized_img = cv2.resize(img, (width // 2, height // 2))

plt.figure()
plt.imshow(resized_img)
plt.title("Resized Image(50%)")
plt.axis("off")
plt.show(block = False)

gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
plt.figure()
plt.imshow(gray, cmap = 'gray')
plt.title("Grayscale Image")
plt.axis("off")
plt.show(block = False)

levels = 16
quantized = np.floor(gray / (256 / levels)) * (256 / levels)
quantized = quantized.astype(np.uint8)

plt.figure()
plt.imshow(quantized, cmap = 'gray')
plt.title("Quantized Image (16 Gray levels)")
plt.axis("off")
plt.show(block = False)

plt.figure(figsize = (12, 4))

plt.subplot(1, 3, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(resized_img)
plt.title("Resized Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(quantized, cmap = 'gray')
plt.title("Quantized")
plt.axis("off")

plt.show()

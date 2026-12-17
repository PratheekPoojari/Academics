import cv2
import numpy as np
import matplotlib.pyplot as plt

# Ready grayscale image
img = cv2.imread(r"/mnt/DATA/Academics/street.jpg", 0)

# Apply Mean Filter
mean = cv2.blur(img, (3, 3))

# Apply  Median Filter
median = cv2.medianBlur(img, 3)

# Display Results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mean, cmap='gray')
plt.title("Mean Filter")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(median, cmap='gray')
plt.title("Median Filter")
plt.axis("off")

plt.show()

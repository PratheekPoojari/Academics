import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in Grayscale
img = cv2.imread(r"/mnt/DATA/Academics/dark.jpg", 0)

# Convert image to float
img = img.astype(np.float32)

# Scaling Constant
c = 255 / np.log(1 + np.max(img))

# Log Transformation
log_image = c * np.log(1 + img)

log_image = np.array(log_image, dtype = np.uint8)

# Display
plt.figure(figsize = (10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap = 'gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(log_image, cmap = 'gray')
plt.title("Log Transformation")
plt.axis("off")

plt.show()

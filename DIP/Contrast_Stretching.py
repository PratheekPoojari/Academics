import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read Grayscale Image.
img = cv2.imread(r"/mnt/DATA/Academics/house.jpg", 0)

# Find minimum and maximum intensity
r_min = np.min(img)
r_max = np.max(img)

print(f"Minimum Intensity: {r_min}")
print(f"Maximum Intensity: {r_max}")

# Apply contrast stretching
stretched = (img - r_min) / (r_max - r_min) * 255

# Convert to uint8
stretched = np.uint8(stretched)

# Find minimum and maximum intensity
r_min1 = np.min(stretched)
r_max1 = np.max(stretched)

print(f"New Minimum Intensity: {r_min1}")
print(f"New Maximum Intensity: {r_max1}")

# Display Images
plt.figure(figsize=(12,5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Low-Contrast Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(stretched, cmap="gray")
plt.title("Contrast Stretched Image")
plt.axis("off")

plt.show()

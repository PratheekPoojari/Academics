import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image in grayscale
img = cv2.imread(r"/mnt/DATA/Academics/street.jpg", 0)

# Step 2: Apply Laplacian filter
laplacian = cv2.Laplacian(img, cv2.CV_64F)

# Step 3: Convert Laplacian result to 8-bit for display
laplacian_abs = cv2.convertScaleAbs(laplacian)

# Step 4: Sharpen the image
sharpened = img.astype(np.float64) + laplacian

# Step 5: Keep pixel values within 0-255
sharpened = np.clip(sharpened, 0, 255)

# Step 6: Convert to uint8
sharpened = np.uint8(sharpened)

# Step 7: Display the results
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(laplacian_abs, cmap='gray')
plt.title("Laplacian Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(sharpened, cmap='gray')
plt.title("Sharpened Image")
plt.axis("off")

plt.tight_layout()
plt.show()

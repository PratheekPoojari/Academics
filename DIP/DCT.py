# Import the required libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# Read image in grayscale
img = cv2.imread(r"/mnt/DATA/Academics/swallow.jpg", 0)

# Pad image to optimal DFT size
rows, cols = img.shape
optimal_rows = cv2.getOptimalDFTSize(rows)
optimal_cols = cv2.getOptimalDFTSize(cols)
print(optimal_rows % 2, optimal_cols % 2)
padded = cv2.copyMakeBorder(img, 0, optimal_rows - rows, 0, optimal_cols - cols, cv2.BORDER_CONSTANT, value=0)

# Convert to float32
img_float = np.float32(padded)

# Time Taken
t0 = time.time()

# Apply DCT
dct = cv2.dct(img_float)

# Display DCT Co-efficients
dct_display = np.log(np.abs(dct) + 1)

# Reconstruct image using DCT
reconstructed = cv2.idct(dct)

# Convert back to uint8
reconstructed = np.uint8(reconstructed)

print(f"Compute Time: {time.time() - t0:.3f}s")

# Display
plt.figure(figsize = (15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap = 'gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(dct_display, cmap = 'gray')
plt.title("DCT Co-efficients")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(reconstructed, cmap = 'gray')
plt.title("Reconstructed Image")
plt.axis("off")

plt.show()

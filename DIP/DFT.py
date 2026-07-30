# Import required libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# Read image in grayscale
img = cv2.imread(r"/mnt/DATA/Academics/vertical_stripes.jpg", 0)

# Print Image shape and Optimal shape
#print("Image shape:", img.shape)
#print("Optimal size:", cv2.getOptimalDFTSize(img.shape[0]), cv2.getOptimalDFTSize(img.shape[1]))

# Pad image to optimal DFT size
rows, cols = img.shape
optimal_rows = cv2.getOptimalDFTSize(rows)
optimal_cols = cv2.getOptimalDFTSize(cols)
padded = cv2.copyMakeBorder(img, 0, optimal_rows - rows, 0, optimal_cols - cols, cv2.BORDER_CONSTANT, value=0)

# Convert image to float
img_float = np.float32(padded)

# Time Taken 
t0 = time.time()

# Apply DFT
dft = cv2.dft(img_float, flags = cv2.DFT_COMPLEX_OUTPUT)

print(f"Compute time: {time.time() - t0:.3f}s")

# Calculate Magnitude Spectrum
magnitude = cv2.magnitude(dft[:,:,0], dft[:,:,1])

# Apply Logarithm for better visualization
magnitude = np.log(magnitude + 1)

# Shift zero frequency to centre
dft_shift = np.fft.fftshift(dft)

# Calculate Magnitude Spectrum
magnitude1 = cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1])

# Apply Logarithm for better visualization
magnitude1 = np.log(magnitude1 + 1)

# Display images
plt.figure(figsize = (10, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap = 'gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(magnitude, cmap = 'gray')
plt.title("Frequency Spectrum without FFT")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(magnitude1, cmap = 'gray')
plt.axis("off")

plt.show()

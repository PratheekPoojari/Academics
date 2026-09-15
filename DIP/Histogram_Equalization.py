import cv2
import matplotlib.pyplot as plt

# Read image 
img = cv2.imread(r"/mnt/DATA/Academics/bright.jpg", 0)

# Calculate Original Histogram
hist_original = cv2.calcHist(
        [img],
        [0],
        None,
        [256],
        [0, 256]
)

# Histogram Equalization
equalized = cv2.equalizeHist(img)

hist_equalized = cv2.calcHist(
        [equalized],
        [0],
        None,
        [256],
        [0, 256]
)

# Get histogram values as integers 
original_values = hist_original.flatten().astype(int)
equalized_values = hist_equalized.flatten().astype(int)

# Display pixel count for each intensity
print("Intensity:\tOriginal Pixels\tEqualized Pixels")
print("-" * 50)

for intensity in range(256):
    print(f"{intensity}\t\t{original_values[intensity]}\t\t{equalized_values[intensity]}")

# Display Images
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.plot(hist_original)
plt.title("Original Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixel")
plt.xlim([0, 256])

plt.subplot(2, 2, 3)
plt.imshow(equalized, cmap="gray")
plt.title("Histogram Equalized Image")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.plot(hist_equalized)
plt.title("Equalized Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")
plt.xlim([0, 256])

plt.tight_layout()
plt.show()

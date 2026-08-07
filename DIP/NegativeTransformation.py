import cv2
import matplotlib.pyplot as plt

# Read Grayscale image
img = cv2.imread(r"/mnt/DATA/Academics/parrot.jpg", 0)

# Image Negative
negative = 255 - img

# Display
plt.figure(figsize = (10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap = 'gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(negative, cmap = 'gray')
plt.title("Negative Image")
plt.axis("off")

plt.show()

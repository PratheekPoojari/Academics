# Import the required libraries
import cv2
import matplotlib.pyplot as plt
import sys
import time

# Time Taken
t0 = time.time()

# Read the image
img1 = cv2.imread(r"/mnt/DATA/Academics/forest.jpg")
img2 = cv2.imread(r"/mnt/DATA/Academics/sky.png")

# To check if images are read
if img1 is None:
    print("forest.jpg not found")
    sys.exit(0)
if img2 is None:
    print("sky.png not found")
    sys.exit(0)

# Resize img2 to the size of img1
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# Perform Addition operation
add_result = cv2.add(img1, img2)

# Perform Subtraction operation
sub_result = cv2.subtract(img1, img2)

# Calculate Mean of both images
print("Image 1 Mean: ", cv2.mean(img1))
print("Image 2 Mean: ", cv2.mean(img2))

print(f"Compute Time: {time.time() - t0:.3f}s")

# Display
plt.figure(figsize = (10, 10))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
plt.title("Image 1")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
plt.title("Image 2")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(cv2.cvtColor(add_result, cv2.COLOR_BGR2RGB))
plt.title("Added Image")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(cv2.cvtColor(sub_result, cv2.COLOR_BGR2RGB))
plt.title("Subtracted Image")
plt.axis("off")

plt.show()


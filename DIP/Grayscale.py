import cv2
import matplotlib.pyplot as plt

image = cv2.imread(r"/mnt/DATA/Academics/clg_logo.jpg")

print(image.shape)

img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(img_rgb)
plt.title("Color Image")
plt.axis("off")
plt.show(block = False) # makes it so that both color and grayscale images are displayed simultaneuosly.
                        # else, the grayscale image won't be displayed until the color image window is closed.

gray = cv2.imread(r"/mnt/DATA/Academics/clg_logo.jpg", 0)

plt.figure() # makes it so that the grayscale image is a complete new figure, else without it,
             # the grayscale would have been drawn on top of the same one.
plt.imshow(gray, cmap = "gray")
plt.title("Grayscale Image")
plt.axis("off")
plt.show()

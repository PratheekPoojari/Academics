# Step 1: Import required Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.mixture import GaussianMixture

# Step 2: Load iris dataset
iris = load_iris()

# Use only first two features
x = iris.data[:, :2]

# Before GMM
plt.figure(figsize = (15, 4))

plt.subplot(1, 3, 1)
plt.scatter(x[:,0], x[:,1], color = 'black')
plt.title("Before GMM\n (Mixed Data)")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

# Initial Random Clusters
np.random.seed(42)

# Randomly assign every point to Blue or Red
random_clusters = np.random.randint(0, 2, len(x))
colors = ['blue', 'red']
plt.subplot(1, 3, 2)

for i in range(len(x)):
    plt.scatter(
            x[i,0],
            x[i,1],
            color = colors[random_clusters[i]]
)

plt.title("Initial Random Assignment")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

# Apply GMM
gmm = GaussianMixture(
        n_components = 2,
        random_state = 42
)

gmm.fit(x)

clusters = gmm.predict(x)

# Final Clusters after convergence
plt.subplot(1, 3, 3)

for i in range(len(x)):
    plt.scatter(
            x[i,0],
            x[i,1],
            color = colors[clusters[i]]
)

# Plot gaussian Means
plt.scatter(
        gmm.means_[:,0],
        gmm.means_[:,1],
        marker = 'x',
        s = 200,
        color = 'black',
        label = "Gaussian Means"
)

plt.title("After GMM\n(Converged Clusters)")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.legend()

plt.tight_layout()
plt.show()

# Print results

print("Converged: ", gmm.converged_)
print("\n Gaussian Means")
print(gmm.means_)
print("\nResponsibilities(First 10 Points)")
print(gmm.predict_proba(x)[:10])

# Step 1: Import required Libraries

from scipy.spatial.distance import euclidean
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, euclidean_distances

# Step 2: Load the iris dataset 
iris = load_iris()
x = iris.data
y = iris.target

# Step 3: Split the dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42)

# STep 4: Create KNN using Euclidean Distance
knn_euclidean = KNeighborsClassifier(
                n_neighbors = 5,
                metric = 'euclidean'
)

# Step 5: Train the Euclidean Model
knn_euclidean.fit(x_train, y_train)

# Step 6: Predict using Euclidean distance
euclidean_pred = knn_euclidean.predict(x_test)

# Step 7: Calculate Euclidean Accuracy
euclidean_accuracy = accuracy_score(y_test, euclidean_pred)
print("Euclidean Distance Accuracy: ", euclidean_accuracy)

# Step 8: Create KNN Manhattan distance
knn_manhattan = KNeighborsClassifier(
                n_neighbors = 5,
                metric = 'manhattan'
)

# Step 9: Train the Manhattan Model
knn_manhattan.fit(x_train, y_train)

# Step 10: Predict using Manhattan Distance
manhattan_pred = knn_manhattan.predict(x_test)

# Step 11: Calculate Manhattan Accuracy
manhattan_accuracy = accuracy_score(y_test, manhattan_pred)
print("Manhattan Distance Accuracy: ", manhattan_accuracy)

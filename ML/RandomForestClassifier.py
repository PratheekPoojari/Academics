# Step 1: Import Required libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load the iris dataset
iris = load_iris()
x = iris.data
y = iris.target

# Step 3: Split the dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42)

# Step 4: Create the Random Forest Classifier
rf = RandomForestClassifier(
        n_estimators = 10,
        random_state = 42
)

# Step 5: Train the model
rf.fit(x_train, y_train)

# Step 6: Predict the test Data
y_pred = rf.predict(x_test)

# Step 7: Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Random Forest Accuracy: ", accuracy)

# Step 8: Display Feature Importance
print("\nFeature Importance")
for feature, importance in zip(iris.feature_names, rf.feature_importances_):
    print(feature, ":", round(importance, 3))

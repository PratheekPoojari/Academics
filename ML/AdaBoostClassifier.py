# Step 1: Import required Libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load the iris dataset
iris = load_iris()
x = iris.data
y = iris.target

# Step 3: Split the dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42)

# Step 4: Create a decison tree classifier
dt = DecisionTreeClassifier(random_state = 42)

# Step 5: train the decision tree
dt.fit(x_train, y_train)

# Step 6: Predict using decision tree
dt_pred = dt.predict(x_test)

# Step 7: Calculate decision tree accuracy
dt_accuracy = accuracy_score(y_test, dt_pred)
print("Decision Tree Accuracy: ", dt_accuracy)

# Step 8: Create AdaBoost Classifier
ada = AdaBoostClassifier(
        n_estimators = 50,
        random_state = 42
)

# Step 9: Train AdaBoost Classifier
ada.fit(x_train, y_train)

# Step 10: Predict using AdaBoost
ada_pred = ada.predict(x_test)

# Step 11: Calculate AdaBoost Accuracy
ada_accuracy = accuracy_score(y_test, ada_pred)
print("Ada Boost Accuracy: ", ada_accuracy)

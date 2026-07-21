# Step 1: Import Required Libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load the iris dataset
iris = load_iris()
x = iris.data       #Input Features
y = iris.target     #Output Labels

#Step 3: split the dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42)

#Step 4: Create a Decision Tree
dt = DecisionTreeClassifier()

#Step 5: Create the Bagging Classifier
bagging = BaggingClassifier(
        estimator = dt,
        n_estimators = 10,
        random_state = 42
)

#Step 6: Train the model
bagging.fit(x_train, y_train)

#Step 7: Make prediction
y_pred = bagging.predict(x_test)

#Step 8: Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

#Step 9: Display the accuracy
print("Bagging Classifier Accuracy: ", accuracy)

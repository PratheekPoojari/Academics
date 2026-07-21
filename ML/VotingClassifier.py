from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

# Load wine dataset
wine = load_wine()
x = wine.data
y = wine.target

# Split dataset into training and testing sets.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state = 42)

# Create individual Classifiers
dt = DecisionTreeClassifier(random_state = 42)
knn = KNeighborsClassifier(n_neighbors = 5)
nb = GaussianNB()

#Train individual classifiers
dt.fit(x_train, y_train)
knn.fit(x_train, y_train)
nb.fit(x_train, y_train)

# Predictions
dt_pred = dt.predict(x_test)
knn_pred = knn.predict(x_test)
nb_pred = nb.predict(x_test)

# Accuracy of individual classifiers
print("Decision Tree Accuracy: ", accuracy_score(y_test, dt_pred))
print("KNN Accuracy: ", accuracy_score(y_test, knn_pred))
print("Naive Bayes Accuracy: ", accuracy_score(y_test, nb_pred))

# Create Voting Classifiers(Hard Voting)
voting_clf = VotingClassifier(
        estimators = [
            ('dt', dt),
            ('knn', knn),
            ('nb', nb)
        ],
        voting = 'hard'
)

# Train Voting Classifier
voting_clf.fit(x_train, y_train)

# Predict using voting classfier
voting_pred = voting_clf.predict(x_test)

# Accuracy of Voting Classifier
print("Voting Classifier Accuracy: ", accuracy_score(y_test, voting_pred))

print("Decision Tree Accuracy: ", accuracy_score(y_test, dt_pred))
print("KNN Accuracy: ", accuracy_score(y_test, knn_pred))
print("Naive Bayes Accuracy: ", accuracy_score(y_test, nb_pred))
print("Voting Classifier Accuracy: ", accuracy_score(y_test, voting_pred))

# Compare Predictions
print("\nActual Labels: ", y_test[:10])
print("Decision Tree: ", dt_pred[:10])
print("KNN: ", knn_pred[:10])
print("Naive Bayes: ", nb_pred[:10])
print("Voting Classifier: ", voting_pred[:10])

# Find the best performing model
dt_acc = accuracy_score(y_test, dt_pred)
knn_acc = accuracy_score(y_test, knn_pred)
nb_acc = accuracy_score(y_test, nb_pred)
voting_acc = accuracy_score(y_test, voting_pred)

accuracy = {
        "Decision Tree ": dt_acc,
        "KNN ": knn_acc,
        "Naive Bayes ": nb_acc,
        "Voting Classifier ": voting_acc
}

best_model = max(accuracy, key = accuracy.get)

print("\nBest Performing model: ", best_model)
print("Accuracy: ", accuracy[best_model])


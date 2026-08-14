import numpy as np
from sklearn.linear_model import Perceptron

# Training Inputs
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

# AND Training
AND = [0, 0, 0, 1]

model = Perceptron()
model.fit(X, AND)

# Test Input
test = np.array([[1, 1]])

print(f"AND Gate Test Output: {model.predict(test)}")

# OR Training
OR = [0, 1, 1, 1]

model = Perceptron()
model.fit(X, OR)

# Test Input
test = np.array([[0, 1]])

print(f"OR Gate Test Output: {model.predict(test)}")

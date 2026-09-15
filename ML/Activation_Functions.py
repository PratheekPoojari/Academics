import numpy as np
import matplotlib.pyplot as plt

# Activation Fucntion -> Output Range -> Main Use -> Features

# Program to Demonstrate and Compare Sigmoid, Tanh and ReLU Activation Functions.

# Sigmoid Activation Function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Tanh Activation Function
def tanh(x):
    return np.tanh(x)

# ReLU Activation Function
def relu(x):
    return np.maximum(0, x)

# Generate input values
x = np.linspace(-10, 10, 100)

# Calculate Output Values
sigmoid_output = sigmoid(x)
tanh_output = tanh(x)
relu_output = relu(x)

# Plot all 3 Activation Functions
plt.figure(figsize=(10, 6))
plt.plot(x, sigmoid_output, label="Sigmoid")
plt.plot(x, tanh_output, label="Tanh")
plt.plot(x, relu_output, label="ReLU")

# Add Title and Labels
plt.title("Comparision of Activation Functions")
plt.xlabel("Input(x)")
plt.ylabel("Output")

# Display Grid and Legend
plt.grid(True)
plt.legend()

# Display the Graph
plt.show()

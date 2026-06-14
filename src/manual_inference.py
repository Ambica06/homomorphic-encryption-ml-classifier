import torch
import numpy as np
from src.baseline.utils import load_har_dataset
from src.baseline.model import HARNet

def square(x):
    return x*x

def manual_forward(x, weights):
    W1 = weights["network.0.weight"].numpy()
    b1 = weights["network.0.bias"].numpy()

    W2 = weights["network.2.weight"].numpy()
    b2 = weights["network.2.bias"].numpy()

    W3 = weights["network.4.weight"].numpy()
    b3 = weights["network.4.bias"].numpy()

    z1 = np.dot(W1, x) + b1
    a1 = square(z1)

    z2 = np.dot(W2, a1) + b2
    a2 = square(z2)

    z3 = np.dot(W3, a2) + b3

    return z3

X_train, y_train, X_test, y_test = load_har_dataset()

model = HARNet()
model.load_state_dict(torch.load("har_plain_model.pth"))
model.eval()

weights = model.state_dict()

correct = 0

for i in range(len(X_test)):
    scores = manual_forward(X_test[i], weights)
    pred = np.argmax(scores)

    if pred == y_test[i]:
        correct += 1
accuracy = correct / len(X_test)

print("Manual plaintext inference accuracy:", accuracy)
import torch
import numpy as np
import tenseal as ts

from src.baseline.utils import load_har_dataset
from src.baseline.model import HARNet
from src.he_setup import create_context

X_train, y_train, X_test, y_test = load_har_dataset()

model = HARNet()
model.load_state_dict(torch.load("har_plain_model.pth"))
model.eval()

weights = model.state_dict()

W1 = weights["network.0.weight"].numpy()
b1 = weights["network.0.bias"].numpy()

sample = X_test[0]

context = create_context()
enc_sample = ts.ckks_vector(context, sample)

plain_z1 = np.dot(W1, sample) + b1
plain_a1 = plain_z1 * plain_z1

encrypted_a1 = []

for i in range(W1.shape[0]):
    enc_neuron = enc_sample.dot(W1[i]) + [b1[i]]
    encrypted_a1.append(enc_neuron * enc_neuron)

decrypted_a1 = np.array([
    enc_value.decrypt()[0]
    for enc_value in encrypted_a1
])

print("Plain a1 first 5:")
print(plain_a1[:5])

print("\nDecrypted a1 first 5:")
print(decrypted_a1[:5])

print("\nMax difference:")
print(np.max(np.abs(plain_a1 - decrypted_a1)))
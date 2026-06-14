import torch
import numpy as np

from src.baseline.utils import load_har_dataset
from src.baseline.model import HARNet
from src.he_setup import create_context
from src.scalar_ckks.he_nn import (
    encrypt_input,
    encrypted_linear_layer,
    decrypt_vector,
    encrypted_square_activation
)

X_train, y_train, X_test, y_test = load_har_dataset()

model = HARNet()
model.load_state_dict(torch.load("har_plain_model.pth"))
model.eval()

weights = model.state_dict()

W1 = weights["network.0.weight"].numpy()
b1 = weights["network.0.bias"].numpy()

W2 = weights["network.2.weight"].numpy()
b2 = weights["network.2.bias"].numpy()

W3 = weights["network.4.weight"].numpy()
b3 = weights["network.4.bias"].numpy()

num_samples = 5
matches = 0

context = create_context()

for i in range(num_samples):
    sample = X_test[i]

    plain_z1 = np.dot(W1, sample) + b1
    plain_a1 = plain_z1 * plain_z1

    plain_z2 = np.dot(W2, plain_a1) + b2
    plain_a2 = plain_z2 * plain_z2

    plain_output = np.dot(W3, plain_a2) + b3

    plain_pred = np.argmax(plain_output)

    enc_x = encrypt_input(context, sample)

    enc_z1 = encrypted_linear_layer(enc_x, W1, b1)
    enc_a1 = encrypted_square_activation(enc_z1)

    enc_z2 = encrypted_linear_layer(enc_a1, W2, b2)
    enc_a2 = encrypted_square_activation(enc_z2)

    enc_output = encrypted_linear_layer(enc_a2, W3, b3)
    dec_output = np.array(decrypt_vector(enc_output))

    enc_pred = np.argmax(dec_output)

    if plain_pred == enc_pred:
        matches += 1

print("Prediction agreement rate:", matches/num_samples)
print("Matches:", matches)
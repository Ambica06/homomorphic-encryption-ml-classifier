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

sample = X_test[0].flatten().tolist()

context = create_context()
enc_sample = ts.ckks_vector(context, sample)

neuron_weights = W1[0]
neuron_bias = b1[0]

plain_result = np.dot(neuron_weights, sample) + [neuron_bias]
print("Plain result:", plain_result)

enc_result = enc_sample.dot(neuron_weights) + [neuron_bias]
decrypted_result = enc_result.decrypt()[0]

print("Encrypted result:", decrypted_result)
print("Difference:", abs(plain_result - decrypted_result))
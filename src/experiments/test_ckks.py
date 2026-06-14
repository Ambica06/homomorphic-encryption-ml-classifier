import tenseal as ts
from src.he_setup import create_context
from src.baseline.utils import load_har_dataset

context = create_context()
X_train, X_test, y_train, y_test = load_har_dataset()

sample = X_test[0].flatten().tolist()
enc_sample = ts.ckks_vector(context, sample)

recovered = enc_sample.decrypt()

print(sample[:5])
print(recovered[:5])
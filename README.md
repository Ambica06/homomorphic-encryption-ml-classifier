# Privacy-Preserving Human Activity Recognition Using Homomorphic Encryption

## Overview

Machine learning models are increasingly deployed as cloud-hosted services. While this allows users to leverage powerful computational resources and pretrained models, it also requires users to reveal potentially sensitive input data to the service provider.

This project investigates whether machine learning inference can be performed directly on encrypted data using Homomorphic Encryption (HE). Specifically, we implement a privacy-preserving Human Activity Recognition (HAR) system in which a client can obtain activity predictions from a cloud-hosted neural network without revealing their sensor data to the cloud provider.

The project combines a neural network classifier with the CKKS homomorphic encryption scheme to enable encrypted inference over real-valued sensor features.

---

# Problem Statement

Consider the following scenario:

* Alice owns a private sensor data sample.
* Carol owns a trained machine learning model hosted in the cloud.
* Alice wants Carol to classify her data.
* Alice does not want Carol to learn anything about her input.

Traditional machine learning inference requires Alice to send her data in plaintext to Carol. In this project, Alice encrypts her data before transmission, allowing Carol to perform inference directly on ciphertexts.

The objective is to evaluate the feasibility, correctness, and performance of homomorphic machine learning inference.

---

# Dataset

The project uses the Human Activity Recognition (HAR) Using Smartphones dataset from the UCI Machine Learning Repository.

The dataset contains measurements collected from smartphone accelerometer and gyroscope sensors and consists of six activity classes:

* Walking
* Walking Upstairs
* Walking Downstairs
* Sitting
* Standing
* Laying

Each sample contains 561 numerical features derived from sensor signals.

This dataset was selected because:

* It is a realistic classification problem.
* It contains multiple activity classes.
* Sensor data is privacy-sensitive.
* The feature representation is suitable for homomorphic evaluation.

---

# Machine Learning Model

A fully connected neural network was implemented for activity classification.

## Architecture

Input Layer

```text
561 features
```

Hidden Layer 1

```text
64 neurons
```

Activation Function

```text
Square Activation
f(x) = x²
```

Hidden Layer 2

```text
32 neurons
```

Activation Function

```text
Square Activation
f(x) = x²
```

Output Layer

```text
6 neurons
```

corresponding to the six activity classes.

## Why Square Activation?

Traditional neural networks frequently use ReLU or sigmoid activations. However, these functions require operations such as comparison or exponentiation that are difficult to evaluate efficiently under homomorphic encryption.

To make the network compatible with homomorphic evaluation, ReLU was replaced with a polynomial activation:

```text
f(x) = x²
```

Polynomial activations can be evaluated using only additions and multiplications, which are naturally supported by homomorphic encryption schemes.

---

# Homomorphic Encryption Scheme

The project uses the CKKS homomorphic encryption scheme.

CKKS was selected because:

* It supports arithmetic on real-valued numbers.
* Neural network weights and inputs are floating-point values.
* It supports vectorized SIMD-style computation.
* It is widely used for privacy-preserving machine learning inference.

The implementation uses the TenSEAL library.

---

# System Architecture

The system consists of two parties:

## Alice (Client)

Responsibilities:

* Generate encryption keys.
* Encrypt activity feature vectors.
* Send encrypted data to Carol.
* Decrypt prediction results.

## Carol (Cloud Server)

Responsibilities:

* Train and store the neural network model.
* Receive encrypted inputs.
* Evaluate the neural network directly on ciphertexts.
* Return encrypted prediction scores.

Carol never observes Alice's plaintext sensor data.

---

# Workflow

## Step 1: Model Training

Carol trains the neural network on the HAR dataset using plaintext training data.

The resulting model parameters consist of:

```text
W1, b1
W2, b2
W3, b3
```

which represent the weights and biases of the network.

---

## Step 2: Input Encryption

Alice selects a test sample:

```text
x ∈ R^561
```

and encrypts the feature vector using CKKS.

The encrypted sample is sent to Carol.

---

## Step 3: Encrypted Inference

Carol evaluates the neural network directly on encrypted data.

The network computes:

```text
z1 = W1x + b1
a1 = z1²

z2 = W2a1 + b2
a2 = z2²

output = W3a2 + b3
```

without decrypting any intermediate values.

---

## Step 4: Result Decryption

Carol returns encrypted output scores to Alice.

Alice decrypts the scores and selects the predicted class using:

```text
argmax(output)
```

---

# Implementation

The project is implemented in Python using:

* PyTorch
* NumPy
* Scikit-Learn
* TenSEAL

The implementation consists of two major components:

## Plaintext Neural Network

Used to train and evaluate the baseline model.

## Homomorphic Neural Network

Used to evaluate encrypted samples using CKKS.

The encrypted implementation reproduces the mathematical operations of the neural network while operating entirely on ciphertexts.

---

# Experimental Results

## Plaintext Model Accuracy

The plaintext neural network achieved approximately:

```text
93% classification accuracy
```

on the HAR test set.

---

## Encrypted Inference Correctness

Encrypted predictions were compared against plaintext predictions.

Results:

| Metric                    | Value |
| ------------------------- | ----- |
| Samples Tested            | 5     |
| Matching Predictions      | 5     |
| Prediction Agreement Rate | 100%  |

Despite approximation errors introduced by CKKS arithmetic, the encrypted model produced identical predictions for all tested samples.

---

## Runtime Observations

A scalar-ciphertext implementation was evaluated in which each feature was encrypted independently.

Observed performance:

| Metric                     | Value       |
| -------------------------- | ----------- |
| Samples Tested             | 5           |
| Total Runtime              | ~10 minutes |
| Average Runtime per Sample | ~2 minutes  |

This demonstrates the significant computational overhead introduced by homomorphic encryption.

---

# Security Analysis

The system assumes an honest-but-curious server model.

Carol follows the protocol correctly but may attempt to learn information about Alice's data.

The use of CKKS ensures that:

* Alice's sensor data remains encrypted during computation.
* Carol never obtains access to plaintext features.
* Only Alice can decrypt the final prediction scores.

---

# Limitations

Current limitations include:

* High computational overhead compared to plaintext inference.
* Large ciphertext sizes.
* Increased memory consumption.
* Approximation errors introduced by CKKS arithmetic.

Although prediction accuracy remained unchanged during experiments, encrypted inference is substantially slower than plaintext inference.

---

# Future Work

Potential extensions include:

* Packed CKKS implementation using SIMD ciphertext packing.
* Performance comparison between packed and scalar ciphertext approaches.
* Deeper neural network architectures.
* Convolutional neural networks for encrypted image classification.
* Comparison of CKKS with alternative homomorphic encryption schemes.
* GPU-accelerated encrypted inference.

---

# Conclusion

This project demonstrates that homomorphic encryption can be used to perform privacy-preserving machine learning inference on real-world sensor data. By combining a neural network classifier with the CKKS encryption scheme, it is possible to classify encrypted activity data while preserving user privacy.

Experimental results show that encrypted inference produces the same classification decisions as plaintext inference, although at a substantially higher computational cost. These results highlight both the promise and current limitations of homomorphic encryption for practical machine learning applications.

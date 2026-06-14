import tenseal as ts

def encrypted_linear_layer(enc_inputs, weights, biases):
    """
    enc_inputs:
        list of encrypted scalars

    weights:
        numpy array
        shape = (num_neurons, input_dim)

    biases:
        numpy array
        shape = (num_neurons,)
    """        
    outputs = []
    for neuron_idx in range(weights.shape[0]):
        enc_sum = enc_inputs[0] * [weights[neuron_idx][0]]
        for input_idx in range(1, weights.shape[1]):
            enc_sum += enc_inputs[input_idx] * [weights[neuron_idx][input_idx]]
        enc_sum += [biases[neuron_idx]]
        outputs.append(enc_sum)
    return outputs



def encrypted_square_activation(enc_values):
    return [v * v for v in enc_values]


def encrypt_input(context, sample):
    return [ts.ckks_vector(context, [x]) for x in sample.tolist()]

def decrypt_vector(enc_values):
    return [v.decrypt()[0] for v in enc_values]
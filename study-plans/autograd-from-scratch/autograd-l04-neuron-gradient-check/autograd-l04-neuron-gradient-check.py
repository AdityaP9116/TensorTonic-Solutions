import torch

def neuron_gradient_check(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, h: float) -> tuple:

    inputs = inputs.to(torch.float64)
    weights = weights.to(torch.float64)
    bias = bias.to(torch.float64)

    a = torch.sum(inputs * weights) + bias

    y = torch.tanh(a)

    d = (1 - (y**2))

    a_weight_gradients = d * inputs

    a_bias_gradients = d

    n_weight_gradients = torch.zeros_like(weights)

    for i in range(len(weights)):
        perturbed_weights = weights.clone()
        perturbed_weights[i] += h

        perturbed_a = torch.sum(inputs * perturbed_weights) + bias

        perturbed_y = torch.tanh(perturbed_a)

        n_weight_gradients[i] = (perturbed_y - y) / h

    perturbed_a = a + h
    perturbed_y = torch.tanh(perturbed_a)
    n_bias_gradient = (perturbed_y - y) / h

    weight_dif = torch.abs(n_weight_gradients - a_weight_gradients)
    bias_dif = torch.abs(n_bias_gradient - a_bias_gradients)


    dif = torch.cat((weight_dif, bias_dif.unsqueeze(0)))
    maxDif = torch.max(dif)

    
    return (a_weight_gradients, n_weight_gradients, a_bias_gradients, n_bias_gradient, maxDif)

    
    """
    Returns five tensors: analytic/numerical weight gradients, analytic/numerical bias gradients, maximum error.
    """
    pass

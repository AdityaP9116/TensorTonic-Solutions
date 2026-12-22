import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:

    a = torch.sum(inputs * weights) + bias

    y = torch.tanh(a)

    d = upstream_gradient * (1 - (y**2))

    input_gradients = d * weights

    weight_gradients = d * inputs

    bias_gradients = d

    return (y, input_gradients, weight_gradients, bias_gradients)
    
    

    
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    pass

import torch

def neuron_forward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor) -> tuple:

    a = 0

    for i in range(len(inputs)):
        a += (inputs[i] * weights[i]) 

    a += bias
    
    y = torch.tanh(a)

    return (a, y)
    
    """
    Returns a tuple of scalar tensors: preactivation and tanh output.
    """
    pass

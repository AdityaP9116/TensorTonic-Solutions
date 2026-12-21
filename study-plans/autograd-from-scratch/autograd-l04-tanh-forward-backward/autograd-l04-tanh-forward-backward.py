import torch

def tanh_forward_backward(x: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:

    y = torch.tanh(x)

    ret = upstream_gradient * (1 - (y**2))

    return (y, ret)

                               
    """
    Returns a tuple of scalar tensors: tanh output and input gradient.
    """
    pass

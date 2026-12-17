import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    updVal = []
    L = 0

    for i in range(len(values)):
        val = values[i] - (gradients[i] * learning_rate)
        L += gradients[i] * (val - values[i])
        updVal.append(val)


    return (updVal, L)

    
        

    
        
    pass

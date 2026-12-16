import numpy as np

def finite_difference_derivative(coefficients: list, x: float, h: float) -> tuple[float, float, float]:
    """
    Returns the value at x, the value at x plus h, and the estimated slope.
    """

    a1 = 0
    a2 = 0
    
    for i in range(len(coefficients)):
        a1 += coefficients[i] * (x**i)
        a2 += coefficients[i] * ((x+h)**i)


    a3 = (a2 - a1)/h

        
    return (a1, a2, a3)

    
    pass

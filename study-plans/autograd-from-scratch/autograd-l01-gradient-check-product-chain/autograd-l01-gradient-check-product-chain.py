import numpy as np

def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """

    e = a*b + c
    L = e * f


    e_a = b
    e_b = a
    e_c = 1

    L_e = f
    L_f = e

    L_a = L_e * e_a
    L_b = L_e * e_b
    L_c = L_e * e_c

    analytical = [L_a, L_b, L_c, L_f]

    L_2a = (((a + h)*b + c)*f - L )/h
    L_2b = ((a*(b + h) + c)*f - L )/h
    L_2c = ((a*b + (c + h))*f - L )/h
    L_2f = (e * (f + h) - L) / h

    numerical = [L_2a, L_2b, L_2c, L_2f]

    error = np.abs(np.array(analytical) - np.array(numerical))
    
    return (L, analytical, numerical, max(error))
    

    pass

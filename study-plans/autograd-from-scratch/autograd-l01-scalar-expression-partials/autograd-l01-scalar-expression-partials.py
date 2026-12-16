def scalar_expression_partials(a: float, b: float, c: float, h: float) -> tuple[float, float, float, float]:
    """
    Returns the expression value and numerical partials for a, b, and c.
    """

    import numpy as np

    a0 = (a*b + c)
    a1 = (((a + h)*b + c) - (a*b + c)) / h
    a2 = ((a*(b + h) + c) - (a*b + c)) / h
    a3 = ((a*b + (c + h) ) - (a*b + c)) / h
    
    
    return (a0, a1, a2, a3)


    pass

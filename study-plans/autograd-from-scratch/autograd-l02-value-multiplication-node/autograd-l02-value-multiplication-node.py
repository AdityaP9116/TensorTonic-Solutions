def value_multiplication_node(left: dict, right: dict, output_id: str) -> dict:

    return {
        "id": output_id, 
        "data": left["data"] * right["data"],
        "grad" : 0, 
        "op" : "*", 
        "parents": [left, right]
    }
    """
    Returns the node dictionary with id, data, grad, op, and parents.
    """
    pass

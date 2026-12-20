def build_expression_graph(leaves: list, operations: list) -> tuple:

    ret = []
    node_map = {}
    
    for leaf in leaves:
        node = {
            "id": leaf["id"],
            "data": leaf["data"],
            "grad": 0.0,
            "op": "",
            "parents": []
        }
    
        ret.append(node)
        node_map[node["id"]] = node


    for opp in operations:
        left = node_map[opp["left"]]
        right = node_map[opp["right"]]
        output_id = opp["id"]
    
        if opp["op"] == "+":
            node = {
                "id": output_id,
                "data": left["data"] + right["data"],
                "grad": 0.0,
                "op": "+",
                "parents": [left["id"], right["id"]]
            }
    
        else:
            node = {
                "id": output_id,
                "data": left["data"] * right["data"],
                "grad": 0.0,
                "op": "*",
                "parents": [left["id"], right["id"]]
            }
    
        ret.append(node)
        node_map[output_id] = node
    
    
    return (ret, ret[-1]["id"])


    """
    Returns a tuple of the node list and final node ID.
    """
    pass

def trace_reachable_graph(nodes: list, output_id: str) -> tuple:

    id_search = {}

    edges = []

    reach = set()

    seen = []

    for node in nodes:
        if node["id"] not in id_search:
            id_search[node["id"]] = node

    start = id_search[output_id]

    def dfs(n):
        if not n:
            return

        if n["id"] in reach:
            return

        else:
            if n["id"] not in reach:
                reach.add(n["id"])

            for i in range(len(n["parents"])):
                if n["parents"][i] not in reach:
                    dfs(id_search[n["parents"][i]])



    dfs(start)

    for nd in nodes:
        if nd["id"] in reach:
            seen.append(nd["id"])
            for j in range(len(nd["parents"])):
                edges.append([nd["parents"][j], nd["id"]])

    return (seen, edges)

    
    
    """
    Returns a tuple of reachable ID and parent-to-child edge lists.
    """
    pass

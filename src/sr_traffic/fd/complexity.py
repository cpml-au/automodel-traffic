"""Count expression nodes and rank verified corrections within each diagram."""

import ast

NODE_LIMIT = 10


def tree_nodes(expression):
    """Count each function, operator, parameter, density and literal once per use."""

    def count(node):
        if isinstance(node, (ast.Name, ast.Constant)):
            return 1
        if isinstance(node, ast.BinOp):
            return 1 + count(node.left) + count(node.right)
        if isinstance(node, ast.UnaryOp):
            return 1 + count(node.operand)
        if isinstance(node, ast.Call) and not node.keywords:
            return 1 + sum(count(arg) for arg in node.args)
        raise ValueError(f"Unsupported expression node {ast.dump(node)}")

    return count(ast.parse(expression, mode="eval").body)


def selection_key(record, baseline_windows):
    """Prefer compact, consistent gains, then fall back to mean validation error."""
    if len(baseline_windows) != 4:
        raise ValueError("Selection requires four baseline validation windows")
    nodes = record["tree_nodes"]
    mean = record["validation"]
    if nodes <= NODE_LIMIT and all(
        record["windows"][label]["error"] < error
        for label, error in baseline_windows.items()
    ):
        return 0, nodes, mean
    return 1, mean, nodes

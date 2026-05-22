"""Calculator tool for math expressions."""

import ast
import operator
from typing import Any

from autoeval.agents.tools.base import Tool


class CalculatorTool(Tool):
    """Evaluate mathematical expressions safely."""

    name = "calculator"
    description = "Evaluate a mathematical expression"
    parameters = {
        "properties": {
            "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate (e.g., '2 + 2', 'sqrt(16)')",
            },
        },
        "required": ["expression"],
    }

    # Allowed operators
    _operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
    }

    # Allowed functions
    _functions = {
        "abs": abs,
        "round": round,
        "max": max,
        "min": min,
        "sum": sum,
        "pow": pow,
    }

    async def execute(self, **kwargs: Any) -> str:
        """Evaluate math expression."""
        expression = kwargs.get("expression", "")
        if not expression:
            return "Error: No expression provided"

        try:
            result = self._eval_node(ast.parse(expression, mode="eval").body)
            return str(result)
        except Exception as e:
            return f"Error: {str(e)}"

    def _eval_node(self, node: ast.AST) -> Any:
        """Safely evaluate AST node."""
        if isinstance(node, ast.Num):  # Python < 3.8
            return node.n
        elif isinstance(node, ast.Constant):  # Python >= 3.8
            return node.value
        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op_type = type(node.op)
            if op_type in self._operators:
                return self._operators[op_type](left, right)
            raise ValueError(f"Unsupported binary operator: {op_type}")
        elif isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            op_type = type(node.op)
            if op_type in self._operators:
                return self._operators[op_type](operand)
            raise ValueError(f"Unsupported unary operator: {op_type}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in self._functions:
                args = [self._eval_node(arg) for arg in node.args]
                return self._functions[node.func.id](*args)
            raise ValueError(f"Unsupported function: {getattr(node.func, 'id', 'unknown')}")
        elif isinstance(node, ast.Name):
            if node.id in ("pi", "e"):
                import math
                return getattr(math, node.id)
            raise ValueError(f"Unknown name: {node.id}")
        elif isinstance(node, ast.Expression):
            return self._eval_node(node.body)
        else:
            raise ValueError(f"Unsupported expression type: {type(node)}")

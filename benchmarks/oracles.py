"""Independent mathematical references, not calls to the compared kernels."""
from decimal import Decimal, localcontext
import math

import numpy as np


def reference(task, values, variant="left"):
    """Return a float64 projection of a high-precision or scalar-loop reference."""
    x = np.asarray(values, dtype=np.float64)
    if task == "self_attention":
        return reference("attention", x.reshape(2, 2), "left").reshape(-1)
    if task == "attention":
        rows = x.tolist()
        scale = math.sqrt(len(rows[0])) if variant == "left" else 1.0
        scores = [[sum(a * b for a, b in zip(q, k)) / scale for k in rows]
                  for q in rows]
        weights = [[math.exp(v - max(row)) for v in row] for row in scores]
        return np.asarray([[sum(w * row[j] for w, row in zip(ws, rows)) / sum(ws)
                            for j in range(len(rows[0]))] for ws in weights])
    if task == "sine_transform":
        return np.asarray([math.sin(float(v) * 0.5) ** 2 for v in x.flat]).reshape(x.shape)
    with localcontext() as context:
        context.prec = 60
        d = Decimal
        xs = [d.from_float(float(v)) for v in x.flat]
        mean = sum(xs) / len(xs)
        if task == "softmax":
            weights = [(v - max(xs)).exp() for v in xs]
            result = [v / sum(weights) for v in weights]
        elif task == "layer_norm":
            variance = sum((v - mean) ** 2 for v in xs) / len(xs)
            result = [(v - mean) / (variance + d("0.00001")).sqrt() for v in xs]
        elif task in {"variance", "variance_algorithms"}:
            return np.asarray(float(sum((v - mean) ** 2 for v in xs) / len(xs)))
        elif task == "horner":
            result = [d("1.1") * v**3 - d("0.7") * v**2 + d("0.3") * v - d("0.1")
                      for v in xs]
        elif task == "polynomial":
            result = [d("1.5") * v**3 - d("0.25") * v**2 + d("0.75") * v - 2 for v in xs]
        elif task in {"euler", "euler_sign"}:
            first = d("1.0625") if task == "euler_sign" and variant == "right" else d("0.9375")
            result = [v * first * d("0.9375") for v in xs]
        elif task == "compound_interest":
            result = [v * d("1.01")**3 for v in xs]
        elif task == "matrix_transform":
            matrix = [xs[:2], xs[2:]]
            transform = [[d("1.25"), d("-0.5")], [d("0.75"), d("2.0")]]
            result = [
                sum(matrix[row][k] * transform[k][column] for k in range(2))
                for row in range(2)
                for column in range(2)
            ]
        elif task == "vector_normalization":
            norm = sum(v * v for v in xs).sqrt()
            result = [v / norm for v in xs]
        elif task == "arithmetic_mean":
            return np.asarray(float(sum(v + d("0.25") for v in xs) / len(xs)))
        elif task == "ratio_transform":
            result = [(v * v + 1) / (abs(v) + 2) + d("0.5") for v in xs]
        elif task == "centered_energy":
            center = sum(xs) / len(xs)
            return np.asarray(float(sum((v - center) ** 2 for v in xs)))
        elif task == "iterative_accumulation":
            result = [v + 8 for v in xs]
        elif task == "newton_iteration":
            result = []
            for value in xs:
                z = value
                for _ in range(60):
                    z = z - (z**3 - 2*z + 2) / (3*z**2 - 2)
                result.append(z)
        elif task == "triangular_sum":
            result = [v * (v + 1) / 2 for v in xs]
        elif task in {"sigmoid", "sigmoid_sign"}:
            sign = 1 if task == "sigmoid_sign" and variant == "right" else -1
            result = [1 / (1 + (sign * v).exp()) for v in xs]
        elif task == "squared_error":
            result = [d("0.5") * (v - d("0.25"))**2 for v in xs]
        elif task == "temperature":
            result = [(v - 32) * 5 / 9 for v in xs]
        elif task == "relu_recovery":
            result = [max(v - (1 if variant == "left" else 2), d(0)) for v in xs]
        elif task == "stencil":
            result = [(xs[i-1] if i or variant == "left" else d(0)) - 2*v
                      + (xs[(i+1) % len(xs)] if i+1 < len(xs) or variant == "left" else d(0))
                      for i, v in enumerate(xs)]
        elif task == "threshold":
            threshold = d(0) if variant == "left" else d("0.5")
            result = [v*2+1 if mean > threshold else v-1 for v in xs]
        elif task == "two_rates":
            result = [v * (d("0.15") if variant == "left" else d("0.23")) for v in xs]
        elif task == "compensation":
            result = [2*v for v in xs]
        elif task == "extra_assignment":
            result = [2*(v+1) for v in xs]
        elif task == "loop_iteration_fault":
            result = xs
            for step in range(3):
                adjustment = d("0.25") if variant == "right" and step == 1 else d(0)
                result = [v * d("0.5") + 1 + adjustment for v in result]
            result = [v * 2 for v in result]
        elif task == "loop_trip_count_neutral":
            result = [2 * (v + 3) for v in xs]
        elif task == "branch_diverge_reconverge":
            result = [2 * abs(v + 1) for v in xs]
        elif task == "independent_operation_reordering":
            result = [3 * v + 1 for v in xs]
        else:
            raise ValueError(f"No independent reference for {task}")
        return np.asarray([float(v) for v in result]).reshape(x.shape)

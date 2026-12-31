from __future__ import annotations

import json

import pytest

from numerical_diff.compare import CompareRequest
from numerical_diff.trace_compare import compare_trace


CASES = json.loads(r'''[
  {
    "id": "numpy_equivalent_algebraic_rewrite",
    "left_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    y = x * 2.0\n    z = y + 1.0\n    return z\n",
    "right_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    y = 2.0 * x\n    z = 1.0 + y\n    return z\n",
    "compare": {
      "num_samples": 5,
      "input_shape": [
        4,
        3
      ],
      "rtol": 0.00001,
      "atol": 1e-7
    },
    "expected": {
      "equivalent": true,
      "trace_equivalent": true
    }
  },
  {
    "id": "numpy_intermediate_divergence_final_equal",
    "left_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    shifted = x + 1.0\n    restored = shifted - 1.0\n    return restored\n",
    "right_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    shifted = x + 2.0\n    restored = shifted - 2.0\n    return restored\n",
    "compare": {
      "num_samples": 5,
      "input_shape": [
        4,
        3
      ],
      "rtol": 0.00001,
      "atol": 1e-7
    },
    "expected": {
      "equivalent": true,
      "trace_equivalent": false
    }
  },
  {
    "id": "numpy_precision_drift_float32",
    "left_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    y = x.astype(np.float64)\n    z = y + 1e-8\n    return z\n",
    "right_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    y = x.astype(np.float32)\n    z = (y + np.float32(1e-8)).astype(np.float64)\n    return z\n",
    "compare": {
      "num_samples": 5,
      "input_shape": [
        4,
        3
      ],
      "rtol": 1e-12,
      "atol": 1e-12
    },
    "expected": {
      "equivalent": false,
      "trace_equivalent": false
    }
  },
  {
    "id": "numpy_logic_bug_sign",
    "left_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    y = np.square(x)\n    z = y + 1.0\n    return z\n",
    "right_source": "import numpy as np\n\n\ndef kernel(a: np.ndarray) -> np.ndarray:\n    b = np.square(a)\n    c = b - 1.0\n    return c\n",
    "compare": {
      "num_samples": 5,
      "input_shape": [
        4,
        3
      ],
      "rtol": 0.00001,
      "atol": 1e-7
    },
    "expected": {
      "equivalent": false,
      "trace_equivalent": false
    }
  },
  {
    "id": "numpy_shape_mismatch_reduction_axis",
    "left_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    reduced = np.sum(x, axis=0)\n    return reduced\n",
    "right_source": "import numpy as np\n\n\ndef kernel(x: np.ndarray) -> np.ndarray:\n    reduced = np.sum(x, axis=1)\n    return reduced\n",
    "compare": {
      "num_samples": 3,
      "input_shape": [
        4,
        3
      ],
      "rtol": 0.00001,
      "atol": 1e-7
    },
    "expected": {
      "equivalent": false,
      "trace_equivalent": false
    }
  }
]''')


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_numeric_regression(case, tmp_path):
    left = tmp_path / "left.py"
    right = tmp_path / "right.py"
    left.write_text(case["left_source"])
    right.write_text(case["right_source"])
    result = compare_trace(CompareRequest(
        left_path=str(left), right_path=str(right), function_name="kernel",
        **case["compare"]))
    assert result.equivalent is case["expected"]["equivalent"]
    assert result.trace_equivalent is case["expected"]["trace_equivalent"]

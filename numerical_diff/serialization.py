"""Strict JSON encoding shared by the CLI, editor service and benchmarks."""

import json
import math


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def dumps(value, *, indent=None):
    return json.dumps(_json_safe(value), indent=indent, allow_nan=False)

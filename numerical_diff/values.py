"""Own numeric snapshots, convert framework values and rebuild live replacements."""

from __future__ import annotations

from copy import deepcopy
from numbers import Complex, Integral

import numpy as np


class InvalidIntervention(ValueError):
    """A particular replacement cannot be applied or its continuation failed."""


def _numeric_objects(array):
    return all(isinstance(v, (Complex, np.bool_)) for v in array.flat)


def _same_bits(a, b):
    """Exact comparison with bounded buffers, including strided snapshots."""
    if (a.shape != b.shape or a.dtype != b.dtype or a.dtype.kind not in "biufc"
            or a.dtype.metadata or b.dtype.metadata):
        return False
    if not a.size:
        return True
    if a.nbytes <= 256 and a.flags.c_contiguous and b.flags.c_contiguous:
        return memoryview(a.reshape(-1).view("u1")) == memoryview(b.reshape(-1).view("u1"))
    with np.nditer([a, b], flags=["external_loop", "buffered"], order="C",
                   op_flags=[["readonly", "contig"], ["readonly", "contig"]],
                   buffersize=8192) as pairs:
        return all(np.array_equal(x.view("u1"), y.view("u1")) for x, y in pairs)


def checked_cast(donor, dtype):
    """Allow floating rounding, never truncation, wraparound or overflow."""
    a = np.asarray(donor)
    dtype = np.dtype(dtype)
    if dtype.kind == "O":
        return a.astype(object, copy=True)
    if a.dtype.kind == "c" and dtype.kind != "c":
        if np.any(a.imag != 0):
            raise InvalidIntervention("Replacement would discard an imaginary component")
        a = a.real
    if a.dtype.kind == "O":
        if not _numeric_objects(a):
            raise InvalidIntervention("Expected a numerical donor")
        if dtype.kind != "c":
            a = a.copy()
            for i, value in enumerate(a.flat):
                if value.imag:
                    raise InvalidIntervention("Replacement would discard an imaginary component")
                a.flat[i] = value.real
    try:
        if dtype.kind in "biu":
            low, high = (0, 1) if dtype.kind == "b" else (np.iinfo(dtype).min, np.iinfo(dtype).max)
            for v in a.flat:
                integer = int(v)
                if not low <= integer <= high or v != integer:
                    raise InvalidIntervention(f"Replacement is not representable as {dtype}")
        with np.errstate(over="raise", invalid="raise"):
            result = a.astype(dtype, copy=True)
        if dtype.kind in "fc" and a.dtype.kind in "iuO":
            for v, converted in zip(a.flat, result.flat):
                if isinstance(v, Integral) and int(v) != converted.item():
                    raise InvalidIntervention(f"Integer loses precision as {dtype}")
        return result
    except InvalidIntervention:
        raise
    except (TypeError, ArithmeticError, ValueError) as exc:
        raise InvalidIntervention(f"Cannot represent replacement as {dtype}: {exc}") from exc


def _normalize(value):
    """Check masks and unwrap framework arrays before NumPy promotes a sequence."""
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError("MaskedArray is unsupported. Resolve masked values explicitly.")
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if hasattr(value, "detach"):
        # Export a separate CPU buffer so the live tensor remains resizable.
        tensor = value.detach().to(device="cpu", copy=True)
        if str(tensor.dtype) == "torch.bfloat16":
            tensor = tensor.float()
        return tensor.numpy()
    if str(getattr(value, "dtype", "")) == "bfloat16":
        return np.asarray(value, dtype=np.float32)
    if type(value).__module__.split(".")[0] in {"jax", "jaxlib"}:
        return np.asarray(value)
    return value


def _as_numpy(value: object) -> np.ndarray:
    value = _normalize(value)
    array = np.asarray(value)
    if isinstance(value, list) and array.dtype.kind in "fcO":
        original = np.asarray(value, dtype=object)
        lossy = array.dtype.kind == "O"
        for i, (item, cast) in enumerate(zip(original.flat, array.flat)):
            if isinstance(item, np.ndarray) and item.ndim == 0:
                item = original.flat[i] = item.item()
            if not lossy and isinstance(item, (int, np.integer)) and int(item) != cast.item():
                lossy = True
        if lossy:
            return original
    return array


def _copy_array(value: object, *, dtype=None) -> np.ndarray:
    """Own the numeric buffer and, for object arrays, its mutable contents."""
    array = np.asarray(value, dtype=dtype)
    if array.dtype.hasobject:
        return deepcopy(array)
    return array.copy(order="K")


def _check_bfloat16(donor, converted):
    # Conversion to float32 was checked separately. Check the second rounding.
    for item, result in zip(donor.flat, converted.flat):
        if isinstance(item, (int, np.integer)) and int(item) != result.item():
            raise InvalidIntervention("Integer loses precision as bfloat16")
        if np.isinf(result) and np.isfinite(item):
            raise InvalidIntervention("Replacement overflows bfloat16")


def _coerce_like(value: object, replacement: np.ndarray) -> object:
    """Give each intervention its own live value, never a view of its donor."""
    if hasattr(value, "detach") and hasattr(value, "new_tensor"):
        import torch

        if type(value) is not torch.Tensor or not value.is_leaf:
            raise InvalidIntervention("Cannot reconstruct a tensor subclass or autograd graph")
        data = checked_cast(replacement, _as_numpy(value).dtype)
        live = value.new_tensor(data, requires_grad=value.requires_grad)
        if value.dtype == torch.bfloat16:
            _check_bfloat16(replacement, _as_numpy(live))
        return live
    if isinstance(value, np.ndarray):
        if type(value) not in (np.ndarray, np.matrix):
            raise InvalidIntervention("Cannot reconstruct this ndarray subclass")
        live = (_copy_array(replacement, dtype=value.dtype) if value.dtype.hasobject
                else checked_cast(replacement, value.dtype))
        if type(value) is np.matrix:
            live = live.view(np.matrix)
        if not value.flags.writeable:
            live.setflags(write=False)
        return live
    if type(value).__module__.split(".")[0] in {"jax", "jaxlib"}:
        import jax
        import jax.numpy as jnp

        bf16 = str(value.dtype) == "bfloat16"
        data = checked_cast(replacement, np.float32 if bf16 else value.dtype)
        if getattr(value, "weak_type", False):
            if data.ndim:
                raise InvalidIntervention("Cannot reconstruct a weakly typed JAX array")
            array = jnp.array(data.item())
            if array.dtype != value.dtype or not array.weak_type:
                raise InvalidIntervention("Cannot preserve JAX weak type")
        else:
            array = jnp.array(data, dtype=value.dtype, copy=True)
        if bf16:
            _check_bfloat16(replacement, _as_numpy(array))
        return jax.device_put(array, value.sharding)
    if isinstance(value, (list, tuple)) and replacement.ndim:
        if len(value) == len(replacement):
            items = [_coerce_like(target, np.asarray(source))
                     for target, source in zip(value, replacement)]
        else:
            items = deepcopy(replacement.tolist())
        return tuple(items) if isinstance(value, tuple) else items
    if replacement.ndim == 0:
        if isinstance(value, np.generic):
            return checked_cast(replacement, value.dtype)[()]
        if type(value) in (bool, int, float, complex):
            if type(value) is int:
                item = replacement.item()
                if isinstance(item, complex) and not item.imag:
                    item = item.real
                if not isinstance(item, int) and (not isinstance(item, float) or not item.is_integer()):
                    raise InvalidIntervention("Replacement is not an integral value")
                return int(item)
            return checked_cast(replacement, type(value)).item()
        return deepcopy(replacement.item())
    return _copy_array(replacement)


def _validate_numeric_trace(trace, error=ValueError):
    for step in trace:
        value = step.value
        if value.dtype.kind in "biufc":
            continue
        if value.dtype.kind == "O" and _numeric_objects(value):
            continue
        raise error(f"Expected numerical {step.kind} at line {step.line}, got {value.dtype}")


def _side_input(req, x, side):
    return np.asarray(x, dtype=getattr(req, side + "_dtype"))


def _preview(value):
    return np.array2string(value, threshold=8, edgeitems=2, floatmode="unique",
                           suppress_small=False, formatter={})

"""Temporary execution context for one Python target invocation."""

from contextlib import contextmanager, ExitStack
import importlib.util
from pathlib import Path
import random
import sys
from threading import RLock, get_ident

import numpy as np


_runtime_lock = RLock()


class _CaptureLoader:
    """Hand control back to the original loader before executing the module."""

    def __init__(self, loader, capture):
        self.loader = loader
        self.capture = capture

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        module.__loader__ = module.__spec__.loader = self.loader
        self.loader.exec_module(module)
        self.capture(module.__name__)


class _FrameworkFinder:
    """Observe first imports, including importlib and imports from helpers."""

    def __init__(self, pending, capture):
        self.pending = pending
        self.capture = capture
        self.owner = get_ident()
        self.resolving = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.pending or self.resolving or get_ident() != self.owner:
            return None
        self.resolving = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self.resolving = False
        if spec and hasattr(spec.loader, "exec_module"):
            spec.loader = _CaptureLoader(spec.loader, self.capture)
        return spec


@contextmanager
def target_module(path, name):
    """Mirror a file import and restore common library settings on all exits."""
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    if spec is None:
        raise ImportError(f"Cannot load Python target {path}")
    module = importlib.util.module_from_spec(spec)
    with _runtime_lock, ExitStack() as stack:
        stack.callback(random.setstate, random.getstate())
        stack.callback(np.random.set_state, np.random.get_state())
        stack.callback(np.seterr, **np.geterr())
        stack.callback(np.seterrcall, np.geterrcall())
        stack.callback(np.set_printoptions, **np.get_printoptions())
        if name in sys.modules:
            stack.callback(sys.modules.__setitem__, name, sys.modules[name])
        else:
            stack.callback(sys.modules.pop, name, None)
        sys.modules[name] = module

        # Capture optional frameworks after their first import, before target
        # code can configure them. Do not add a dependency or import on startup.
        pending = {"torch", "jax"}

        def capture(key):
            library = sys.modules[key]
            pending.remove(key)
            if key == "torch":
                stack.enter_context(library.set_grad_enabled(library.is_grad_enabled()))
                stack.callback(library.set_default_dtype, library.get_default_dtype())
                stack.callback(library.set_rng_state, library.get_rng_state())
                if library.cuda.is_initialized():
                    stack.callback(library.cuda.set_rng_state_all, library.cuda.get_rng_state_all())
            else:
                config = library.config
                for option in ("jax_enable_x64", "jax_default_matmul_precision",
                               "jax_disable_jit", "jax_debug_nans", "jax_debug_infs"):
                    if option in config.values:
                        stack.callback(config.update, option, config.values[option])

        for key in tuple(pending):
            if sys.modules.get(key) is not None:
                capture(key)
        if pending:
            finder = _FrameworkFinder(pending, capture)
            sys.meta_path.insert(0, finder)
            stack.callback(sys.meta_path.remove, finder)
        yield module

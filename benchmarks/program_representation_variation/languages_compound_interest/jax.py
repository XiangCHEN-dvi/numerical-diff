import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        a = jnp.multiply(x, 1.01)
        b = jnp.multiply(a, 1.01)
        out = jnp.multiply(b, 1.01)
        return out

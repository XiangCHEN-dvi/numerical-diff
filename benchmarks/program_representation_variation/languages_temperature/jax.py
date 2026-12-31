import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        a = jnp.subtract(x, 32.0)
        b = jnp.multiply(a, 5.0)
        out = jnp.divide(b, 9.0)
        return out

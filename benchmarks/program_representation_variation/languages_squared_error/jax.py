import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        a = jnp.subtract(x, 0.25)
        b = jnp.multiply(a, a)
        out = jnp.multiply(b, 0.5)
        return out

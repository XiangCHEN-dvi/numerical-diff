import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        a = jnp.subtract(jnp.multiply(x, 1.5), 0.25)
        b = jnp.add(jnp.multiply(a, x), 0.75)
        out = jnp.subtract(jnp.multiply(b, x), 2.0)
        return out

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        a = jnp.multiply(x, -0.5)
        b = jnp.add(x, jnp.multiply(a, 0.125))
        c = jnp.multiply(b, -0.5)
        out = jnp.add(b, jnp.multiply(c, 0.125))
        return out

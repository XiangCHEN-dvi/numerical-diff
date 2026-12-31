import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        a = jnp.negative(x)
        b = jnp.exp(a)
        c = jnp.add(b, 1.0)
        out = jnp.divide(1.0, c)
        return out

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        out = jnp.square(jnp.subtract(x, 0.25)) / 2.0
        return out

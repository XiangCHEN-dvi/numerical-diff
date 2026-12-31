import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        exponential = jnp.exp(x)
        out = jnp.divide(exponential, jnp.add(1.0, exponential))
        return out

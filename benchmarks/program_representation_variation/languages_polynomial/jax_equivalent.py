import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        square = jnp.multiply(x, x)
        cube = jnp.multiply(square, x)
        cubic = jnp.multiply(cube, 1.5)
        quadratic = jnp.multiply(square, 0.25)
        linear = jnp.multiply(x, 0.75)
        out = jnp.subtract(jnp.add(jnp.subtract(cubic, quadratic), linear), 2.0)
        return out

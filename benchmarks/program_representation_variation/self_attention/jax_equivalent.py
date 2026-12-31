import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        tokens = jnp.reshape(x, (2, 2))
        scores = jnp.einsum("ik,jk->ij", tokens, tokens) / jnp.sqrt(2.0)
        shifted = scores - jnp.max(scores, axis=1, keepdims=True)
        probabilities = jax.nn.softmax(shifted, axis=1)
        out = jnp.reshape(jnp.einsum("ij,jk->ik", probabilities, tokens), (-1,))
        return out

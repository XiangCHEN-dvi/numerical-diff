import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def kernel(x):
    with jax.default_device(jax.devices("cpu")[0]):
        tokens = jnp.reshape(x, (2, 2))
        scores = jnp.matmul(tokens, tokens.T)
        scaled = jnp.divide(scores, jnp.sqrt(2.0))
        shifted = jnp.subtract(scaled, jnp.max(scaled, axis=1, keepdims=True))
        weights = jnp.exp(shifted)
        probabilities = jnp.divide(weights, jnp.sum(weights, axis=1, keepdims=True))
        attended = jnp.matmul(probabilities, tokens)
        out = jnp.reshape(attended, (-1,))
        return out

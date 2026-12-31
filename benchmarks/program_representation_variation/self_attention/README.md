# Self-Attention

Single-head scaled dot-product attention with Q = K = V = X:
`softmax_rows(X @ X.T / sqrt(2)) @ X`.

The case fixes two tokens and two features. Input and output have shape [4]
and encode a 2x2 matrix in row-major order. This uses the existing native flat
array ABI without claiming arbitrary matrix-shape support. Fortran and Octave
explicitly transpose their column-major reshapes to preserve this contract.
There are no projections, masks, dropout, or trainable parameters.

All seven implementations use CPU float64 and the same stages: reshape, dot
products, scale, subtract row maxima, exponentiate, normalize rows, weighted
sum, and flatten. Softmax is expanded in every implementation. C/C++ express
matrix operations with scalar loops, so their trace granularity differs.
The independent reference uses scalar Python loops, not the compared kernels.

Run from the repository root:
```sh
python -m benchmarks.run --case self_attention --output reports/self-attention-results.json
```

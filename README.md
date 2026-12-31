# numerical-diff

Compare two implementations on the same inputs, align intermediate numerical
values and inspect where their behavior diverges. The Python CLI and VS Code
extension share one comparison engine.

[Documentation](https://xiangchen-dvi.github.io/numerical-diff/) · [CLI reference](docs/reference/cli.md) · [Supported language subsets](docs/reference/cross-language.md)

## Install

Use Python 3.10 or later. For a published release, run `python -m pip install numerical-diff`.
From a source checkout, run `python -m pip install -e .` at the repository root.

The base installation includes NumPy. Choose extras as needed, for example
`python -m pip install "numerical-diff[torch,jax]"`.

See the [installation guide](https://xiangchen-dvi.github.io/numerical-diff/python-cli.html#install)
for compiler requirements and optional backends. Run `numerical-diff doctor`
to check your environment.

Only compare trusted files. The CLI and extension execute code in a worker
with your account’s permissions and a default timeout of 120 seconds.

## VS Code

Follow the [VS Code guide](https://xiangchen-dvi.github.io/numerical-diff/vscode-extension.html)
to install the extension and select a Python environment. Open two files in
split editors and run **Numerical Diff: Compare Functions in Files**.

## Command line

For two files defining a function named `kernel` that takes one matrix, run

```bash
numerical-diff left.py right.py --function kernel --input-shape 8,8
```

The CLI prints JSON. Exit codes are `0` for matching original outputs,
`1` for a counterexample, `2` for invalid usage and `3` for a runtime error.
Use `--quiet` for exit status only. The default method tests single-value
interventions between assignments of identical shape to explain propagated differences.
The JSON fields `output_max_abs_error` and `output_max_rel_error` describe the
original outputs. The fields `max_abs_error` and `max_rel_error` describe the selected trace. Use `--method lcs` to
compare the original traces directly. See [result semantics](docs/reference/trace-algorithm.md).

## Benchmark

See [`benchmarks/`](benchmarks/README.md) for 36 controlled cases covering
execution-stack, program-representation, and program-logic variation.
Run `python -m benchmarks.run` from the repository root. Fixed inputs, independent
references, replay checks, and explicit unavailable/timeout statuses accompany
each run. The [self-attention case](benchmarks/program_representation_variation/self_attention/README.md)
provides seven canonical language/framework implementations and seven controlled
alternatives, one per supported ecosystem.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and tests and
[RELEASING.md](RELEASING.md) for release instructions.

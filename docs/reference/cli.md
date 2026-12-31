# numerical-diff CLI

This document defines the command-line interface for `numerical-diff`.

The CLI compares numerical behavior of a named function in two supported source files (Python, C, C++, Fortran or Octave) with the trace-based engine. It reports structured numerical equivalence results, not source patches.

The CLI and stdio service run each comparison in a worker. The timeout covers
worker execution, result transfer and worker shutdown. Cleanup may take a
little longer. On POSIX, timeout cleanup targets the worker process group.
On Windows it requests process tree termination with `taskkill /T /F` and
falls back to stopping the worker if that fails. Detached processes may survive.
Only compare trusted files. Worker code retains your account's permissions.

## Command

```bash
numerical-diff [options] [--] <left-path> <right-path>
```

For installation and examples see the [CLI guide](https://xiangchen-dvi.github.io/numerical-diff/python-cli.html).
See [language interfaces](cross-language.md) for signatures and external dependencies.

Run `numerical-diff doctor` to inspect the
current environment, or `numerical-diff doctor --backend NAME` to require a
specific backend. The command imports installed packages in separate Python
processes and checks that each executable returns a version successfully.
It does not compile kernels or test device availability. Add `--json` for machine-readable diagnostics. The equivalent
module invocation for comparisons is:

```bash
python -m numerical_diff.cli [options] [--] <left-path> <right-path>
```

The lower-level stdio service used by the VS Code extension remains available:

```bash
python -m numerical_diff.server --stdio
```

The library-level `compare_trace()` function intentionally runs in the calling
Python process. Applications that need isolation should invoke the CLI or stdio
service instead.

## Exit Status

| Code | Meaning |
| --- | --- |
| `0` | Final return values are numerically equivalent under `rtol`/`atol` for all checked samples. |
| `1` | Final return values are not equivalent for at least one sample. |
| `2` | Usage error. |
| `3` | Runtime error. |

## Options

| Option | Default | Description |
| --- | --- | --- |
| `-f`, `--function <name>` | required | Callable name present in both files. |
| `-n`, `--num-samples <int>` | `20` | Number of random inputs. |
| `--input-shape <dims>` | `8,8` | Shape of each input. Accepts `8,8`, `8x8`, quoted `"8 8"`, or `scalar`. |
| `--seed <int>` | `0` | Non-negative integer. Sample `i` is generated on demand using `seed + i`. |
| `--rtol <float>` | `1e-5` | Finite, non-negative relative tolerance. |
| `--atol <float>` | `1e-7` | Finite, non-negative absolute tolerance. |
| `--timeout <seconds>` | `120` | Finite positive budget for the worker, including result transfer and shutdown. |
| `--method <name>` | `brute_force_intervention` | Trace comparison method: `lcs` or `brute_force_intervention`. |
| `--format <fmt>` | `json` | `json` or `quiet`. |
| `-q`, `--quiet` | off | Shorthand for `--format=quiet`. Skips construction and transfer of per-sample reports. |
| `--version` | | Print the installed package version. |

## JSON Output

Use `output_max_abs_error` and `output_max_rel_error` for the original results.
The existing `max_abs_error` and `max_rel_error` describe the selected trace.
Each sample has `original_outputs` with previews and the largest absolute
difference, plus `search` with candidate counts and the first rejection reason if any.

Abbreviated example. Both responses below omit `samples`, `languages` and `function_ranges`. See [trace results](trace-algorithm.md#output) for details.

```json
{
  "schema_version": "0.1",
  "left_path": "/abs/a.py",
  "right_path": "/abs/b.py",
  "function_name": "kernel",
  "compare": {
    "num_samples": 10,
    "input_shape": [16, 64],
    "rtol": 1e-5,
    "atol": 1e-7,
    "seed": 0,
    "method": "brute_force_intervention",
    "timeout_seconds": 120
  },
  "equivalent": true,
  "trace_equivalent": false,
  "samples_checked": 10,
  "output_max_abs_error": 0.0,
  "output_max_rel_error": 0.0,
  "max_abs_error": 1e-8,
  "max_rel_error": 1e-8,
  "counterexample_sample": null,
  "trace_divergence_sample": 0,
  "trace_steps_left": 8,
  "trace_steps_right": 6
}
```

## Stdio Service

The extension starts one service process per comparison. It reads a single JSON line, writes one response and exits. Optional `seed` defaults to 0. An explicit `input_values` list overrides generated samples. The extension also sends
`source_sha256` with `left` and `right` hashes of the saved source bytes.
The service checks both hashes before and after comparison. Other clients may
omit this field.

```json
{
  "left_path": "/abs/path/a.py",
  "right_path": "/abs/path/b.py",
  "function_name": "kernel",
  "num_samples": 20,
  "input_shape": [8, 8],
  "rtol": 1e-5,
  "atol": 1e-7,
  "method": "brute_force_intervention",
  "timeout_seconds": 120
}
```

It returns:

```json
{
  "status": "ok",
  "result": {
    "equivalent": true,
    "trace_equivalent": false,
    "samples_checked": 20,
    "output_max_abs_error": 0.0,
    "output_max_rel_error": 0.0,
    "max_abs_error": 1e-8,
    "max_rel_error": 1e-8,
    "counterexample_sample": null,
    "trace_divergence_sample": 0,
    "trace_steps_left": 8,
    "trace_steps_right": 6
  }
}
```

# Numerical Diff for VS Code

Compare two numerical implementations by behavior rather than source text. The
extension sends the selected files to the shared `numerical_diff` Python backend
and presents aligned assignment and return traces inside VS Code.

Comparing files executes their code. The extension is disabled in untrusted
workspaces and runs each comparison in a disposable worker with a configurable
timeout, but this is not a security sandbox. Only compare trusted source files.

Install the Python package and any optional language backends first. Then set
`numericalDiff.servicePythonPath` to that environment's Python executable. See
the [extension documentation](https://xiangchen-dvi.github.io/numerical-diff/vscode-extension.html)
for setup, supported languages, and configuration.

Use the same seed, tolerances, shape and sample count in both interfaces
to reproduce CLI comparisons. The view separates original output errors from
errors in the selected trace.

Licensed under Apache-2.0.

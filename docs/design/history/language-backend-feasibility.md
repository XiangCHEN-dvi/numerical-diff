# Historical language backend experiment

This records the original prototype. The probe now exercises the production
backends. See [current interfaces and verification](../../reference/cross-language.md)
for supported languages, dependencies and reproduction commands.

## Historical probe results

| Backend | Status | Evidence or blocker |
| --- | --- | --- |
| Python | Passed | Existing AST instrumentation, copied snapshots, live value substitution |
| C | Passed | Clang JSON AST extraction, generated hooks, compilation and native execution |
| C++ | Passed for a scalar C-like subset | Clang++ JSON AST extraction, generated hooks, compilation and native execution |
| Fortran | Passed | fparser2 assignment extraction, GFortran compilation and live intervention |
| Octave | Passed | tree-sitter-matlab assignment extraction, actual Octave execution and intervention |
| MATLAB | Paused | `matlab` not found on PATH; no MATLAB program executed |
| GDB execution | Paused | Installed, but the batch run could not start the generated native program on this host |

The successful runs evaluate `a = x + offset`, `b = a * 2`, `c = b - 4`,
with input `x = 1`. The reference uses offset 1 and the candidate uses offset 2.

| Run | Assignment observations | Return |
| --- | --- | --- |
| Reference | 2, 4, 0 | 0 |
| Candidate | 3, 6, 2 | 2 |
| Candidate with first assigned value replaced by 2 | 3, 4, 0 | 0 |

The first candidate observation remains 3 because observation precedes
replacement. The changed continuation and return verify that replacement
affects live execution, not just the serialized trace. The runner also compares
the successful backends' numerical traces across languages.

## Original scope and pending work at the time

- The native probe supports standalone assignments to scalar variables in an
  ASCII, straight-line fixture. It extracts positions from AST source ranges;
  it is not a general C/C++ source rewriter. Initialized declarations, pointers,
  arrays, macros, overloaded operators, and optimized execution are not tested.
- Return observation in the native probe is performed by the caller. General
  AST return instrumentation is not implemented here.
- Native backends use source instrumentation and do not require GDB.
- Fortran and Octave probes now call the integrated `run_traced` backends.
  Additional tests cover matrix shape/order and branch changes under intervention.
- Octave execution must not be reported as execution by MATLAB. A separate
  MATLAB runtime is needed to validate MATLAB-specific behavior.
- None of these results validates a minimum intervention distance algorithm,
  arbitrary numerical programs, cross-language array layout, or hardware parity.

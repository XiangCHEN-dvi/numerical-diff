# Contributing to numerical-diff

Thank you for helping improve `numerical-diff`. The project compares programs by
their numerical behavior and exposes the same comparison engine through a Python
CLI, a stdio service, and a VS Code extension.

## Development setup

Python 3.10 or newer is required.

```bash
git clone git@github.com:XiangCHEN-dvi/numerical-diff.git
cd numerical-diff
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,cross-language]"
```

Run `pip install -e ".[dev,all]"` to include PyTorch and JAX for framework tests.
The base package only requires NumPy. Cross-language work additionally needs the
matching external tools on `PATH`: Clang/Clang++, GFortran, and GNU Octave. Eigen kernels also require Eigen headers.

Use Node.js 22 or newer for extension development.

```bash
cd vscode-extension
npm ci
npm run compile
```

Open the repository root in VS Code and press `F5` to launch an Extension
Development Host.

## Repository structure

```text
numerical-diff/
├── numerical_diff/             Python package and shared comparison engine
│   ├── cli.py, server.py       Terminal and stdio entry points
│   ├── defaults.py, models.py  Shared settings and request, event and result types
│   ├── compare.py              Input generation and Python function invocation
│   ├── trace_compare.py        Compare samples and assemble results
│   ├── sequence_diff.py        Tolerant LCS alignment and event pairing
│   ├── metrics.py              Numeric equality and error measurements
│   ├── values.py               Snapshots and framework-specific conversions
│   ├── intervention.py         Single-assignment search and candidate scoring
│   ├── instrument.py           Python assignment and return tracing
│   ├── runtime.py              Module context and state restoration
│   ├── execution_profiles.py   Controlled execution variations
│   ├── execution.py            Worker isolation and timeout handling
│   ├── serialization.py        JSON output
│   └── backends/               C/C++, Fortran, and Octave backends
├── vscode-extension/           TypeScript VS Code extension
│   ├── src/                    Extension host, protocol.ts, client and trace view
│   └── tests/                  Extension tests
├── benchmarks/                 Controlled numerical comparison suite
│   ├── execution_stack_variation/
│   ├── program_representation_variation/
│   └── program_logic_variation/
├── tests/                      Python unit and integration tests
├── docs/                       GitHub Pages site, reference/ and design/
├── scripts/                    Development and backend-probing utilities
├── .github/workflows/          GitHub Pages and repository automation
└── pyproject.toml              Python package, dependencies, and CLI metadata
```

The [CLI and service specification](docs/reference/cli.md),
[language interfaces](docs/reference/cross-language.md) and
[trace algorithm](docs/reference/trace-algorithm.md) describe shipped behavior.
Keep [benchmark plans](docs/design/benchmark.md) and
[search proposals](docs/design/intervention-search.md) in `docs/design/`.
The [original probe](docs/design/history/language-backend-feasibility.md)
records the early experiment. Current probes use the same backends as the CLI.

### Keep one comparison engine

The CLI and VS Code extension are two interfaces to the same implementation:

```text
numerical-diff CLI ───────────────┐
                                  ├─> CompareRequest -> compare_trace()
VS Code -> server.py over stdio ──┘
```

Do not add comparison logic independently to `cli.py`, `server.py`, or the
TypeScript extension. Shared behavior belongs in the Python package—normally
`trace_compare.py`, `sequence_diff.py`, `instrument.py`, or `backends/`—so every
interface receives the same semantics and fixes.

## Making changes

- Keep changes focused and preserve unrelated work in the repository.
- Add or update tests for behavior changes and regressions.
- Update the CLI and website documentation when user-visible behavior changes.
- Keep public APIs, JSON fields, exit codes, and VS Code settings backward
  compatible unless the change intentionally introduces a documented break.
- Do not hand-edit generated extension output in `vscode-extension/dist/` or
  generated benchmark reports unless the change specifically requires it.
- Keep project, PyPI package, benchmark, and extension release versions aligned.

## Tests and checks

Run the complete Python suite from the repository root:

```bash
PYTHONPATH=. pytest -q
```

Run focused checks while iterating:

```bash
PYTHONPATH=. pytest -q tests/test_cli.py tests/test_server.py
PYTHONPATH=. pytest -q tests/test_trace_compare.py
python -m benchmarks.run --case precision_variance
```

The extension tests launch the Python stdio service with NumPy installed.
They use `NUMERICAL_DIFF_PYTHON`, the repository virtual environment, or the
system Python in that order. Run the following commands for the extension.

```bash
cd vscode-extension
npm run compile
node --test tests/*.test.cjs
```

Each page has a unique numeric `nav-order` meta tag for tab ordering. Edit page titles, descriptions and `<main>` content in `docs/*.html`.
Edit the shared header and footer in `scripts/site-layout.html` and the language requirements in `scripts/language-support.html`. Regenerate
the layout, version badge, tabs and section links before previewing the site.

```bash
site_dir=$(mktemp -d)
python3 scripts/build_site.py --output "$site_dir" &&
  python3 -m http.server 8765 --bind 127.0.0.1 --directory "$site_dir"
```

The output directory must be new or empty. Each build checks local links and
anchors against the exact Pages files. Run `python3 scripts/build_site.py --check`
to validate a temporary deployment without changing the source pages.

Then open <http://127.0.0.1:8765/> and check every top-level page at desktop and
mobile widths.

Before submitting a change, also run:

```bash
git diff --check
python scripts/check_versions.py
```

Release maintainers should follow [`RELEASING.md`](RELEASING.md). The public repository deploys documentation changes from `main`. Publishing a formal GitHub Release there starts PyPI and optional Marketplace publication.

## Adding a benchmark

Place a new case under the appropriate variation group and register it in
`benchmarks/manifest.json`. Each case should provide explicit inputs, metadata,
directly inspectable source implementations, and an independently justified
expected relationship. Do not silently substitute unavailable languages,
frameworks, or hardware.

See `benchmarks/README.md` and `docs/design/benchmark.md` for the benchmark
contract and taxonomy.

## Pull requests

Describe the behavior being changed, why it belongs at the selected layer, and
how it was verified. Include representative CLI output or extension screenshots
when they make a user-facing change easier to review. Call out unavailable
external compilers or runtimes instead of reporting those checks as passing.

By contributing, you agree that your contribution is licensed under the
repository's Apache-2.0 license.

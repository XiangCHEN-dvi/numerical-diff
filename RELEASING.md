# Releasing numerical-diff

Use `origin` (`XiangCHEN-dvi/numerical_diff`) for daily development. For major
updates, manually sync a snapshot with a history free of `reports/` to
`public` (`XiangCHEN-dvi/numerical-diff`). Only this public repository can run
the Pages deployment and release jobs. CI remains available in both repositories.
Publishing a non-prerelease GitHub Release triggers package publication.

## One-time repository setup

All settings below belong to the public GitHub repository
`XiangCHEN-dvi/numerical-diff`.

### GitHub Pages

In **Settings → Pages → Build and deployment**, select **GitHub Actions**. A push
to `main` that changes the HTML pages, assets, `.nojekyll`, generator, layout, `VERSION`
or Pages workflow deploys the site automatically. The workflow runs `python3 scripts/build_site.py --output _site` and uploads
that same directory only after its local links and HTML anchors pass validation.
The upload contains top-level HTML pages, non-hidden files under `assets/` and
`.nojekyll`. Link to reference and design notes on GitHub. You can also run
the Pages workflow manually.

### Trusted Publishing with GitHub Actions (OIDC)

Create both GitHub environments below. In each registry, trust GitHub owner
`XiangCHEN-dvi` and repository `numerical-diff` with the matching workflow
filename and environment.

| Registry | Project or publisher | Workflow | GitHub environment |
| --- | --- | --- | --- |
| PyPI | Project `numerical-diff` | `release.yml` | `pypi` |
| Visual Studio Marketplace | Publisher `XiangCHEN` | `release-vscode.yml` | `vscode-marketplace` |

When migrating from the combined workflow, replace the Marketplace policy
for `release.yml` with one for `release-vscode.yml`. Keep the PyPI policy.
Allow release tags and, for manual retries, `main` in environment deployment rules.

Both jobs request short-lived credentials with `id-token: write`. Neither
environment needs secrets or variables. Consider adding required reviewers
to approve deployments.

For a new PyPI project, set up a pending Trusted Publisher. The first
successful publication creates the project.

The extension publisher is set in `vscode-extension/package.json`. To enable
Marketplace publication, set `VSCODE_MARKETPLACE_ENABLED` to `true` under
**Settings → Secrets and variables → Actions → Variables → Repository variables**.
When disabled, the release still includes the VSIX as a downloadable asset.

## Prepare a release

From a clean working tree, set the version everywhere with one command:

```bash
python scripts/set_version.py 0.0.2
python scripts/check_versions.py
```

Review the changes, update release notes, and run the normal test suites. Commit
and push those changes only when the release is ready.

Perform releases from the sanitized public branch whose complete history omits
`reports/`. Never push `main` or a tag from the origin-only history directly to
the public remote: Git remote names do not filter tracked paths or commit
history.

After committing the reviewed internal release, manually copy the tracked
files from that commit into a separate, clean checkout of the public repository.
Exclude the top-level `reports/` directory and preserve the public checkout's
own `.git` directory. Include tracked dotfiles such as `.github/workflows/`.
Remove files that disappeared since the previous release.

Review the staged changes, verify that `git ls-files -- reports/` prints
nothing, and run the version checks and tests in the public checkout.
Commit the snapshot on public `main` and push it. For the first release
in an empty public repository, this creates an independent root commit.

Create a tag matching `VERSION` on that public branch, then publish a GitHub
Release for the tag. For example, from a public checkout with its remote named `public`:

```bash
git tag -a v0.0.2 -m "numerical-diff 0.0.2"
git push public v0.0.2
```

Publishing a stable GitHub Release starts two independent workflows. Both
verify the tag against the versions in the tagged source. Each attaches its
own files to the release before publishing to its registry.

- **Publish to PyPI** runs the Python tests and full benchmark suite, builds
  and checks the wheel and source distribution, then publishes both to PyPI.
- **Publish to VS Code Marketplace** compiles and tests the extension,
  builds the VSIX and publishes it when the Marketplace switch is enabled.
  This workflow can finish before the Python benchmarks complete.

## Retry one registry

If the release assets are complete and the registry upload failed, check
that the version is still missing from that registry. In GitHub Actions,
select the affected workflow, choose **Run workflow** on `main`, and enter
the existing release tag (for example, `v0.0.1`). The retry uses the current
publishing tools from `main` and verifies the original files against the
SHA-256 digests on the published GitHub Release. It skips building, testing,
and attaching files. The other registry is unaffected.

Drafts, prereleases and missing or mismatched files cannot be retried this
way. For a code change or an already published version, release a new patch
version. Never move an existing release tag.

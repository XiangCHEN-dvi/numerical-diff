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

Create both GitHub environments below. Configure each registry to trust GitHub
owner `XiangCHEN-dvi`, repository `numerical-diff`, and workflow `release.yml`.
Use the matching environment name in each registry.

| Registry | Project or publisher | GitHub environment |
| --- | --- | --- |
| PyPI | Project `numerical-diff` | `pypi` |
| Visual Studio Marketplace | Publisher `XiangCHEN` | `vscode-marketplace` |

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

Publishing the corresponding non-prerelease GitHub Release starts `release.yml`.
Prereleases are intentionally not published to package registries. The workflow:

1. rejects a tag that does not match every repository version;
2. runs the Python and VS Code tests and the full benchmark suite on a CPU runner;
3. builds and validates the Python sdist and wheel;
4. builds the VSIX;
5. attaches all artifacts to the GitHub Release;
6. publishes the Python distributions to PyPI;
7. publishes the VSIX only when Marketplace publishing is enabled.

Asset attachment requires both builds and the full benchmark suite to pass. Both registry jobs wait for successful attachment. They then run independently. PyPI and Marketplace versions are immutable. If publication partially succeeds,
fix the problem and publish a new patch version instead of trying to replace an
already uploaded artifact.

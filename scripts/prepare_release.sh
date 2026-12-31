#!/usr/bin/env bash
# Automatic releases check the tagged source. Retries use the original release
# files with the publishing tools from main, even for older releases.
set -euo pipefail

[[ "$RELEASE_TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid release tag" >&2; exit 1; }
version=${RELEASE_TAG#v}
case "$GITHUB_EVENT_NAME" in
  release)
    python3 scripts/check_versions.py --tag "$RELEASE_TAG"
    ;;
  workflow_dispatch)
    case "$1" in
      pypi) files=("numerical_diff-$version-py3-none-any.whl" "numerical_diff-$version.tar.gz") ;;
      vscode) files=("numerical-diff-extension-$version.vsix") ;;
      *) exit 1 ;;
    esac
    metadata=$(gh release view "$RELEASE_TAG" --json tagName,isDraft,isPrerelease,assets)
    jq -e --arg tag "$RELEASE_TAG" \
      '.tagName == $tag and .isDraft == false and .isPrerelease == false' <<< "$metadata" >/dev/null
    mkdir recovered
    for file in "${files[@]}"; do
      digest=$(jq -er --arg file "$file" '.assets[] | select(.name == $file) | .digest' <<< "$metadata")
      [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || exit 1
      gh release download "$RELEASE_TAG" --pattern "$file" --dir recovered
      echo "${digest#sha256:}  recovered/$file" | sha256sum -c -
    done
    ;;
  *) exit 1 ;;
esac
echo "version=$version" >> "$GITHUB_OUTPUT"

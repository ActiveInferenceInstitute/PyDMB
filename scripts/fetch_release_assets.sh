#!/usr/bin/env bash
# fetch_release_assets.sh — restore the historical analysis outputs from their GitHub releases.
# Each Network-Dynamics/Outputs/analysis_outputs/<run>/release-manifest.tsv lists the files of one
# release, tag outputs-<run> (columns: asset, bytes, sha256, path). Files already present with the
# right SHA-256 are skipped; every download is checked before it is moved into place.
# The repository is private, so downloads go through an authenticated `gh` (gh auth login).
#   scripts/fetch_release_assets.sh            every run (about 545 MB)
#   scripts/fetch_release_assets.sh <pattern>  only paths matching a grep -E pattern, e.g. p0.10_n10
set -euo pipefail
cd "$(dirname "$0")/.."
repo=ActiveInferenceInstitute/PyDMB
for manifest in Network-Dynamics/Outputs/analysis_outputs/*/release-manifest.tsv; do
  run=$(basename "$(dirname "$manifest")")
  tail -n +2 "$manifest" | grep -E -- "${1:-.}" | while IFS=$'\t' read -r asset bytes sha path; do
    if [ -f "$path" ] && echo "$sha  $path" | sha256sum -c --status; then continue; fi
    mkdir -p "$(dirname "$path")"
    rm -f "$path.part"
    gh release download "outputs-$run" --repo "$repo" --pattern "$asset" --output "$path.part"
    echo "$sha  $path.part" | sha256sum -c --status || { echo "checksum mismatch: $asset" >&2; rm -f "$path.part"; exit 1; }
    mv "$path.part" "$path"; echo "fetched $path ($bytes bytes)"
  done
done

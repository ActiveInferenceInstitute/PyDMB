#!/usr/bin/env bash
# fetch_release_assets.sh — restore the analysis outputs from their GitHub releases.
# Each Network-Dynamics/Outputs/<set>/<run>/release-manifest.tsv lists the files of one release
# (columns: asset, bytes, sha256, path). The set analysis_outputs is historical, tag outputs-<run>;
# corrected_outputs is the December 2026 rerun, tag outputs-corrected-<run>. Files already present with the
# right SHA-256 are skipped; every download is checked before it is moved into place.
# The repository is private, so downloads go through an authenticated `gh` (gh auth login).
#   scripts/fetch_release_assets.sh            every run of both sets (over 1 GB)
#   scripts/fetch_release_assets.sh corrected_outputs   only the corrected set
#   scripts/fetch_release_assets.sh <pattern>  only paths matching a grep -E pattern, e.g. p0.10_n10
set -euo pipefail
cd "$(dirname "$0")/.."
repo=ActiveInferenceInstitute/PyDMB
for manifest in Network-Dynamics/Outputs/{analysis,corrected}_outputs/*/release-manifest.tsv; do
  [ -f "$manifest" ] || continue
  run=$(basename "$(dirname "$manifest")")
  case "$manifest" in */corrected_outputs/*) tag="outputs-corrected-$run" ;; *) tag="outputs-$run" ;; esac
  if [ "$tag" != "outputs-$run" ] && ! gh release view "$tag" --repo "$repo" >/dev/null 2>&1; then
    echo "$tag is not published yet; run scripts/rerun_outputs.py to make these files" >&2; continue
  fi
  tail -n +2 "$manifest" | grep -E -- "${1:-.}" | while IFS=$'\t' read -r asset bytes sha path; do
    if [ -f "$path" ] && echo "$sha  $path" | sha256sum -c --status; then continue; fi
    mkdir -p "$(dirname "$path")"
    rm -f "$path.part"
    gh release download "$tag" --repo "$repo" --pattern "$asset" --output "$path.part"
    echo "$sha  $path.part" | sha256sum -c --status || { echo "checksum mismatch: $asset" >&2; rm -f "$path.part"; exit 1; }
    mv "$path.part" "$path"; echo "fetched $path ($bytes bytes)"
  done
done

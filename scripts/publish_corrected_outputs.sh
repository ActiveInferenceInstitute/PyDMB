#!/usr/bin/env bash
# publish_corrected_outputs.sh — publish the corrected outputs as GitHub releases.
#
#   scripts/publish_corrected_outputs.sh DIR
#
# DIR holds pydmb-corrected-<run>.zip for each run. Needs `gh` signed in with permission to
# create releases. For each run it checks every file against the committed manifest, uploads to a
# draft release, checks the uploaded sizes and names, publishes, and adds a note to the older
# release. It can be run again after an interruption; published releases are left alone.
set -euo pipefail
[ $# -eq 1 ] || { sed -n '2,10p' "$0"; exit 2; }
zips=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."
repo=ActiveInferenceInstitute/PyDMB
source_commit=3303912fff46c4f9b9f671460f4ddbef7d7d21ac
scratch=$(mktemp -d); trap 'rm -rf "$scratch"' EXIT
if command -v sha256sum >/dev/null; then sha() { sha256sum "$@"; }; else sha() { shasum -a 256 "$@"; }; fi

for run in p0.10_n10 p0.10_n20 p0.20_n10 p0.20_n20; do
  tag="outputs-corrected-$run"
  meta="$PWD/Network-Dynamics/Outputs/corrected_outputs/$run"
  state=$(gh release view "$tag" --repo "$repo" --json isDraft --jq .isDraft 2>/dev/null || echo none)
  if [ "$state" != false ]; then
    mkdir "$scratch/$run"
    unzip -q "$zips/pydmb-corrected-$run.zip" -d "$scratch/$run"
    tail -n +2 "$meta/release-manifest.tsv" | awk -F'\t' '{print $3 "  " $1}' | sort -k2 > "$scratch/$run.want"
    (cd "$scratch/$run" && sha ./* | sed 's#\./##' | sort -k2) > "$scratch/$run.have"
    cmp -s "$scratch/$run.want" "$scratch/$run.have" || { echo "$run: files do not match the manifest" >&2; exit 1; }
    [ "$state" = true ] || gh release create "$tag" --repo "$repo" --draft --latest=false \
      --target "$source_commit" --title "PyDMB corrected analysis outputs, run $run" --notes-file "$meta/release-notes.md"
    echo "$run: uploading $(wc -l < "$scratch/$run.want" | tr -d ' ') files"
    (cd "$scratch/$run" && find . -type f | sort | xargs -n 40 gh release upload "$tag" --repo "$repo" --clobber)
    gh release view "$tag" --repo "$repo" --json assets --jq '.assets[] | "\(.name)\t\(.size)"' | sort > "$scratch/$run.up"
    tail -n +2 "$meta/release-manifest.tsv" | cut -f1,2 | sort | cmp -s - "$scratch/$run.up" \
      || { echo "$run: uploaded files differ from the manifest; run this again" >&2; exit 1; }
    gh release edit "$tag" --repo "$repo" --draft=false --latest=false
    rm -rf "${scratch:?}/$run"
  fi
  old=$(gh release view "outputs-$run" --repo "$repo" --json body --jq .body)
  case "$old" in *"$tag"*) ;; *)
    printf '%s\n\n%s\n' "**Superseded on 23 December 2026. Kept as history.** Do not use the transfer entropy, information flow, mutual information, blanket or dysfunction values here: the code that made them had errors, corrected in #24 and #25. Use [\`$tag\`](https://github.com/$repo/releases/tag/$tag)." "$old" \
      | gh release edit "outputs-$run" --repo "$repo" --notes-file - ;;
  esac
  echo "$run: done"
done

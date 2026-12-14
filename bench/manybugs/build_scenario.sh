#!/usr/bin/env bash
# Build one ManyBugs scenario as a Docker image, ready to time.
#
# Usage: bench/manybugs/build_scenario.sh <name>
#   <name> is a row in bench/manybugs/scenarios.csv (e.g. gzip-bug1).
#   MANYBUGS_DIR points at a clone of https://github.com/squaresLab/ManyBugs
#   (default: ~/ManyBugs). The clone is not modified.
#
# What it does, and why:
#   1. Builds the base images the scenario needs, if they are missing.
#   2. Downloads the scenario tarball on the host. The old Ubuntu inside the
#      container does not trust the UMass site's current TLS certificate, so
#      the original in-container wget fails.
#   3. Writes a patched copy of Dockerfile.bug that COPYs the tarball in
#      instead of downloading it, then builds the image tagged <name>.
set -euo pipefail

name=${1:?usage: $0 <name from scenarios.csv>}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mb=${MANYBUGS_DIR:-$HOME/ManyBugs}
[ -d "$mb/.git" ] || { echo "ManyBugs clone not found at $mb (set MANYBUGS_DIR)"; exit 1; }

row=$(awk -F, -v n="$name" 'NR>1 && $1==n' "$here/scenarios.csv")
[ -n "$row" ] || { echo "no row '$name' in scenarios.csv"; exit 1; }
IFS=, read -r _ project scenario perl <<<"$row"

have() { docker image inspect "$1" >/dev/null 2>&1; }

# 1. base images
if [ "$project" = gzip ]; then
  have squareslab/manybugs:gzip || docker build -f "$mb/Dockerfile.gzip" -t squareslab/manybugs:gzip "$mb"
else
  have squareslab/manybugs:base || docker build -t squareslab/manybugs:base "$mb"
  have "squareslab/manybugs:$project" || docker build -t "squareslab/manybugs:$project" "$mb/$project"
fi

# 2. scenario tarball, downloaded on the host into a private build dir
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
cp -r "$mb/$project/." "$ctx/"
url="https://repairbenchmarks.cs.umass.edu/ManyBugs/scenarios/$scenario.tar.gz"
cache="$here/.cache/$scenario.tar.gz"
mkdir -p "$here/.cache"
[ -s "$cache" ] || curl -fL -o "$cache" "$url"
cp "$cache" "$ctx/scenario.tar.gz"

# 3. patched Dockerfile: COPY the tarball instead of wget
sed -e 's#^RUN wget .*#COPY --chown=docker scenario.tar.gz ./\nRUN \\#' \
    -e '/^[[:space:]]*-O scenario\.tar\.gz/d' \
    "$ctx/Dockerfile.bug" > "$ctx/Dockerfile.local"
grep -q 'COPY --chown=docker scenario.tar.gz' "$ctx/Dockerfile.local" \
  || { echo "patch did not apply to $project/Dockerfile.bug"; exit 1; }
if grep -q 'repairbenchmarks.cs.umass.edu' "$ctx/Dockerfile.local"; then
  echo "patched Dockerfile still downloads from UMass; check $project/Dockerfile.bug"; exit 1
fi

args=(--build-arg "scenario=$scenario")
[ -n "$perl" ] && args+=(--build-arg "perl=$perl")
docker build "${args[@]}" -f "$ctx/Dockerfile.local" -t "$name" "$ctx"
echo "built image $name"

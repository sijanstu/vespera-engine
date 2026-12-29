#!/bin/sh
# Build the Vespera landing page with Blood itself (anomalyco/blood-web, pinned).
# Usage: sh site/build.sh [out_dir]   (default: ../retina relative to site/)
set -eu

BLOOD_WEB_REPO="${BLOOD_WEB_REPO:-https://github.com/anomalyco/blood-web.git}"
BLOOD_WEB_REV="${BLOOD_WEB_REV:-49f7dca595840836a4edbdd2894113de9f5e3cd0}"
BLOOD_BIN="${BLOOD_BIN:-blood}"
OUT_DIR="${1:-../retina}"

cd "$(dirname "$0")"

if [ ! -d .blood-web/pkg/web ]; then
  if [ -n "${BLOOD_WEB_DIR:-}" ]; then
    ln -s "$BLOOD_WEB_DIR" .blood-web
  else
    rm -rf .blood-web
    git init -q .blood-web
    git -C .blood-web remote add origin "$BLOOD_WEB_REPO"
    git -C .blood-web fetch -q --depth 1 origin "$BLOOD_WEB_REV"
    git -C .blood-web checkout -q FETCH_HEAD
  fi
fi

mkdir -p target
export BLOOD_CALLS=off
"$BLOOD_BIN" check
"$BLOOD_BIN" lint
"$BLOOD_BIN" build vespera_site.main -o target/site-build
rm -rf "$OUT_DIR/assets"
./target/site-build "$OUT_DIR"

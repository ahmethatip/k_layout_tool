#!/usr/bin/env bash
# install.sh — Install Series Resistance Extractor (2.5D FEM) into KLayout on Linux / macOS
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${HOME}/.klayout/salt/series_r_fem"

echo "Installing series_r_fem into: ${TARGET_DIR}"
rm -rf "${TARGET_DIR}"
mkdir -p "${TARGET_DIR}"

cp "${REPO_DIR}/grain.xml" "${TARGET_DIR}/"
cp "${REPO_DIR}/README.md" "${TARGET_DIR}/"
cp -R "${REPO_DIR}/python" "${TARGET_DIR}/"
cp -R "${REPO_DIR}/pymacros" "${TARGET_DIR}/"
cp -R "${REPO_DIR}/tech" "${TARGET_DIR}/"

echo ""
echo "Installed successfully!"
echo "Restart KLayout and open: Tools -> Series Resistance Extractor (2.5D FEM)... (Ctrl+Shift+R)"

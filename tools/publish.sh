#!/usr/bin/env bash
# Run from an extracted project archive or the Git checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=yonidavidson/astro-tree-rs
test "$(gh api user --jq .login)" = yonidavidson || { echo 'Use gh auth login as yonidavidson first.'; exit 1; }
if ! gh repo view "$repo" >/dev/null 2>&1; then
  gh repo create "$repo" --public --description 'Astronomical dendrograms in Rust with Python bindings'
fi
if [[ ! -d .git ]]; then
  git init -b main
  git add .gitignore Cargo.toml Cargo.lock README.md LICENSE *.py *.txt pyproject.toml python src docs tools
  git commit -m 'Build astronomical dendrograms in Rust and visualize the results'
fi
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push "https://github.com/$repo.git" HEAD:refs/heads/main
if ! gh api "repos/$repo/pages" >/dev/null 2>&1; then
  gh api -X POST "repos/$repo/pages" -f 'source[branch]=main' -f 'source[path]=/docs'
fi
gh api "repos/$repo/pages" --jq '{url: .html_url, source: .source, status: .status}'

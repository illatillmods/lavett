#!/bin/sh
# Install Lavett as an isolated tool, then connect the AI apps found on this machine.
#
#   sh install.sh [--package SPEC] [--sha256 HEX] [--lexical] [--pdf] [--offline] [--no-setup] [--uninstall]
#
#   --package SPEC   what to install (default: this source checkout); a wheel path or a pip spec
#   --sha256 HEX     refuse a wheel whose SHA-256 differs
#   --lexical        the smallest install: recall by matching words only (no embedding model or runtime)
#   --pdf            add PDF text extraction
#   --offline        download no model during setup (`lavett models get embedder --from DIR` later)
#   --no-setup       install only; run `lavett setup` yourself later
#   --uninstall      remove Lavett from your AI apps, then the tool (your memory is kept)
#
# The recommended install includes recall by meaning: a 23 MB local embedding model and its CPU runtime
# (onnxruntime, tokenizers, numpy: about 55 MB to download, about 160 MB on disk), all on this computer.
# Uses uv when available, else pipx, else pip --user. Nothing here deletes stored memory.
set -eu

here=$(cd "$(dirname "$0")" && pwd)
package="$here"
sha=''
extras='semantic'
recall='--semantic'
offline=''
setup=1
uninstall=0
while [ $# -gt 0 ]; do
  case "$1" in
    --package) package="$2"; shift 2 ;;
    --sha256) sha="$2"; shift 2 ;;
    --semantic) shift ;;  # the default now; kept for older instructions
    --lexical) extras=$(printf '%s' "$extras" | sed 's/semantic,\{0,1\}//; s/,$//'); recall='--lexical'; shift ;;
    --pdf) extras="${extras:+$extras,}pdf"; shift ;;
    --offline) offline='--offline'; shift ;;
    --no-setup) setup=0; shift ;;
    --uninstall) uninstall=1; shift ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "install.sh: unknown option $1" >&2; exit 2 ;;
  esac
done

if [ "$uninstall" = 1 ]; then
  if command -v lavett >/dev/null 2>&1; then lavett uninstall || true; fi
  if command -v uv >/dev/null 2>&1 && uv tool list 2>/dev/null | grep -q '^lavett '; then uv tool uninstall lavett;
  elif command -v pipx >/dev/null 2>&1 && pipx list 2>/dev/null | grep -q 'lavett'; then pipx uninstall lavett;
  else python3 -m pip uninstall -y lavett; fi
  echo "Lavett removed. Your memory is still in \${LAVETT_HOME:-~/.local/state/lavett} (delete it yourself if you want)."
  exit 0
fi

if [ -n "$sha" ]; then
  if [ ! -f "$package" ]; then echo "install.sh: --sha256 needs a wheel file for --package" >&2; exit 2; fi
  actual=$( (sha256sum "$package" 2>/dev/null || shasum -a 256 "$package") | cut -d' ' -f1)
  if [ "$actual" != "$sha" ]; then echo "install.sh: SHA-256 mismatch ($actual)" >&2; exit 3; fi
fi

spec="$package"
if [ -n "$extras" ]; then
  if [ -d "$package" ] || [ -f "$package" ]; then spec="lavett[$extras] @ file://$(cd "$(dirname "$package")" && pwd)/$(basename "$package")";
  else spec=$(printf '%s' "$package" | sed "s/^\([A-Za-z0-9_.-]*\)/\1[$extras]/"); fi
fi

install() {
  if command -v uv >/dev/null 2>&1; then uv tool install --force "$1"
  elif command -v pipx >/dev/null 2>&1; then pipx install --force "$1"
  else python3 -m pip install --user --upgrade "$1"; fi
}
if ! install "$spec"; then
  case "$extras" in
    *semantic*)
      # Offline, or no runtime wheel for this platform: install without it; recall then matches words only.
      echo "install.sh: the recall-by-meaning runtime could not be installed; installing the lexical version." >&2
      extras=$(printf '%s' "$extras" | sed 's/semantic,\{0,1\}//; s/,$//'); recall='--lexical'
      spec="$package"
      if [ -n "$extras" ]; then
        if [ -d "$package" ] || [ -f "$package" ]; then spec="lavett[$extras] @ file://$(cd "$(dirname "$package")" && pwd)/$(basename "$package")";
        else spec=$(printf '%s' "$package" | sed "s/^\([A-Za-z0-9_.-]*\)/\1[$extras]/"); fi
      fi
      install "$spec" ;;
    *) exit 1 ;;
  esac
fi

if ! command -v lavett >/dev/null 2>&1; then
  echo "Installed, but 'lavett' is not on PATH. Add your tool directory to PATH (for uv: 'uv tool update-shell')." >&2
  exit 0
fi
lavett --version
if [ "$setup" = 1 ]; then lavett setup $recall $offline; fi

#!/usr/bin/env bash
# Read-only audit. Keep reports private.
set -euo pipefail
umask 077
cd "$(git rev-parse --show-toplevel)"
[[ $(git rev-parse --is-shallow-repository) == false ]]
command -v gitleaks >/dev/null
out=$(mktemp -d "${TMPDIR:-/tmp}/dyadelta-audit.XXXXXXXX")
git fsck --full > "$out/fsck.txt" 2>&1
git for-each-ref --format='%(refname) %(objectname) %(taggeremail)' > "$out/refs.txt"
git log --all --format='%H %an <%ae> %cn <%ce>' > "$out/authors.txt"
git log --all --format='%H%n%B' > "$out/messages.txt"
git log --all --full-history --name-only --format= | sort -u > "$out/paths.txt"
git ls-files > "$out/tracked.txt"
status=0
gitleaks git --log-opts='--all' --redact=100 --max-archive-depth=2 --max-decode-depth=2 --report-format=json --report-path="$out/history.json" . || status=$?
gitleaks dir --redact=100 --max-archive-depth=2 --max-decode-depth=2 --report-format=json --report-path="$out/tree.json" . || status=$?
echo "Review private audit reports in $out"
exit "$status"

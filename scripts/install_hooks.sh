#!/usr/bin/env bash
# Installs a pre-push hook that runs scripts/check_claims.py on every pushed commit:
# published numbers must match their records, and a change to claim lines must carry
# a review under docs/reviews/. Run once per clone: bash scripts/install_hooks.sh
# git push --no-verify skips the hook, so it is a local aid, not a guarantee.
set -euo pipefail

hooks=$(git rev-parse --git-path hooks)
hook="$hooks/pre-push"
mkdir -p "$hooks"
if [ -e "$hook" ] && ! grep -q "check_claims.py" "$hook"; then
  echo "$hook exists and is not ours; add this line to it instead:" >&2
  echo '  python3 "$(git rev-parse --show-toplevel)/scripts/check_claims.py" --rev "$local_sha" --base origin/main' >&2
  exit 1
fi

cat > "$hook" <<'HOOK'
#!/bin/sh
# Installed by scripts/install_hooks.sh.
root=$(git rev-parse --show-toplevel)
base=$(git symbolic-ref -q --short refs/remotes/origin/HEAD 2>/dev/null || echo origin/main)
status=0
while read -r local_ref local_sha remote_ref remote_sha; do
  case "$local_sha" in *[!0]*) ;; *) continue ;; esac  # branch deletion
  echo "check_claims: $local_ref"
  # run the checker as committed in the pushed revision, not the working copy
  tmp=$(mktemp)
  if git show "$local_sha:scripts/check_claims.py" > "$tmp" 2>/dev/null; then
    python3 "$tmp" --root "$root" --rev "$local_sha" --base "$base" || status=1
  else
    echo "check_claims: $local_sha has no scripts/check_claims.py" >&2
    status=1
  fi
  rm -f "$tmp"
done
exit $status
HOOK
chmod +x "$hook"

test -x "$hook" && grep -q "check_claims.py" "$hook"
echo "installed $hook"

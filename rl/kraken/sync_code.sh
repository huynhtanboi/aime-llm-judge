#!/usr/bin/env bash
# Run on devdsk: package the code pods need (rl/, judge.py, data/problems/; tracked + untracked-not-ignored files)
# into an immutable content-addressed key code/aime-<id>.tar.gz, <id> = first 16 hex of the tar's sha256. The package
# embeds CODE_ID and the git HEAD it was built on. Prints the id on the last line. (Pattern: LBR kraken/sync_code.sh.)
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
{ git ls-files -z -- rl judge.py data/problems; git ls-files -z --others --exclude-standard -- rl judge.py data/problems; } |
  sort -zu > "$tmp/files"
tar --owner=0 --group=0 --numeric-owner --sort=name --mtime='2026-01-01' --null -cf "$tmp/code.tar" -T "$tmp/files"
id=$(sha256sum "$tmp/code.tar" | cut -c1-16)
printf '%s\n%s%s\n' "$id" "$(git rev-parse HEAD)" "$(git diff --quiet HEAD -- rl judge.py data/problems || echo '+dirty')" > "$tmp/CODE_ID"
tar -rf "$tmp/code.tar" --owner=0 --group=0 --numeric-owner -C "$tmp" CODE_ID
gzip -n -f "$tmp/code.tar"
key=s3://agi-dataprep-us-east-1/louislzh/code/aime-$id.tar.gz
aws s3 ls "$key" >/dev/null 2>&1 || aws s3 cp "$tmp/code.tar.gz" "$key" --only-show-errors
got=$(aws s3 cp "$key" - | tar -xzO CODE_ID | head -1)
[ "$got" = "$id" ] || { echo "package $key holds $got" >&2; exit 1; }
echo "code package $key (verified)" >&2
# ap-south-1 pods (B200 queue) cannot read the us-east-1 bucket: mirror the package there too
key2=s3://agi-dataprep-ap-south-1/louislzh/code/aime-$id.tar.gz
aws s3 ls "$key2" >/dev/null 2>&1 || aws s3 cp "$tmp/code.tar.gz" "$key2" --only-show-errors || echo "warning: ap-south-1 mirror of the code package failed" >&2
echo "$id"

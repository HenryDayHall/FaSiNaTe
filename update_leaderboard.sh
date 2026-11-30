#!/usr/bin/env bash
# Update the leaderboard: copy the full samples' figures as plot_observables.sh
# drew them now, <paths.data_dir>/observables/plots/*.pdf and dashboard.html,
# into leaderboard/, replacing what was there, stage it, and commit it with a
# standard message. It doesn't push: it says how. Only the top of the plots
# folder is copied, so the low-cost runs (low_cost_n*/) and the closure tests
# (closure/) are left out.
# paths.data_dir comes from the configuration (configs/default.yaml,
# configs/local.yaml and the files in $FASINATE_CONFIG), as for the other
# scripts.
#
# Usage: ./update_leaderboard.sh
#
#   -h, --help   show this help

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    echo "update_leaderboard.sh exits when something fails, so run it instead of sourcing it" >&2
    return 1
fi
set -euo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; }
die() { echo "update_leaderboard: $*" >&2; exit 1; }

for arg in "$@"; do
    case $arg in
        -h | --help) usage; exit 0 ;;
        *) die "unknown argument '$arg' (see --help)" ;;
    esac
done

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"

# shellcheck source=scripts/load_config.sh
source "$here/scripts/load_config.sh" || exit 1
source_dir=$FASINATE_PATHS_DATA_DIR/observables/plots
target_dir=leaderboard

[[ -d $source_dir ]] || die "there is no $source_dir/ (plot_observables.sh draws it)"
shopt -s nullglob
files=("$source_dir"/*.pdf)
[[ -f $source_dir/dashboard.html ]] && files+=("$source_dir/dashboard.html")
((${#files[@]})) || die "there are no .pdf figures or dashboard.html in $source_dir/"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "$here is not a git repository"

# The leaderboard is what is in the plots folder now, so start it afresh
rm -rf -- "$target_dir"
mkdir -p -- "$target_dir"
cp -p -- "${files[@]}" "$target_dir"/

git add -A -- "$target_dir"

if git diff --cached --quiet -- "$target_dir"; then
    echo "update_leaderboard: the leaderboard is already up to date, nothing to commit"
    exit 0
fi

stamp=$(date -u +"%Y-%m-%d %H:%M UTC")
changed=$(git diff --cached --name-only -- "$target_dir" | wc -l | tr -d ' ')
git commit -q -m "Update leaderboard ($stamp)" \
    -m "Copied <paths.data_dir>/observables/plots/*.pdf and dashboard.html by update_leaderboard.sh; $changed file(s) changed." \
    -- "$target_dir"

branch=$(git rev-parse --abbrev-ref HEAD)
echo "update_leaderboard: committed $changed file(s): $(git log -1 --format='%h %s')"
echo "Now push it:"
echo "    git push origin $branch"

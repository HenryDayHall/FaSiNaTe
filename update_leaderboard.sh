#!/usr/bin/env bash
# Update the leaderboard: copy the dashboard of the full samples as
# plot_observables.sh drew it now, <paths.data_dir>/observables/plots/
# dashboard.html, to leaderboard.html at the top of the repository, stage it,
# and commit it with a standard message. It doesn't push: it says how. The
# dashboard is self-contained (every figure is in it), so nothing else is
# copied; the low-cost runs' dashboards (low_cost_n*/) are left out.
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
dashboard=$FASINATE_PATHS_DATA_DIR/observables/plots/dashboard.html
leaderboard=leaderboard.html

[[ -f $dashboard ]] || die "there is no $dashboard (plot_observables.sh draws it)"
git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "$here is not a git repository"

cp -- "$dashboard" "$leaderboard"
git add -- "$leaderboard"

if git diff --cached --quiet -- "$leaderboard"; then
    echo "update_leaderboard: the leaderboard is already up to date, nothing to commit"
    exit 0
fi

stamp=$(date -u +"%Y-%m-%d %H:%M UTC")
git commit -q -m "Update leaderboard ($stamp)" \
    -m "Copied <paths.data_dir>/observables/plots/dashboard.html to $leaderboard by update_leaderboard.sh." \
    -- "$leaderboard"

branch=$(git rev-parse --abbrev-ref HEAD)
echo "update_leaderboard: committed $(git log -1 --format='%h %s')"
echo "Now push it:"
echo "    git push origin $branch"

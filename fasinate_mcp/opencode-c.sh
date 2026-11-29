# shellcheck shell=bash
# FaSiNaTe's agent tool in opencode-c's box: a hook for opencode-c's launchers
# (opencode-c's lib.sh, "Host services"), e.g. on a Maxwell login node:
#
#   cd my-project                         # the folder the agent works in, /work
#   "$OPENCODE_C"/start_apptainer --image fasinate-box.sif \
#       --hook /path/to/FaSiNaTe/fasinate_mcp/opencode-c.sh
#
# It starts the agent tool's MCP server (scripts/fasinate-mcp) on the host, as
# you, serving on a socket in the launcher's private folder that only Caddy
# reaches, and opencode gets it as the MCP server fasinate. Each run's
# particles are copied to fasinate/ of the project, /work/fasinate/ in the
# box; the agent's data and the server's records are in agent.data_dir of
# FaSiNaTe's configuration, which the box can't see. opencode also gets the
# skill fasinate_mcp/skill/fasinate, on reading the particles. docs/agent.md
# in FaSiNaTe has the rest.

fasinate_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
# The server runs as you, so the agent mustn't be able to change its code
if [[ $fasinate_repo/ == "$(pwd -P)"/* ]]; then
    die "FaSiNaTe ($fasinate_repo) is inside $PWD, where the agent could change the server" \
        "that runs as you; start the box in a project folder of its own"
fi
host_mcp fasinate "$fasinate_repo/scripts/fasinate-mcp" --socket "$(host_socket fasinate)" \
    --results-dir "$PWD/fasinate" --box-path /work
box_skill "$fasinate_repo/fasinate_mcp/skill/fasinate"

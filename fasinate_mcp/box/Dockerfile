# opencode-c's box, with what an agent needs to analyse the particles of
# FaSiNaTe's agent tool (docs/agent.md): Python and numpy. The box has no
# network, so nothing can be installed in it later; add what else the agent
# should have here (e.g. plotting, which AlmaLinux 10 has in EPEL only).
#
#   podman build -t localhost/fasinate-box -f fasinate_mcp/box/Dockerfile fasinate_mcp/box
#   "$OPENCODE_C"/start --image localhost/fasinate-box --hook ...
#
# For apptainer, fasinate-box.def beside this is the same image.
FROM tollerort.desy.de/it-rs/opencode-c:latest

RUN microdnf install -y python3 python3-numpy && \
    microdnf clean all

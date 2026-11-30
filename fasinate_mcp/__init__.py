"""The agent tool: FaSiNaTe as an MCP server, for an agent harness such as
opencode in opencode-c's box (docs/agent.md has the design and how to run it).

An agent asks for a particle gun; the server plans it as the pipeline plans
anything (ddml_bench.graph.make_plan, with the scenario agent_gun in a
configuration of the request's own), submits its tasks as slurm jobs of the
user who started it, within the caps of the configuration's agent section,
and hands the reconstructed particles back as an .npz file in the folder the
box was started in.

  settings.py    the agent section of the configuration, and where things go
  request.py     a gun request: checked, normalised, its run_id and its
                 configuration
  simulators.py  what each simulator is and covers (list_simulators)
  estimate.py    the time a request takes, from the timing table, the
                 reconstructions' logs and the agent's own finished jobs
  slurm.py       squeue, sbatch and scancel for the agent's jobs, its lanes,
                 its caps and the lock
  runs.py        the runs: their records, submitting them, their status and
                 particles
  service.py     the tools, as plain functions of plain values
  server.py      the MCP server (needs the mcp package, in the environment of
                 fasinate_mcp/pyproject.toml), and its command line

Only server.py needs more than the pipeline's own Python (PyYAML and numpy),
so the rest is tested with the pipeline's tests (tests/test_agent.py), on
Python 3.9 too.
"""

__version__ = "0.1.0"

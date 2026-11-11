# Slurm examples

These are the launchers used on the Harvard FASRC cluster. They are **examples,
not a portable interface** — partitions, accounts and the container image are
site-specific, and the scripts in `scripts/` above are what the documentation
refers to. Copy one and edit the `#SBATCH` header for your site.

The one thing worth copying regardless of site: both RL examples start PVAtlas
and wait for `/health` *before* launching training. An agent whose retrieval
service is down does not crash — it gets empty tool results and quietly learns
to answer from parametric memory, which looks like a mediocre run rather than a
broken one.

"""The third loop: what the planner learns across games (MEMORY.md).

Nothing here runs inside a game. Games are ingested into MongoDB after they are
played, priors are aggregated between runs, and an agent reads a frozen snapshot
once at construction - so the Tactical Loop's 16 ms budget never meets a query.
"""

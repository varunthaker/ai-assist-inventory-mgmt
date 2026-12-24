"""Agents: each one is a harness Agent -- a prompt, permissions, an LLM and limits.

    orchestrator.py  -- chats with the user (POST /chat), has memory
    planner.py       -- turns the replenishment plan into draft orders (READ + WRITE)
    reviewer.py      -- checks one draft against the policies (READ only)
"""

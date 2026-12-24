"""Agent harness: everything around the LLM that lets it act.

Generic -- nothing here knows about warehouses. app/tools/registry.py and
app/agents/ connect it to this project.

    tools.py  -- turn functions into tools the LLM can call, run them safely
    types.py  -- shared data shapes (Permission, ToolResult, ...)
"""

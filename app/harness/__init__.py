"""Agent harness: everything around the LLM that lets it act.

Generic -- nothing here knows about warehouses. app/tools/registry.py and
app/agents/ connect it to this project.

    tools.py  -- turn functions into tools the LLM can call, run them safely
    llm.py    -- the LLM behind one method: complete(messages, tools)
    loop.py   -- the agent loop: LLM -> tools -> LLM ... -> answer
    memory.py -- remember each conversation (last 5 questions), one turn at a time
    agent.py  -- an Agent: prompt + permissions + LLM + limits (+ memory)
    events.py -- what happens in a run, reported to listeners (logging, ...)
    context.py -- the current run (id + shared token budget), for agents calling agents
    types.py  -- shared data shapes (Permission, ToolResult, LLMReply, RunResult, ...)
"""

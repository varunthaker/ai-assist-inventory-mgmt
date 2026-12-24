"""Agent: the loop, configured.

The loop is the same for every agent. What makes agents different is
configuration -- a name, a prompt (its job and rules), its permissions (which
tool groups it gets; extra_tools grants single tools outside the groups), its
LLM, limits (steps, tokens), and whether it remembers a chat:

    reviewer = Agent(name="reviewer", prompt="You review draft orders ...",
                     permissions={READ}, registry=registry, llm=llm)
    result = reviewer.run("Review these drafts: ...")

A new agent is a few lines, not a new program.

Memory: the agent the user talks to has one, so follow-ups work. Sub-agents
have none: each run is a fresh task with a short brief (context isolation).
"""

from app.harness.context import Budget
from app.harness.events import Listener, Tracer
from app.harness.llm import LLM
from app.harness.loop import run_loop
from app.harness.memory import ConversationMemory
from app.harness.tools import Tool, ToolRegistry
from app.harness.types import Permission, RunResult


class Agent:
    def __init__(
        self,
        name: str,
        prompt: str,
        permissions: set[Permission],
        registry: ToolRegistry,
        llm: LLM,
        max_steps: int = 8,
        max_tokens: int | None = None,
        memory: ConversationMemory | None = None,
        listeners: list[Listener] | tuple[Listener, ...] = (),
        extra_tools: list[Tool] | tuple[Tool, ...] = (),
    ) -> None:
        self.name = name
        self.prompt = prompt
        self.permissions = set(permissions)
        # Taken once, at creation: the tools this agent may see and use --
        # its permission groups, plus single tools granted by name.
        self.toolbox = registry.toolbox(self.permissions, extra=extra_tools)
        self.llm = llm
        self.max_steps = max_steps
        self.max_tokens = max_tokens  # token budget per run (unless given a shared one)
        self.memory = memory
        self.listeners = list(listeners)  # receive this agent's events (e.g. logging)

    def run(
        self,
        user_message: str,
        conversation_id: str | None = None,
        parent_run_id: str | None = None,
        budget: Budget | None = None,
    ) -> RunResult:
        """One turn: (load history) -> loop -> (save history).

        parent_run_id: the run that called this agent, if any (sub-agents), so
        traces show who called whom.
        budget: the caller's budget, shared (sub-agents); without it the run
        gets its own budget of max_tokens.

        Raises whatever the LLM API raises; then nothing is saved, so the
        conversation stays as it was before the failed turn.
        """
        tracer = Tracer(
            self.name,
            listeners=self.listeners,
            parent_run_id=parent_run_id,
            conversation_id=conversation_id,
        )
        if self.memory is None:
            return self._loop([], user_message, tracer, budget)

        if not conversation_id:
            raise ValueError(f"Agent '{self.name}' has memory: run() needs a conversation_id.")
        with self.memory.lock(conversation_id):  # one turn at a time per conversation
            history = self.memory.load(conversation_id)
            result = self._loop(history, user_message, tracer, budget)
            self.memory.save(conversation_id, history + result.new_messages)
        return result

    def _loop(
        self, history: list[dict], user_message: str, tracer: Tracer, budget: Budget | None
    ) -> RunResult:
        return run_loop(
            llm=self.llm,
            toolbox=self.toolbox,
            system_prompt=self.prompt,
            history=history,
            user_message=user_message,
            max_steps=self.max_steps,
            max_tokens=self.max_tokens,
            budget=budget,
            tracer=tracer,
        )

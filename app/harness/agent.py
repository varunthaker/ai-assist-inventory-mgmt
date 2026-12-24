"""Agent: the loop, configured.

The loop is the same for every agent. What makes agents different is
configuration -- a name, a prompt (its job and rules), its permissions (which
tools it gets), its LLM, a step limit, and whether it remembers a chat:

    reviewer = Agent(name="reviewer", prompt="You review draft orders ...",
                     permissions={READ}, registry=registry, llm=llm)
    result = reviewer.run("Review these drafts: ...")

A new agent is a few lines, not a new program.

Memory: the agent the user talks to has one, so follow-ups work. Sub-agents
have none: each run is a fresh task with a short brief (context isolation).
"""

from app.harness.llm import LLM
from app.harness.loop import run_loop
from app.harness.memory import ConversationMemory
from app.harness.tools import ToolRegistry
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
        memory: ConversationMemory | None = None,
    ) -> None:
        self.name = name
        self.prompt = prompt
        self.permissions = set(permissions)
        # Taken once, at creation: the tools this agent may see and use.
        self.toolbox = registry.toolbox(self.permissions)
        self.llm = llm
        self.max_steps = max_steps
        self.memory = memory

    def run(self, user_message: str, conversation_id: str | None = None) -> RunResult:
        """One turn: (load history) -> loop -> (save history).

        Raises whatever the LLM API raises; then nothing is saved, so the
        conversation stays as it was before the failed turn.
        """
        if self.memory is None:
            return self._loop([], user_message)

        if not conversation_id:
            raise ValueError(f"Agent '{self.name}' has memory: run() needs a conversation_id.")
        with self.memory.lock(conversation_id):  # one turn at a time per conversation
            history = self.memory.load(conversation_id)
            result = self._loop(history, user_message)
            self.memory.save(conversation_id, history + result.new_messages)
        return result

    def _loop(self, history: list[dict], user_message: str) -> RunResult:
        return run_loop(
            llm=self.llm,
            toolbox=self.toolbox,
            system_prompt=self.prompt,
            history=history,
            user_message=user_message,
            max_steps=self.max_steps,
        )

"""Order review agent: checks one draft order against the company policies.

A sub-agent, started by the plan_orders workflow (step G4) once per draft.
Configuration of the harness Agent:

    permissions  READ only  -- it can look things up but never change anything;
                               the workflow code saves its notes as review_notes
    memory       none       -- every run reviews one draft, from a short brief

Code already enforces what can be calculated (approval limit by value,
trial/probation supplier limits, supplier minimum). The reviewer covers what
needs reading and judgement: the policy text, e.g. emergency purchases or
splitting one need into several orders to stay under an approval limit.
"""

from app.harness.agent import Agent
from app.harness.llm import LLM
from app.harness.tools import ToolRegistry
from app.harness.types import Permission
from app.observability import LogListener
from app.tools.registry import registry as default_registry

PROMPT = (
    "You review one draft purchase order of a warehouse against the company's "
    "procurement policies. You cannot change anything; your notes are stored "
    "with the order for the person who approves it.\n"
    "Search the policies (search_procurement_policy) for the rules that apply "
    "to this order: approval limits, supplier rules, ordering rules, emergency "
    "orders. Check other data with the read tools if the policy needs it (e.g. "
    "other open orders for the same product). The value, required approver, "
    "supplier minimum and supplier limits were already checked by code; do "
    "not recalculate them.\n"
    "Answer in at most 80 words. Start with 'OK' if the order follows the "
    "policies, or 'CONCERN' if a person should look closer, then give the "
    "reasons as short bullet points. Cite each rule as (file name, p. N). "
    "Only state what the policy text or the data says; if no rule applies or "
    "nothing relevant is found, say so instead of guessing."
)

PERMISSIONS = {Permission.READ}
MAX_STEPS = 6
MAX_TOKENS = 20_000  # own budget when run alone; shares the request's from plan_orders


def make_reviewer(llm: LLM, registry: ToolRegistry = default_registry) -> Agent:
    return Agent(
        name="reviewer",
        prompt=PROMPT,
        permissions=PERMISSIONS,
        registry=registry,
        llm=llm,
        max_steps=MAX_STEPS,
        max_tokens=MAX_TOKENS,
        listeners=[LogListener()],
    )

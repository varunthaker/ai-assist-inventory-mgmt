"""Every tool of this application, labelled with its permission.

The bridge between the generic harness (app/harness/) and our warehouse tools.
Built once when the app starts, so a broken tool (no docstring, a duplicate
name, arguments that cannot become a schema) stops the app with a clear error
instead of failing in the middle of a chat.

Agents get their tools from here:

    registry.toolbox({Permission.READ})                    # e.g. reviewer
    registry.toolbox({Permission.READ, Permission.WRITE})  # e.g. planner

Adding a tool needs no change here: add it to READ_TOOLS or WRITE_TOOLS in
app/tools/__init__.py.
"""

from app.harness.tools import ToolRegistry
from app.harness.types import Permission
from app.tools import READ_TOOLS, WRITE_TOOLS

registry = ToolRegistry.from_groups(
    {
        Permission.READ: READ_TOOLS,
        Permission.WRITE: WRITE_TOOLS,
    }
)

"""The error tools raise when a call cannot be completed.

Its message is sent back to the model as the tool's result, so the model can
explain the problem or retry with corrected arguments (e.g. a valid SKU, or a
quantity at least the supplier's minimum).

Defined in the harness (which is generic) and re-exported here, so the tools
keep importing it from app.tools.errors.
"""

from app.harness.types import ToolError

__all__ = ["ToolError"]

"""The error tools raise when a call cannot be completed.

Its message is sent back to the model as the tool's result, so the model can
explain the problem or retry with corrected arguments (e.g. a valid SKU, or a
quantity at least the supplier's minimum).
"""


class ToolError(Exception):
    """A tool failure the model should see and can react to."""

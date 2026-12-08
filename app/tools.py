"""Tool registry: each tool has a Gemini function declaration, a Python
implementation, and a flag saying whether a human must approve it first."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., dict[str, Any]]
    requires_approval: bool = False

    def declaration(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, name: str, description: str, parameters: dict[str, Any],
                 requires_approval: bool = False):
        def decorator(func: Callable[..., dict[str, Any]]):
            self.tools[name] = Tool(name, description, parameters, func, requires_approval)
            return func
        return decorator

    def declarations(self) -> list[dict[str, Any]]:
        return [t.declaration() for t in self.tools.values()]

    def get(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Run a tool. Errors are returned as data so the model can recover."""
        tool = self.get(name)
        if tool is None:
            return {"error": f"Unknown tool '{name}'."}
        try:
            return tool.func(**(args or {}))
        except TypeError as exc:
            return {"error": f"Invalid arguments for {name}: {exc}"}
        except ValueError as exc:
            return {"error": str(exc)}

"""Run the installed Heretic CLI while brokering questionary prompts to the GUI.

The bridge intentionally does not import or modify Heretic internals. It replaces
only questionary's prompt factories before importing heretic.main.
"""
from __future__ import annotations

import json
import sys
import traceback
from typing import Any

PROMPT_MARKER = "@@HERETIC_UI_PROMPT@@"


def _choice_title(choice: Any) -> str:
    if hasattr(choice, "title"):
        title = choice.title
        return str(title if title is not None else getattr(choice, "value", ""))
    if isinstance(choice, dict):
        return str(choice.get("title", choice.get("value", choice)))
    return str(choice)


class BridgePrompt:
    def __init__(
        self,
        kind: str,
        message: str,
        choices: list[Any] | None = None,
        default: Any = None,
        **kwargs: Any,
    ) -> None:
        self.kind = kind
        self.message = str(message)
        self.choices = list(choices or [])
        self.default = default
        self.kwargs = kwargs

    def ask(self) -> Any:
        options = [{"index": i, "title": _choice_title(item)} for i, item in enumerate(self.choices)]
        default_index = None
        if self.default is not None:
            for i, item in enumerate(self.choices):
                if item is self.default or getattr(item, "value", object()) == self.default:
                    default_index = i
                    break

        request = {
            "kind": self.kind,
            "message": self.message,
            "options": options,
            "default_index": default_index,
            "default": self.default if isinstance(self.default, (str, int, float, bool)) else None,
            "only_directories": bool(self.kwargs.get("only_directories", False)),
        }
        print(PROMPT_MARKER + json.dumps(request, ensure_ascii=False), flush=True)

        line = sys.stdin.readline()
        if not line:
            raise EOFError("Heretic UI closed the prompt channel")

        response = json.loads(line)
        if response.get("cancel"):
            return None

        if self.kind == "select":
            index = response.get("index")
            if index is None:
                return None
            index = int(index)
            if index < 0 or index >= len(self.choices):
                raise ValueError("Invalid selection returned by Heretic UI")
            choice = self.choices[index]
            return getattr(choice, "value", choice)

        if self.kind == "checkbox":
            indices = response.get("indices", [])
            selected = []
            for index in indices:
                index = int(index)
                if 0 <= index < len(self.choices):
                    choice = self.choices[index]
                    selected.append(getattr(choice, "value", choice))
            return selected

        if self.kind == "confirm":
            return bool(response.get("value", False))

        value = response.get("value", "")
        return str(value)

    def unsafe_ask(self) -> Any:
        return self.ask()


def install_prompt_bridge() -> None:
    import questionary

    def select(message: str, choices: list[Any], **kwargs: Any) -> BridgePrompt:
        return BridgePrompt("select", message, choices=choices, **kwargs)

    def checkbox(message: str, choices: list[Any], **kwargs: Any) -> BridgePrompt:
        return BridgePrompt("checkbox", message, choices=choices, **kwargs)

    def text(message: str, **kwargs: Any) -> BridgePrompt:
        return BridgePrompt("text", message, **kwargs)

    def path(message: str, **kwargs: Any) -> BridgePrompt:
        return BridgePrompt("path", message, **kwargs)

    def password(message: str, **kwargs: Any) -> BridgePrompt:
        return BridgePrompt("password", message, **kwargs)

    def confirm(message: str, **kwargs: Any) -> BridgePrompt:
        return BridgePrompt("confirm", message, **kwargs)

    questionary.select = select
    questionary.checkbox = checkbox
    questionary.text = text
    questionary.path = path
    questionary.password = password
    questionary.confirm = confirm


def main() -> int:
    try:
        install_prompt_bridge()
        from heretic.main import main as heretic_main

        heretic_main()
        return 0
    except KeyboardInterrupt:
        print("\nHeretic run interrupted.", flush=True)
        return 130
    except BaseException:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

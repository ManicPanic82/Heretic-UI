import io
import json
import sys
import types

from heretic_ui.runner import BridgePrompt, PROMPT_MARKER, install_prompt_bridge


class Choice:
    def __init__(self, title, value):
        self.title = title
        self.value = value


def run_prompt(monkeypatch, prompt, reply):
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(reply) + "\n"))
    answer = prompt.ask()
    event = json.loads(stdout.getvalue().split(PROMPT_MARKER, 1)[1])
    return answer, event


def test_select_prompt_returns_original_choice_value(monkeypatch):
    choices = [Choice("Option A", "a"), Choice("Option B", "b")]
    answer, event = run_prompt(
        monkeypatch,
        BridgePrompt("select", "Choose", choices=choices),
        {"index": 1},
    )

    assert answer == "b"
    assert event["message"] == "Choose"
    assert [item["title"] for item in event["options"]] == ["Option A", "Option B"]


def test_checkbox_prompt_returns_selected_values(monkeypatch):
    choices = [Choice("Alpha", 1), Choice("Beta", 2), Choice("Gamma", 3)]
    answer, _ = run_prompt(
        monkeypatch,
        BridgePrompt("checkbox", "Select many", choices=choices),
        {"indices": [0, 2]},
    )

    assert answer == [1, 3]


def test_cancelled_prompt_returns_none(monkeypatch):
    answer, _ = run_prompt(
        monkeypatch,
        BridgePrompt("text", "Enter value"),
        {"cancel": True},
    )

    assert answer is None


def test_confirm_and_text_prompts_round_trip(monkeypatch):
    confirmed, _ = run_prompt(
        monkeypatch, BridgePrompt("confirm", "Continue?"), {"value": True}
    )
    text, _ = run_prompt(
        monkeypatch, BridgePrompt("text", "Name"), {"value": "example"}
    )

    assert confirmed is True
    assert text == "example"


def test_questionary_factories_are_replaced(monkeypatch):
    fake_questionary = types.ModuleType("questionary")
    monkeypatch.setitem(sys.modules, "questionary", fake_questionary)

    install_prompt_bridge()

    assert fake_questionary.select("Choose", ["A"]).__class__ is BridgePrompt
    assert fake_questionary.checkbox("Choose", ["A"]).__class__ is BridgePrompt
    assert fake_questionary.text("Enter").__class__ is BridgePrompt
    assert fake_questionary.password("Token").__class__ is BridgePrompt
    assert fake_questionary.path("Folder").__class__ is BridgePrompt

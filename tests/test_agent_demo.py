"""
Tests for agent_demo.py.   Run them with:  python3 -m pytest

No Ollama needed. To test the agent loop we use a SCRIPTED fake model: a
function that returns pre-written replies one after another, as if the model
had decided to call a tool and then answered.
"""

import json

import pytest

from agent_demo import (
    FAKE_TODAY,
    SPECS_BY_NAME,
    TOOL_SPECS,
    Toolbox,
    ollama_tools,
    run_agent,
    run_tool,
)

YES = lambda name, arguments: True
NO = lambda name, arguments: False


@pytest.fixture
def toolbox():
    return Toolbox.from_files()      # a fresh copy of the sample data for every test


def tool_call(name, **arguments):
    """Build a fake 'model wants to call a tool' reply."""
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def answer(text):
    return {"role": "assistant", "content": text}


def scripted(*replies):
    """A fake model that returns the given replies in order and records what it was sent."""
    queue = list(replies)
    sent = []

    def chat(messages, tools):
        sent.append([dict(m) for m in messages])
        return queue.pop(0)

    chat.sent = sent
    return chat


# --- the tools --------------------------------------------------------------------

def test_list_meetings_finds_a_day(toolbox):
    meetings = toolbox.list_meetings("2026-01-14")
    assert [m["title"] for m in meetings] == ["Website Review"]


def test_list_meetings_returns_empty_list_when_nothing_is_scheduled(toolbox):
    assert toolbox.list_meetings("2026-01-15") == []


def test_list_action_items_filters_by_owner_ignoring_case(toolbox):
    items = toolbox.list_action_items("sam okafor")
    assert [i["id"] for i in items] == [2, 5]


def test_list_action_items_without_owner_returns_everything_open(toolbox):
    assert len(toolbox.list_action_items()) == 7


def test_days_until_counts_forward_and_backward(toolbox):
    assert FAKE_TODAY.isoformat() == "2026-01-12"
    assert toolbox.days_until("2026-01-23")["days_until"] == 11
    assert toolbox.days_until("2026-01-10")["days_until"] == -2


def test_add_action_item_adds_with_the_next_id(toolbox):
    new = toolbox.add_action_item("Priya Shah", "Book catering", "2026-02-01")
    assert new["id"] == 8 and new["status"] == "open"
    assert len(toolbox.list_action_items()) == 8


def test_sample_files_are_never_changed_by_a_test():
    first = Toolbox.from_files()
    first.add_action_item("A B", "Temporary", "2026-02-01")
    assert len(Toolbox.from_files().action_items) == 7


# --- run_tool: checking the model's request -----------------------------------------

def test_unknown_tool_is_rejected_with_the_list_of_real_ones(toolbox):
    outcome = run_tool(toolbox, "delete_everything", {}, YES)
    assert "Unknown tool" in outcome["error"] and "list_meetings" in outcome["error"]


def test_missing_required_argument_is_reported(toolbox):
    assert "Missing" in run_tool(toolbox, "list_meetings", {}, YES)["error"]


def test_unexpected_argument_is_reported(toolbox):
    assert "Unexpected" in run_tool(toolbox, "list_meetings", {"date": "2026-01-14", "admin": "yes"}, YES)["error"]


def test_non_text_argument_is_rejected(toolbox):
    assert "text" in run_tool(toolbox, "list_meetings", {"date": 20260114}, YES)["error"]


def test_bad_date_gives_a_helpful_error_instead_of_crashing(toolbox):
    assert "YYYY-MM-DD" in run_tool(toolbox, "days_until", {"date": "next Friday"}, YES)["error"]


def test_none_values_are_ignored_for_optional_arguments(toolbox):
    outcome = run_tool(toolbox, "list_action_items", {"owner": None}, YES)
    assert len(outcome["result"]) == 7


def test_declined_write_changes_nothing(toolbox):
    outcome = run_tool(toolbox, "add_action_item",
                       {"owner": "A B", "task": "Do it", "due": "2026-02-01"}, NO)
    assert "declined" in outcome["error"]
    assert len(toolbox.action_items) == 7


def test_approved_write_runs(toolbox):
    outcome = run_tool(toolbox, "add_action_item",
                       {"owner": "A B", "task": "Do it", "due": "2026-02-01"}, YES)
    assert outcome["result"]["id"] == 8


def test_read_only_tools_never_ask_for_approval(toolbox):
    def must_not_be_called(name, arguments):
        raise AssertionError("approval should not be requested for a read-only tool")
    run_tool(toolbox, "list_meetings", {"date": "2026-01-14"}, must_not_be_called)


# --- the tool descriptions -----------------------------------------------------------

def test_every_described_tool_exists_and_is_well_formed(toolbox):
    for spec in TOOL_SPECS:
        assert callable(getattr(toolbox, spec["name"]))
        assert spec["description"]
        assert set(spec["required"]) <= set(spec["properties"])
    assert len(ollama_tools()) == len(TOOL_SPECS) == len(SPECS_BY_NAME)


def test_only_the_tool_that_changes_data_needs_approval():
    assert [s["name"] for s in TOOL_SPECS if s["needs_approval"]] == ["add_action_item"]


# --- the agent loop --------------------------------------------------------------------

def test_agent_calls_a_tool_then_answers_from_its_result(toolbox):
    chat = scripted(tool_call("list_action_items", owner="Sam Okafor"),
                    answer("Sam has two open items."))
    result = run_agent("What does Sam need to do?", toolbox, chat, YES)

    assert result == "Sam has two open items."
    # The second time the model was called, it had been sent the tool's real result:
    tool_message = chat.sent[1][-1]
    assert tool_message["role"] == "tool"
    assert "toner" in tool_message["content"]


def test_agent_answers_directly_when_no_tool_is_needed(toolbox):
    chat = scripted(answer("Hello!"))
    assert run_agent("Hi", toolbox, chat, YES) == "Hello!"
    assert len(chat.sent) == 1


def test_agent_can_chain_two_tools(toolbox):
    chat = scripted(tool_call("list_meetings", date="2026-01-14"),
                    tool_call("days_until", date="2026-01-14"),
                    answer("The Website Review is in 2 days."))
    log = []
    assert run_agent("When is the next review?", toolbox, chat, YES, log=log.append) == "The Website Review is in 2 days."
    assert len(log) == 2 and log[0].startswith("list_meetings")


def test_agent_recovers_after_the_model_sends_a_bad_request(toolbox):
    chat = scripted(tool_call("days_until", date="soon"),       # bad date
                    tool_call("days_until", date="2026-01-23"),  # the model fixes it
                    answer("11 days."))
    assert run_agent("How long until the quotes are due?", toolbox, chat, YES) == "11 days."
    assert "YYYY-MM-DD" in chat.sent[1][-1]["content"]           # the model was told what went wrong


def test_agent_accepts_arguments_sent_as_a_json_string(toolbox):
    reply = {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "days_until", "arguments": json.dumps({"date": "2026-01-23"})}}]}
    chat = scripted(reply, answer("done"))
    run_agent("x", toolbox, chat, YES)
    assert "11" in chat.sent[1][-1]["content"]


def test_declined_add_leaves_the_data_unchanged_and_tells_the_model(toolbox):
    chat = scripted(tool_call("add_action_item", owner="Alex Rivera", task="Order badges", due="2026-02-02"),
                    answer("Okay, I did not add it."))
    run_agent("Add a task for Alex to order badges by Feb 2", toolbox, chat, NO)
    assert len(toolbox.action_items) == 7
    assert "declined" in chat.sent[1][-1]["content"]


def test_agent_stops_after_the_step_limit(toolbox):
    endless = [tool_call("list_action_items") for _ in range(10)]
    chat = scripted(*endless)
    result = run_agent("loop forever", toolbox, chat, YES, max_steps=3)
    assert result.startswith("Stopped")
    assert len(chat.sent) == 3

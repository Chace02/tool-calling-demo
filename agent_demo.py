"""
agent_demo.py
=============
A tiny "tool-calling" agent that runs locally with Ollama.

What is tool calling?
  A language model can only produce text. But we can DESCRIBE some Python
  functions ("tools") to the model. When a question needs one, the model
  replies with a request such as: "please call list_meetings with date=2026-01-14".
  OUR code (not the model) checks the request, runs the function, and sends
  the result back. The model then writes its answer from real data.

The loop:
    question -> model -> (wants a tool?) -> we run it -> result back to model -> ... -> answer

Safety built in:
  * The model can only call tools on our whitelist.
  * Every argument is checked before the tool runs.
  * Tools that CHANGE data ask a human for approval first.
  * Errors are sent back to the model so it can try again.
  * The loop has a step limit, so it can never run forever.

All data here is fictional. The "current date" is fixed so results are repeatable.

Usage:
    python3 agent_demo.py "Which meetings are on January 14?"
"""

import argparse
import datetime
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA_URL = "http://localhost:11434"
CHAT_MODEL = "llama3.2"                      # must be a model that supports tools
FAKE_TODAY = datetime.date(2026, 1, 12)      # pretend "today", so answers don't change
MAX_STEPS = 6                                # most tool rounds allowed per question
DATA_DIR = Path(__file__).parent / "sample_data"


# ---------------------------------------------------------------------------
# 1. Describe the tools
# Each entry is what the model gets to see: a name, what it does, and its inputs.
# "needs_approval" marks tools that change data (a human must say yes).
# ---------------------------------------------------------------------------
TOOL_SPECS = [
    {
        "name": "list_meetings",
        "description": "List the meetings on one date.",
        "properties": {"date": {"type": "string", "description": "Date as YYYY-MM-DD, for example 2026-01-14"}},
        "required": ["date"],
        "needs_approval": False,
    },
    {
        "name": "list_action_items",
        "description": "List open action items. Give an owner's full name to see only that person's items.",
        "properties": {"owner": {"type": "string", "description": "Full name, for example Sam Okafor"}},
        "required": [],
        "needs_approval": False,
    },
    {
        "name": "add_action_item",
        "description": "Add a new open action item. This changes data, so a human must approve it.",
        "properties": {
            "owner": {"type": "string", "description": "Full name of the person responsible"},
            "task": {"type": "string", "description": "What needs to be done"},
            "due": {"type": "string", "description": "Due date as YYYY-MM-DD"},
        },
        "required": ["owner", "task", "due"],
        "needs_approval": True,
    },
    {
        "name": "days_until",
        "description": "Count the days from today until a date (negative if the date has passed). Use this instead of doing date math yourself.",
        "properties": {"date": {"type": "string", "description": "Date as YYYY-MM-DD"}},
        "required": ["date"],
        "needs_approval": False,
    },
]
SPECS_BY_NAME = {spec["name"]: spec for spec in TOOL_SPECS}


def ollama_tools():
    """Convert our descriptions into the format Ollama expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": {
                    "type": "object",
                    "properties": spec["properties"],
                    "required": spec["required"],
                },
            },
        }
        for spec in TOOL_SPECS
    ]


# ---------------------------------------------------------------------------
# 2. The tools themselves (plain Python, working on fake data)
# ---------------------------------------------------------------------------
def parse_date(text):
    """Turn 'YYYY-MM-DD' into a date, or raise a helpful error."""
    try:
        return datetime.date.fromisoformat(str(text).strip())
    except ValueError:
        raise ValueError("'%s' is not a valid date. Use YYYY-MM-DD, for example 2026-01-14." % text)


class Toolbox:
    """Holds the data and the tool functions. Each test or run gets its own copy."""

    def __init__(self, meetings, action_items, today=FAKE_TODAY):
        self.meetings = meetings
        self.action_items = [dict(item) for item in action_items]   # copy, so the files never change
        self.today = today

    @classmethod
    def from_files(cls, data_dir=DATA_DIR):
        data_dir = Path(data_dir)
        meetings = json.loads((data_dir / "meetings.json").read_text(encoding="utf-8"))
        items = json.loads((data_dir / "action_items.json").read_text(encoding="utf-8"))
        return cls(meetings, items)

    def list_meetings(self, date):
        day = parse_date(date).isoformat()
        return [m for m in self.meetings if m["date"] == day]

    def list_action_items(self, owner=None):
        items = [i for i in self.action_items if i["status"] == "open"]
        if owner:
            items = [i for i in items if i["owner"].lower() == owner.strip().lower()]
        return items

    def add_action_item(self, owner, task, due):
        if not owner.strip() or not task.strip():
            raise ValueError("owner and task cannot be empty.")
        new_item = {
            "id": max([i["id"] for i in self.action_items] or [0]) + 1,
            "owner": owner.strip(),
            "task": task.strip(),
            "due": parse_date(due).isoformat(),
            "status": "open",
        }
        self.action_items.append(new_item)
        return new_item

    def days_until(self, date):
        day = parse_date(date)
        return {"date": day.isoformat(), "days_until": (day - self.today).days}


# ---------------------------------------------------------------------------
# 3. Run a tool safely
# The model's request is just text. We never trust it blindly.
# ---------------------------------------------------------------------------
def run_tool(toolbox, name, arguments, approve):
    """Check a tool request, run it, and return {"result": ...} or {"error": ...}.

    Errors are returned (not raised) so the model can read them and try again.
    """
    spec = SPECS_BY_NAME.get(name)
    if spec is None:                                   # whitelist: only our tools can run
        return {"error": "Unknown tool '%s'. Available tools: %s" % (name, ", ".join(SPECS_BY_NAME))}
    if not isinstance(arguments, dict):
        return {"error": "Arguments must be a JSON object."}

    arguments = {key: value for key, value in arguments.items() if value is not None}
    unexpected = sorted(set(arguments) - set(spec["properties"]))
    if unexpected:
        return {"error": "Unexpected argument(s): %s. Allowed: %s" % (", ".join(unexpected), ", ".join(spec["properties"]))}
    missing = [key for key in spec["required"] if arguments.get(key) in (None, "")]
    if missing:
        return {"error": "Missing required argument(s): %s" % ", ".join(missing)}
    if any(not isinstance(value, str) for value in arguments.values()):
        return {"error": "All arguments must be text."}

    if spec["needs_approval"] and not approve(name, arguments):   # the human gate
        return {"error": "The user declined this action. Nothing was changed."}

    try:
        return {"result": getattr(toolbox, name)(**arguments)}
    except ValueError as err:
        return {"error": str(err)}


# ---------------------------------------------------------------------------
# 4. The agent loop
# `chat_fn` talks to the model. In real use it is ollama_chat; in tests it is
# a scripted fake, so the loop can be tested without any model.
# ---------------------------------------------------------------------------
def system_prompt(today):
    return (
        "You are a helpful office assistant. Today is %s (a fictional date for this demo).\n"
        "Use the tools to look up meetings and action items, and to count days.\n"
        "To find out when something is due, FIRST call list_action_items to get its due date, "
        "THEN call days_until with that exact date. "
        "Never use a date that you did not get from a tool or from the user. "
        "Only add an action item when the user clearly asks for one.\n"
        "If no tool is needed, answer in plain language. Never write JSON as your answer."
        % "{:%A, %B} {}, {}".format(today, today.day, today.year)
    )


def run_agent(question, toolbox, chat_fn, approve, log=None, max_steps=MAX_STEPS):
    """Answer a question, calling tools as needed. Returns the final answer text."""
    log = log or (lambda text: None)
    messages = [
        {"role": "system", "content": system_prompt(toolbox.today)},
        {"role": "user", "content": question},
    ]

    for _ in range(max_steps):
        reply = chat_fn(messages, ollama_tools())
        messages.append(reply)

        calls = []
        for call in reply.get("tool_calls") or []:
            function = call.get("function", {})
            calls.append((function.get("name", ""), function.get("arguments", {})))

        if not calls:
            content = (reply.get("content") or "").strip()
            text_call = parse_text_tool_call(content)
            if text_call is None:                       # no tool needed: this is the answer
                return content
            if text_call[0] not in SPECS_BY_NAME:       # a fake tool call written as text
                log("model wrote a fake tool call as text (%s); asking it to try again" % text_call[0])
                messages.append({
                    "role": "user",
                    "content": "That was not a valid tool call. If you need information, call one of these "
                               "tools: %s. Otherwise answer in plain language, not JSON." % ", ".join(SPECS_BY_NAME),
                })
                continue
            calls = [text_call]                         # a real tool name, just written as text

        for name, arguments in calls:
            if isinstance(arguments, str):              # some servers send arguments as a JSON string
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = {}
            outcome = run_tool(toolbox, name, arguments, approve)
            log("%s(%s) -> %s" % (name, json.dumps(arguments), _short(outcome)))
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(outcome)})

    return "Stopped: the assistant used more than %d tool steps without finishing." % max_steps


def parse_text_tool_call(content):
    """Small models sometimes write a tool call as plain JSON text instead of using the
    proper tool-call field. If the text looks like that, return (name, arguments); otherwise None."""
    try:
        data = json.loads(content)
    except ValueError:
        return None
    if isinstance(data, dict) and isinstance(data.get("name"), str):
        return data["name"], data.get("parameters", data.get("arguments", {}))
    return None


def _short(outcome, limit=110):
    text = json.dumps(outcome)
    return text if len(text) <= limit else text[:limit] + "..."


# ---------------------------------------------------------------------------
# 5. Talking to Ollama, and the command line
# ---------------------------------------------------------------------------
def ollama_chat(messages, tools, model=CHAT_MODEL, host=OLLAMA_URL):
    payload = {"model": model, "messages": messages, "tools": tools,
               "stream": False, "options": {"temperature": 0}}
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(host + "/api/chat", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read().decode("utf-8"))["message"]
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        raise RuntimeError("HTTP %s from Ollama: %s" % (err.code, detail))
    except urllib.error.URLError as err:
        raise RuntimeError("Could not reach Ollama at %s (%s). Is it running?" % (host, err.reason))


def ask_human(name, arguments):
    """Ask the person at the keyboard to approve an action that changes data."""
    print("\n  The assistant wants to run: %s(%s)" % (name, json.dumps(arguments)))
    try:
        return input("  Allow this? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False                                   # no human available = no


def main():
    parser = argparse.ArgumentParser(description="Local tool-calling agent demo (Ollama, fictional data).")
    parser.add_argument("question", help="what to ask the assistant")
    parser.add_argument("--model", default=CHAT_MODEL, help="Ollama model that supports tools (default: %s)" % CHAT_MODEL)
    parser.add_argument("--yes", action="store_true", help="auto-approve changes (for demos only)")
    args = parser.parse_args()

    toolbox = Toolbox.from_files()
    approve = (lambda name, arguments: True) if args.yes else ask_human
    chat_fn = lambda messages, tools: ollama_chat(messages, tools, args.model)

    print("Question: %s\n" % args.question)
    try:
        answer = run_agent(args.question, toolbox, chat_fn, approve,
                           log=lambda text: print("  [tool] " + text))
    except RuntimeError as err:
        sys.exit("Error: %s" % err)
    print("\nAnswer: %s" % answer)


if __name__ == "__main__":
    main()

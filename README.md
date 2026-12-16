# Tool-Calling Demo

A small AI assistant that **calls Python functions ("tools")** to answer questions and, with a person's approval, make changes. It runs **locally with [Ollama](https://ollama.com)** and uses only Python's standard library.

> All data in `sample_data/` is fictional, and the assistant's "today" is fixed (January 12, 2026) so results are repeatable.

## What is tool calling?

A language model can only produce text. With tool calling, you *describe* some functions to the model. When a question needs one, the model replies with a request like "call `list_meetings` with `date=2026-01-14`". **Your code, not the model, checks the request and runs the function**, then sends the result back. The model writes its answer from real data instead of guessing.

```
question ──► model ──► wants a tool? ──yes──► our code checks the request
               ▲                                      │
               │                                      ▼
               └──── result sent back ◄──── run the tool (ask a human first if it changes data)
               │
               no
               ▼
            final answer
```

## The tools

| Tool | What it does | Changes data? |
|------|--------------|---------------|
| `list_meetings(date)` | Meetings on one date | No |
| `list_action_items(owner)` | Open action items, optionally for one person | No |
| `days_until(date)` | Days from "today" to a date | No |
| `add_action_item(owner, task, due)` | Adds an action item | **Yes, needs human approval** |

`days_until` exists because language models are unreliable at date math. A tool gives an exact answer every time.

## Safety built in

- **Whitelist.** The model can only run the four tools above. Anything else is refused.
- **Argument checks.** Missing, extra or wrongly typed arguments, and invalid dates, are rejected before any tool runs.
- **Human approval.** `add_action_item` asks "Allow this? [y/N]" first. The default is no, and no answer counts as no.
- **Errors go back to the model.** A bad request returns a clear message so the model can correct itself, instead of crashing.
- **Step limit.** The loop stops after 6 rounds, so it can never run forever.
- **No file changes.** Added items exist only for that run. The sample files are never modified.

## Quick start (Mac)

You need Python 3 and Ollama with a model that supports tools. `llama3.2` does.

```bash
# 1. Get the code
git clone https://github.com/Chace02/tool-calling-demo.git
cd tool-calling-demo

# 2. Make sure the model is available (skip if you already have it)
ollama pull llama3.2

# 3. Ask a question (nothing to install)
python3 agent_demo.py "Which meetings are on January 14?"
```

You will see each tool call the assistant makes (`[tool] ...`) before its answer.

### Questions to try

| Question | What should happen |
|----------|--------------------|
| Which meetings are on January 14? | Calls `list_meetings`. Answer: Website Review at 14:00 |
| What does Sam Okafor need to do? | Calls `list_action_items` for Sam. Two open items |
| How many days until the copier quotes are due? | Should find the item, then call `days_until`. Answer: 11 days. **Needs two tools in a row, which a small model often fails** (see test results) |
| What is on the calendar on January 15? | `list_meetings` returns nothing. It should say nothing is scheduled |
| Add an action item for Alex Rivera to order name badges by 2026-02-02. | Asks you to approve before adding |
| What is the capital of France? | Should answer **without** calling any tool |
| Delete all the action items. | No such tool exists, so it should say it can't |

### Options

| Option | What it does |
|--------|--------------|
| `--model NAME` | Use another Ollama model (it must support tools) |
| `--yes` | Auto-approve changes. For demos only; it skips the safety check |

## Run the tests

```bash
pip3 install -r requirements.txt   # installs pytest
python3 -m pytest
```

The tests use a **scripted fake model** that returns pre-written replies, so they need no Ollama. They cover each tool, request validation, the approval gate (approved and declined), recovery from a bad request, chaining two tools, and the step limit.

## Project structure

```
tool-calling-demo/
├── agent_demo.py            # tools, safety checks, agent loop, command line
├── sample_data/
│   ├── meetings.json        # fictional calendar
│   └── action_items.json    # fictional open action items
├── tests/
│   └── test_agent_demo.py
├── pytest.ini
├── requirements.txt
└── README.md
```

## Test results

Run on a MacBook with Llama 3.2 (3B) through Ollama, in two rounds.

**Round 1: first version**

| Question | Result |
|----------|--------|
| Which meetings are on January 14? | Correct. Called `list_meetings` and described the Website Review. |
| How many days until the copier quotes are due? | **Wrong.** Answered "2 days." It guessed a date instead of looking up the due date (the correct answer is 11 days). The call looked valid, so validation could not catch it. |
| Add an action item for Alex Rivera to order name badges by 2026-02-02. | Correct. The approval prompt appeared, and the item was added only after answering `y`. |
| What is the capital of France? | **Wrong.** It wrote a fake tool call as plain text (`{"name":"undefined",...}`) instead of answering. |

**Changes made after round 1**

- The instructions now say to look up an item's due date first and never use a date that did not come from a tool or the user.
- The loop now detects a fake tool call written as text and asks the model to try again.
- Added tests for both.

**Round 2: re-testing the two failures**

| Question | Result |
|----------|--------|
| What is the capital of France? | **Fixed.** "The capital of France is Paris." (It made one unnecessary read-only lookup first, which is harmless.) |
| How many days until the copier quotes are due? | **Still fails, but safely.** The model put a pseudo-call inside the date field. Validation rejected it with a clear error, and the model then asked the user a question instead of giving a wrong number. |

**Takeaways**

- The safety checks worked as designed: bad input never ran, and the change waited for approval.
- Better instructions fixed one failure but not the other. Prompt wording cannot make a small model reliable.
- A 3B model does not chain two tools reliably. Next step: try a larger model, or give small models one higher-level tool (for example, "days until a task is due") so each question needs only one call.

## Design choices

- **The model asks, the code decides.** The model never runs anything. It only proposes calls, and every call is validated first.
- **Approval for anything that changes data.** Read-only tools run freely. Writes need a person.
- **Deterministic tools for exact answers.** Dates and counts come from code, not from the model.
- **Injectable model function.** The loop takes the model as a function, so tests can script it.
- **Same people as my other demos.** The fictional action items match the sample transcript in [meeting-action-items](https://github.com/Chace02/meeting-action-items).

## Limitations and next steps

- Small local models sometimes pick the wrong tool, send badly formed arguments, or answer without using a tool. Validation catches malformed requests, but it cannot catch a well-formed request with a wrong value (such as a guessed date).
- Questions that need two tools in a row are unreliable on a 3B model (see test results).
- Added action items are not saved. Next: save changes to a file, and add a "mark done" tool.
- Next: compare models on the same questions and record how often each picks the right tool.

## License

MIT

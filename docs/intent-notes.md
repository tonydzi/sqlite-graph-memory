# Search what was asked and what came of it: `sgm-intents`

**The hard part here is not ours.** [Intent Aligner](https://github.com/spikezz/intent-aligner) by
[@spikezz](https://github.com/spikezz) (AGPL-3.0) reads an agent session and works out who wanted
what, which tool calls served it, and whether the result satisfied or blocked it. `sgm-intents` only
turns the files it writes into markdown notes, so the same search that finds your notes can find
those intents too.

## When it helps

You ask an agent for five things in one long session and it does four. A week later the transcript
is too long to reread. With one note per intent you can ask "what did I want for the login page, and
was it done?" and read the note with its status and its links.

## Use it

1. Install and run Intent Aligner by [its own README](https://github.com/spikezz/intent-aligner#running).
   It needs Python 3.13 and a model: Claude Code, Codex or a local gateway. We do not bundle it,
   import it or start it.
2. Turn its result into notes:

```bash
pip install 'sqlite-graph-memory[lite,intents]'
sgm-intents corpus/results/claude-demo-qwen38 ./notes/intents
sgm-index ./notes
sgm-ask --graph "was the demo test run finished?"
```

The first argument is the run folder, its `extract/` folder or a single topic YAML. `--dry-run` prints
the notes and writes nothing. Note names start with the name of the run folder, so give two runs with
the same folder name different `--name` values, or the later one replaces the earlier one.

## What a note looks like

Real output for [the example file in the Intent Aligner repository](https://github.com/spikezz/intent-aligner/blob/main/examples/topic.yaml),
from `sgm-intents topic.yaml ./notes --name demo`. It writes two notes; this is the user's wish, the
other is the group of tool calls `demo-T001-G001`:

```markdown
---
source_tool: intent-aligner
type: intent
topic: T001
actor: user
status: done
date: 2000-01-01
---

# Run the demo tests.

The user wanted this. Status: done.

## Served by

- [[demo-T001-G001]] Execute the demo test suite.

## Satisfied by

- All demo tests passed.

## Said

- Run the demo tests.

Extracted by [Intent Aligner](https://github.com/spikezz/intent-aligner).
```

| Status | Meaning |
|---|---|
| `done` | an observation satisfies the intent, or saying it was already doing it |
| `blocked` | an observation blocks it and none satisfies it |
| `reported` | a group of tool calls has a result; open the intent it serves to see whether that one is `done` |
| `open` | none of these |

## Limits

- The status comes from the links Intent Aligner recorded. A model wrote them, they can be wrong, and
  we do not check them again.
- Tested on the public example file and on files made up for our tests. Not yet tested on the result
  of a long real session. If you have one, [tell us what broke](https://github.com/tonydzi/sqlite-graph-memory/issues).
- Notes hold the wording of your real conversations. Keep that folder out of public repositories.
- A topic file that cannot be read is named on stderr and skipped, the rest are written, and the exit
  code is 2.
- Run it again and it rewrites its own notes. A file it did not write stops the run before anything is
  written. Notes of intents that disappeared from a newer result stay on disk.

## Undo

Delete the folder you passed as the second argument and run `sgm-index` again.

## Licences

Intent Aligner is AGPL-3.0 and belongs to its author. This package is MIT and contains none of its
code: `sgm-intents` reads YAML in the format described in
[its storage document](https://github.com/spikezz/intent-aligner/blob/main/docs/public/storage.md).

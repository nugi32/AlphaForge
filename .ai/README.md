# .ai/: navigation layer for AI agents

Goal: let an agent change this project by reading ~5-15 KB of the right code instead of the whole repo, with no loss of quality (it still reads every function it edits in full, and checks callers, tests and invariants).

| File | Kind | Read when |
|---|---|---|
| `STATE.md` | hand-written | session start (status, open items) |
| `INVARIANTS.md` | hand-written | once per session before editing |
| `TASKS.md` | hand-written | to find the files for a job |
| `PIPELINE.md` | hand-written | stage -> module -> config -> outputs, run chaining, entry points |
| `MAP.md` | generated | file list with purpose |
| `symbols/<pkg>.md` | generated | ONE package at a time: function/class line ranges |
| `DEPS.md` | generated | before changing a public signature (who uses it) |
| `TESTS_MAP.md` | generated | which tests cover a module |
| `CONFIG_MAP.md` | generated (heuristic) | which modules read a config section |
| `NOTES_INDEX.md`, `NOTES_BY_MODULE.md` | generated (heuristic) | find D-/G-/Q- decision lines without reading `docs/NOTES.md` |
| `SESSION_PROMPT.md` | hand-written | prompt to paste for a new session |

Regenerate the generated files after code changes: `python tools/ai_index.py` (stdlib only, static, does not import or run the pipeline). `python tools/ai_index.py --check` exits 1 when they are stale.
Generated files start with a GENERATED comment: never edit them by hand.

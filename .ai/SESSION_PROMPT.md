# Prompt to paste at the start of a session (replaces docs/NEXT_SESSION_PROMPT.md, which makes the AI read ~100 KB first)

```
Project: this zip (AlphaForge / edge-research-v2). Read CLAUDE.md, then .ai/STATE.md. Do NOT read docs/NOTES.md, CHECKPOINT.md or whole source files:
follow the token-saving protocol in CLAUDE.md (.ai/TASKS.md -> .ai/symbols/<pkg>.md -> read exact line ranges -> .ai/INVARIANTS.md + .ai/NOTES_BY_MODULE.md before editing).
Do not run the pipeline or tests; give me the exact pytest command. New features go in separate modules; do not change existing pipeline logic. Everything in English.
Task: <describe the task here>
When done: run `python tools/ai_index.py`, append decisions to docs/NOTES.md, and send me a zip of the changed project.
```

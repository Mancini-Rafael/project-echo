+++
project = "Echo"
state = "active"
last_touched = 2026-12-23
next_action = "Fix known bug: silent recordings are pasted as 'Thank you' when no working mic is available"
+++

# Echo

## Summary
macOS dictation CLI (`ec`): hotkey, speak, text on the clipboard. OpenAI or local whisper.cpp backend. See [README.md](README.md).

## Goals
- Reliable dictation from any app

## Where I left off
Runs in the background from login (`ec autostart on`) and recovers when the mic changes. Still to check: a real Mac restart.

## Working on now
- —

## Done
- 2026-12-23 — Start at login, restart on failure, stale-mic recovery, 2-minute dictation limit
- 2026-11-04 — Documented the local whisper backend
- 2026-10-29 — `--backend local` and `--no-vocabulary`

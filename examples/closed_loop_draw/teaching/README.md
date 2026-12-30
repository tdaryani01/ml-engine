# How the names window was taught and updated

A record for review of what was run alongside the window. These scripts ran from scratch folders, not from here. Home and scratch-drive paths are replaced by `~` and `<scratch-drive>`, so they do not run as they are.

| File | What it did |
|---|---|
| `more.py`, `send1.py` | typed lesson sentences into the running window, one at a time |
| `lessons/first.json`, `lessons/more.json` | the sentences (47 and 1241) |
| `SAY.md`, `FORMAT.md` | instructions for the teacher (a separate Claude session) that answered the window's questions |
| `type_one.py` | typed a single sentence |
| `pull.py` | collected the word facts the window held |
| `backfill.py`, `install_name_it.py` | wrote ways back and the "name it" skill straight into the skill memory |
| `swap_into_window.sh`, `start_window.sh` | put a change into the running window and restarted it |

The teacher's answers are what the window holds as facts. `install_name_it.py` puts a skill into its memory that the window did not work out there.

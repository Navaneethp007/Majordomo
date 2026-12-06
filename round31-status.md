# Round 31 — where it stands

**Branch:** `develop` (created 7 Dec 2026). Carries the one unpushed commit
`5afd2df` plus the whole uncommitted changeset. `main` is level with
`origin/main` at `2ede0f9`. Nothing pushed, nothing committed by Claude.

**Plan:** `C:\Users\nvps7\.claude\plans\now-that-is-a-nifty-hare.md` — approved,
then amended for a security finding (see "Decisions already made").

---

## What we are trying to do

Make this work, without a workaround:

> "Build me a portfolio, reading my resume that's in my Downloads folder."

Today it cannot. The agent's file tools are confined to one directory — the
project root — so **the agent can only read where it can write.** A task that
names a file outside the project has no action that could satisfy it.

The rule chosen for this:

| | |
|---|---|
| **Reads outside the project** | allowed, and **tell me afterwards** |
| **Writes outside the project** | ask me — **deferred**, so for this round outside writes stay refused exactly as today |

### The failure this came from

On 5 December a real run died in **3 steps of 24**. The brief's step 3 was
*"Read the resume at `C:\Users\nvps7\Downloads\Navaneeth-Prabha-Resume.pdf`"*
and the root was `C:\Users\nvps7\portfolio`. Two correct refusals, one `dir`
attempt, then `stuck` ended the run.

Everything there worked as designed except one thing: **nobody told the user.**
`chat` wrote the brief, `chat` knew the directory, `chat` printed them on
adjacent lines, and nothing compared them. Worse — `chat.file_parent_named_in`
had **already computed** `C:\Users\nvps7\Downloads`. The one fact that would
have saved the run was calculated and thrown away.

Dying in 3 steps instead of 38 is itself proof rounds 28–30 work.

### Measured, so it does not get re-theorised

- The resume extracts to **3,735 characters** against an 8,000 cap. One read,
  no slicing. The motivating case is one widened `read_file` away.
- `npm install` is **not** being truncated. A real `next@15` install through a
  pipe is 200 characters; npm suppresses its progress wall when stdout is not a
  TTY, and `capture_output=True` means it never is. That theory was mine, it was
  built from how npm *looks in a terminal*, and it was wrong. The npm wall
  remembered from earlier runs is almost certainly `create-next-app`'s
  interactive prompt — fixed in round 28 and **not yet seen working**, because
  the 5 December run died on confinement before reaching npm.

---

## Done — slices 1 to 4

All four are in the working tree. No behaviour has changed yet for any real
run: the seam exists and is proved, the policy that uses it does not.

### 1. `resolve` gains one keyword — `majordomo/tools.py`

```python
def resolve(root: Path, candidate: str, *, read_base: Path | None = None) -> Path:
```

`None` means confined, so all 13 call sites compile and behave as before. A
path is allowed under `root` **or** under `read_base` — both, so a project
living outside the profile (`D:\code\x`) stays fully readable. New private
helper `_at_or_below`: a pure comparison, no filesystem access, which is what
separates it from `within`.

### 2. The denylist stops being the second wall

Once a read base exists, `is_sensitive` is the **only** wall. Measured against a
real home directory, it was missing:

```
.git-credentials                       plaintext passwords
.config/gh/hosts.yml                   GitHub OAuth token, cleartext
AppData/Roaming/GitHub CLI/hosts.yml
.bash_history
.majordomo/chats/*.jsonl               every saved conversation
```

All now refused. Two notes on *how*:

- **`.majordomo` is listed as a directory, not a set of names.** A transcript is
  named for a date, so no per-file rule would ever catch one — and `chats/`
  holds every key and confidence anyone has typed into a conversation.
- **`hosts.yml` needed a third rule, not a name.** That filename is also every
  Ansible inventory ever written, so it is sensitive only under a `gh` or
  `GitHub CLI` parent. `deploy/hosts.yml` still reads fine.

### 3. `Path.home()` isolation — `tests/conftest.py`

A third autouse fixture, alongside the existing `MAJORDOMO_HOME` and
`CLAUDE_CONFIG_DIR` ones. Had to land before anything reads real config, or a
test driving `agent.run` would hand the agent the developer's real profile.

- **Environment variables, not `monkeypatch.setattr(Path, "home", …)`** — the
  project uses both spellings (`Path.home()` at `paths.py:18`,
  `scaffold.py:130`; `expanduser` at `config.py:1551`, `chat.py:1324`), and
  patching the classmethod moves one and leaves the other on the real profile.
- **The fake home is `tmp_path/user-profile`, not `tmp_path`.** As `tmp_path` it
  would contain every project root the suite builds, and every "outside the
  project is refused" assertion would pass while testing nothing.

Six tests already did this by hand; they still win, because they set the same
variables later.

### 4. The factory seam — `tools.py` + `agent.py:1117`

`_read_file_in(…, read_base)` is the body. `read_file` delegates with `None`;
`reader(base)` delegates with the captured base. Same arrangement
`run_command`/`command_runner` share through `_command_in`, so the two
spellings cannot disagree about what is refused.

**The closure is the guard, not tidiness.** `handler(project, **call.arguments)`
does not filter arguments against the schema — every handler ends in
`**_ignored` — so anything in a signature is model-settable. A `read_base`
*parameter* would let a run send `read_file(path="…", read_base="C:/")` and
widen its own base to the whole disk.

Also closed a hole the plan flagged: the one test that exists to catch
schema/handler divergence introspects `HANDLERS`, which is **not** what a run
uses. Four tools are replaced per run by a factory product, and that product is
what the model's arguments reach. There are now tests over the per-run
spellings, and over the captured values *not* being parameters.

---

## Left to do

### Slice 5 — the run says what it read outside

The second half of the user's rule, which does not exist yet: nowhere says
*"read one file outside the project."*

- `OUTSIDE_PROJECT_NOTICE` beside `TRUNCATION_NOTICE` and
  `WALK_CEILING_NOTICE`, appended by the reader **after** `_truncate` so the cap
  cannot eat it.
- `tools.read_was_outside(step.result)`, asked the way `was_truncated` is.
  **Not** a field on `Outcome` or `Step` — re-deriving it at digest time means
  filesystem I/O inside a function documented as a pure projection, whose
  answer can differ from the answer at read time.
- **Its own digest verb**, not a decorated subject: reads dedup into one group
  and `_digest_line` elides at `MAX_DIGEST_SUBJECTS = 8`, so the ninth outside
  read would vanish behind inside reads; and `MAX_SUBJECT_CHARS = 120` can chop
  a suffix off a long absolute Windows path.
- **The emission tuple at `agent.py:821-830`**, which carries its own warning
  that *"a verb missing from this tuple is silently dropped from every digest"*
  — and nothing tests it. Add the verb to the routing *and* the tuple *and* a
  test that every verb reachable from `_VERBS` appears in it.
- **A separately printed line on a clean run.** `chat.agent_trail` opens with
  `if outcome.answer and not outcome.stopped_because: return ""` — on a run that
  succeeds the user never sees the digest at all.

### Slice 6 — config, and telling the model

- `brain.agent_read_root`, default `""` meaning the user's profile. **Five
  places**: `DEFAULTS` (`config.py:276`), the `BrainConfig` field
  (`config.py:610`), the `build()` coercion (`config.py:1455`),
  `config.example.yml`, and **the `mj config` safety report (`cli.py:1203`)** —
  not optional; a read base absent from it is an invisible safety setting.
- `agent.run` resolves `""` → `Path.home()`, replacing the `read_base = None`
  placeholder.
- **Landmine:** `str(Path("").expanduser())` is `"."`, not `""`. Copying
  `scaffold.root`'s coercion would make the base the *process cwd*. Coerce with
  a bare `str()` and `expanduser` only when non-empty — the `agent_shell`
  pattern. And `test_the_example_loads_and_agrees_with_the_defaults` compares
  through `build()` on both sides, so it would **not** catch this. Needs its own
  test.
- **Five places currently tell the model the opposite** and all are load-bearing,
  not documentation — if this is cut, every other slice is inert:
  `read_file.path` *"Path within the project"* (`tools.py:939`), `SYSTEM`
  (`agent.py:390`), and `_no_such`'s *"Paths are relative to the project
  directory"* appended to **every** miss (`tools.py:2176`). The two
  `list_files`/`grep` descriptions stay — those tools stay confined, so their
  wording is now exactly true.
- **Split the refusal message.** `resolve`'s one sentence *"is outside the
  project directory"* will now be served only to refused *writes*, while reads
  of the same path succeed. `SYSTEM` tells the model a refusal will not change
  on a second attempt — so a model that reads `C:/x/a.ts` fine and is then told
  it is "outside the project" by `edit_file` will generalise, and that is how a
  run ends up refusing to read a file it is allowed to read.
- `_check_toplevel` (`tools.py:4719`) says reading a foreign repo *"would reach
  files the project does not contain"*. Behaviour stays; that sentence becomes
  wrong and gets corrected in passing.
- `README.md` — the confinement paragraph *"The file tools stay confined to the
  directory you launched from"* is now **wrong**, and is the most important edit
  in the round.

### Part 3 — the pre-flight line *(independent; can land any time or be dropped)*

Nearly free, because the fact is already computed. At the two sites that
already print the directory (`chat.py:2216`, `chat.py:2868`), add one line when
`file_parent_named_in(task)` is non-empty and outside the root:

```
  (the agent will work in C:\Users\nvps7\portfolio)
  (it will also read from C:\Users\nvps7\Downloads, which the task names)
  Run it? [y/N]
```

Deliberately **not** a general "report every absolute path in the task": the
existing regex finds `/bio`, `/tech-stack`, `p://localhost:3000` and `/` in this
one brief. `file_parent_named_in` requires the file to exist, which is what
makes it quiet.

### Part 4 — the truncation defect *(independent; demoted, still real)*

`_format_result` assembles `exit code N`, stdout, then stderr, and truncates the
**join**, keeping the head — so **a command with over 8,000 characters of stdout
loses its stderr entirely.** Not a theory: `_wanted_input`'s docstring says it,
a test is *named* for it
(`test_the_hint_survives_stdout_long_enough_to_truncate_stderr`), and the
tail-keeping twin `_keep_the_tail` already exists but is used only on the
timeout-kill path. So the same module keeps the right half on the kill path and
the wrong half on the normal one.

Fix is local to `_format_result` — reserve a share of the budget for stderr and
take it from the **tail**, give stdout the remainder from its head. `_truncate`
itself is **not** touched: `read_file` depends on head-keeping and on
`_whole_lines_kept` finding the notice at the end.

---

## Decisions already made — do not reopen

1. **`read_file` is widened. `grep` and `list_files` are not.** The plan was
   approved with all three, and that was a security regression: `grep` calls
   `read_bytes()` on up to 20,000 files *before* the binary sniff and prints
   matching lines to a third-party model provider with `needs_confirmation=False`
   and no prompt. Pointed at a home directory that is an ungated recursive read
   of the profile, not "read a named file". `_NOISE` prunes dev noise only — not
   `AppData`, not `Library`. The motivating case needs one named file. If the
   walks are ever widened they need their own much smaller ceiling and
   `AppData`/`Library` pruning, which is new code this round does not scope.
2. **Outside writes stay refused.** The asking half was deferred.
3. **The read base is captured in a closure, never a handler parameter.**
4. **The read base is injected, never computed as `Path.home()` inside
   `resolve`.** `tempdir` is *under* `home` on Windows
   (`C:\Users\nvps7\AppData\Local\Temp` under `C:\Users\nvps7`), so a base
   computed inside would silently contain every `tmp_path` in the suite and make
   nearly every existing "outside the project" test pass vacuously.
5. **The three ambiguous `resolve` sites keep write semantics:** `_edit_reject`
   (reads pre-gate to count occurrences), `edit_file` (one resolve for both its
   read and its write), and `_where_to_run` (resolves the cwd of an arbitrary
   shell command, a write capability whatever the command turns out to be).

---

## Verification state

```
2666 passed, 2 skipped, 3 failed      (full suite, after slice 4)
mypy: no issues in 40 source files
canaries: 11 for slices 1-4, all caught with their change disabled
```

The **3 failures are pre-existing and unrelated** — a time bomb, not a
regression. `tests/test_cli_assistant.py:171` `seed()` hardcodes `2026-08-28`
and `mj activity` has a 90-day window that closed on 26 November. Offered to
fix; left alone as outside approved scope.

Two canary lessons from this round, both mine:

- A test that **requests** the fixture it is testing passes whether or not the
  fixture is autouse — which was the only property worth asserting.
- A canary mutation has to be *faithful*. Mutating the bare `read_file`'s base
  to `Path.home()` could not fail, because `Path.home()` is not an ancestor of
  the fixture's read base. The test was fine; the mutation was wrong.

### Still to run, by hand, with the brief this came from

1. `/directory C:\Users\nvps7\portfolio`, then hand off the seven-step brief.
   The offer must print the Downloads line **before** `Run it? [y/N]`.
2. The agent must read the resume. One step, no refusal.
3. `write_file` outside `portfolio` must still be refused.
4. The report must name the outside read.
5. `mj config` must print where it may read.
6. A brief naming no outside path must look exactly as it does today.

---

## Also open, from before this round

- The one-token `chat.py:1437` `.resolve()` change — revertible on request.
- `CI=1` — recorded as **decided against**.
- The `test_cli_assistant.py` date time bomb — offered, not fixed.
- The vault entry (`C:\Users\nvps7\Documents\Obsidian Vault\ideas\Majordomo.md`,
  timestamped `.bak` first) goes in at the **end** of the round. The entry: *the
  agent could only read where it could write, and the one fact that would have
  saved the run was already computed and thrown away.*
- Standing constraints: **Claude makes no commits.** `pytest` and
  `mypy majordomo` run **after** implementation is complete, not between slices
  — the exception being slice 3, whose blast radius is global because it changes
  a conftest fixture.

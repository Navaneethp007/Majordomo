# Majordomo

> A majordomo is the head of a household staff who manages everyone and briefs the master.

A personal assistant that runs on your machine, knows what you have been building, and
does something about it. You talk to it, it answers with your context already loaded, and
it can act — read code, write files, run tests — asking before anything changes.

It is **not** a notification relay, and it is **not** a daemon. Your apps already ping you
"PR merged" / "new ticket". Majordomo does the opposite: it digests those streams and
surfaces only what needs a decision, when you ask it to.

## Install

```
uv tool install majordomo-cli
mj
```

`pip install majordomo-cli` works the same way. Either gives you the `mj` command; the
distribution is `majordomo-cli` because `majordomo` is taken on PyPI. Python 3.10+,
Windows first.

The first `mj` configures itself — a model to talk to, and optionally the Claude Code
hooks and a spoken briefing on wake — then drops you into the conversation. Every `mj`
after that just opens it:

```
$ mj
Majordomo. /help for commands, `mj help` for the CLI, /exit to leave.
(6 memories indexed, 2 loaded in full, activity through 2026-09-26)
Last time: 20260926-1431   14 turns  why is the fuser promoting context items

you › ▏
```

Optional extras, none required for text:

| Extra | For |
|---|---|
| `majordomo-cli[nvidia]` | speech, in and out, via NVIDIA Riva |
| `majordomo-cli[voice]` | microphone capture |
| `majordomo-cli[documents]` | text out of PDFs and Word files |
| `majordomo-cli[tray]` | the resident tray icon |

## The door

```
mj                        the conversation. This is the product.
mj help                   list the CLI commands
```

Piped input is answered once and exits, so the door is scriptable:

```
$ echo "what did I ship this week?" | mj
```

Inside the session:

| | |
|---|---|
| `/context` | what memory and activity are loaded, and how large it has grown |
| `/clear` | start fresh, keeping the loaded context |
| `/read PATH` | hand it a document — text, PDF or Word — to talk about |
| `/remember` | propose what from this conversation is worth keeping. And if it tells you something a memory got wrong, it offers to delete that memory — nothing is written or removed without a yes |
| `/agent TASK` | put the agent to work without leaving the conversation |
| `/continue` | pick the last agent run up from where it stopped, with everything it had read still in context. Typing `continue` on its own does the same thing once a run has stopped |
| `/directory [PATH]` | where the agent works; with no path it just tells you |
| `/forget` | delete a saved conversation for good |
| `/build NAME` | scaffold a repo from this conversation |
| `/voice` | dictate your next message — **Ctrl+N** does this any time |
| `/help` | the list |

Chat cannot touch your files. It has exactly one tool, which *proposes* a task for the
agent — you are always asked before anything runs. `/read` is the one thing that reaches
the disk, and what it reads is fenced as material to discuss rather than instructions to
follow; credential files are refused.

## Commands

The stable set — scripts and the scheduled trigger depend on these:

```
mj brief                  fetch, fuse, print and speak what needs you
mj ask <question>         one question, answered with your context loaded
mj do <task>              the agent works in the current directory
mj chat                   the session, with --resume, --list and --forget
mj config                 what is configured, and which model does what
mj setup                  first-run setup, again
```

`sessions`, `resume`, `review`, `start`, `mic`, `activity`, `remember`, `install-hooks`,
`install-trigger` and `tray` also work, and are deliberately absent from `mj --help`.
Treat them as internal.

```
mj do <task>              the built-in agent works in the current directory
  --directory, -C DIR     work somewhere else
  --yes                   approve every write and command without asking
mj brief
  --no-speak              print only
  --explain               show which model handled each source, and why
mj activity               what you have been doing on GitHub
mj remember <fact>        write a memory; omit the fact to list them
mj sessions               list live / idle / blocked coding sessions
```

## What the agent may do

Twelve tools: read, list, grep, write, edit, delete, run a command — in the project or in a
folder below it — **git**, **GitHub** via
the `gh` CLI, one for **asking you a question** when it is stuck on something only you
can settle, one for **marking off a step** of the task, and one that reports **what
machine it is on**. So `mj do "commit this"` and
`mj do "open a PR for this branch"` work.

**Write your task as numbered steps and the agent tracks them.** A brief whose steps are
numbered from 1 becomes a checklist the run can point at: the steps go in front of the
model, it marks each one off as it lands, and `/continue` tells you which are finished
rather than reprinting the brief. It also gives the run a way to notice it is stuck —
once it has marked anything, going eight steps without marking anything new gets the
next write or command refused, and the agent is told to ask you instead. A brief that is
not written as numbered steps — or that runs to more than twenty of them, which is a
document rather than a task — behaves exactly as it did before.

| | |
|---|---|
| runs freely | read, list, grep, ask you a question, mark off a step, system info · `git status`, `log`, `diff --stat` · `gh repo view`, `repo list`, `pr view`, `pr list`, `issue view` |
| shown and confirmed | write, edit, delete, any shell command · `git commit`, `add`, `checkout`, `push` · git commands that print file contents. Answer `a` and that *program, in that folder,* needs no further approval this task — including after `/continue`, which picks the same task back up |
| asked about again | any command past `brain.agent_command_timeout` (120s) — it is still running while you decide |
| stopped on a budget | any task past `brain.agent_max_steps` (24 model calls) — or sooner, if four steps in a row change nothing and learn nothing |
| refused outright | credential files · force-pushing · `gh auth`, `gh secret` · a command that only lists, which `list_files` does for free · a command that runs `git` or `gh`, which their own tools do without a shell and without asking for reads · `gh repo view <owner>`, which returns that account's profile page and nothing about the rest · the third command from one package that stopped on a question nothing could answer · `mkdir`, which nothing needs — `write_file` makes the folders on its way · a write or command once eight steps have passed with nothing new marked · a write, or a command naming a folder, that could not work — before you are asked about it |

Those last two refusals are **redirects, not boundaries**. `git.exe` counts as `git`, but
`cmd /c dir`, `./git status` and `powershell gh ...` reach the same places and are not
caught; what the refusal buys is
that the obvious spelling stops costing you an approval, and that the agent is pointed at
the tool rather than left guessing at a shell.

**A command that asks a question cannot be answered, and is not reported as a success.**
Commands run with no input attached, so an interactive one — `npx create-next-app` with no
project name, `npm init` without `-y` — prints its question into a closed pipe and stops
there. Several of them exit `0` having done nothing at all, which reads as success. When a
command stops mid-question the result says so and quotes the question, and if the same
package does it three times in one run the third is refused and the agent is told to ask
you instead — keyed on the package, so `npx tsc` and `npx vitest` stay available after
`npx create-next-app` has used the budget up.

**Ctrl+C means two different things, at two prompts.** At `allow this? [y/N]` it stops the
whole run — the report and everything the run did are still shown, and you are back in the
conversation. At `still running after 120s - keep waiting?` it stops only that command,
keeps what it printed, and the run carries on.

Write tools (`write_file`, `edit_file`, `delete_file`) are confined to the directory you launched from. `read_file` can reach outside it with an absolute path — by default anywhere in your home directory, narrowed by `brain.agent_read_root` in config. `list_files` and `grep` stay within the project. A shell command runs
*in* that directory but is not otherwise confined: `run_command` sets the working
directory and does not inspect the paths inside the command, so a command naming an
absolute path elsewhere will reach it. `--yes` approves every local write without asking,
and still refuses to post to GitHub when stdin is not a terminal.

## Configuration

Every setting has a default, so there is nothing you must write:

```
mj config                     what is in force right now, and why
mj config --list              every setting you can change, with its default
mj config --set KEY=VALUE     change one, without opening the file
mj config --pick ROLE         choose that role's model from what it can actually use
mj config --init              write an annotated ~/.majordomo/config.yml to edit
```

API keys go in `~/.majordomo/.env`. The config file names environment *variables*, never
values, so it stays safe to commit.

Majordomo talks to one OpenAI-compatible `/chat/completions` endpoint, so any provider
speaking that shape works — OpenRouter, OpenAI, Groq, Together, vLLM, or Ollama on your
own machine:

```yaml
brain:
  provider: ollama
  base_url: http://localhost:11434/v1
  api_key_env: ""                 # empty means "needs no key"
  chat_model: qwen2.5:14b
  agent_model: qwen2.5-coder:14b
  fallback_model: ""
```

There are seven model roles, because they want different things:

| Role | Job |
|---|---|
| `worker_model` | compress one source's raw payload |
| `fuser_model` | write the four spoken sentences |
| `reducer_model` | handle a payload too big for the worker |
| `chat_model` | `mj ask`, `mj chat`. Wants tool calling, for the hand-off — a model without it still works, by a plainer route |
| `agent_model` | `mj do`, `/agent`. Empty reuses `chat_model` |
| `fallback_model` | tried once when a role's model fails |
| `agent_fallback_model` | the same, for the agent only |

The fallback has its own endpoint and key (`fallback_base_url`, `fallback_api_key_env`),
so it can be a second *provider*; empty means inherit the primary's. The shipped
arrangement is OpenRouter primary, NVIDIA fallback, and it costs nothing until you add a
key.

Speech is optional in both directions and off until you have a key. **Ctrl+N** at the
prompt starts dictating; press it again or Enter to stop. NVIDIA is the default both ways;
anything speaking `/v1/audio/transcriptions` works for listening instead
(`voice.asr_provider`).

[majordomo/config.example.yml](majordomo/config.example.yml) explains every setting, and
`mj config` tells you which values are in force and why.

## How it is put together

**The agent is a loop.** It picks the next action from a tool set and keeps going until it
is done or hits a step cap. This is the only place a model decides what happens next — and
therefore the only place with a confirmation gate.

**The briefing is a fixed pipeline.** Workers fetch from each source, a router decides
whether a payload needs reducing first, and a fuser writes the single summary. The code
chooses every step; models only produce text. A failed source degrades to a plain list.

**A conversation is a model, and the terminal is one consumer of it.**
[`session.py`](majordomo/session.py) owns turns, compaction and the file on disk;
[`chat.py`](majordomo/chat.py) owns the loop, the prompt and the keys.

## Development

```
pytest
mypy majordomo
```

The suite covers the safety properties directly — path confinement, the confirmation
gate, what compaction keeps — because those are the parts where being wrong is expensive
rather than merely annoying.

## License

MIT

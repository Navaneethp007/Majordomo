"""What the agent can actually do, and what it must ask before doing.

Two halves, and the split is the safety model:

- **Reads** — ``read_file``, ``list_files``, ``grep`` — run freely. Looking at
  code cannot break anything.
- **Writes and commands** — ``write_file``, ``edit_file``, ``run_command`` — are
  shown and confirmed first. A free model driving a loop *will* be wrong
  sometimes; the gate is what makes that survivable rather than expensive.

── A THIRD CASE: TOOLS THAT ARE BOTH ────────────────────────────────────────
``git`` and ``github`` do not fit either half, because what they are depends on
their arguments: ``git log`` changes nothing and ``git commit`` changes
everything. A per-tool flag cannot express that, so ``Tool.gate`` narrows the
decision to the individual call — see ``Tool.requires_approval`` for why that is
a method rather than a widened boolean, and ``_git_needs_approval`` for the
classification itself.

The important consequence is that **a read is not automatically safe**. Deciding
``git`` reads were free would have opened a new ungated path to credentials,
because ``git show HEAD:.env`` prints a file ``read_file`` flatly refuses. So
content-printing git commands are gated even though they only read, and the
denylist reaches into git's arguments too. Three places now enforce one rule:
``resolve`` for paths, ``within`` for what a walk yields, and
``_refuse_sensitive_argument`` for what git is asked to print.

Outward-facing writes are a fourth case again, handled in ``cli``: a comment
posted under your name cannot be withdrawn, so ``--yes`` refuses them when
nobody is at the terminal.

── ON PATH CONFINEMENT ──────────────────────────────────────────────────────
Every path is resolved to canonical form and checked against the project root
before anything opens it. The check is on the *resolved* path deliberately:
``../../.ssh/id_rsa`` and a symlink pointing outside both look innocent until
resolved, and a model that has read something it should not cannot unread it.

This is the same check ``scaffold.plan`` makes before creating a directory —
kept here rather than shared because the failure modes differ: scaffold refuses
and stops, an agent tool refuses and reports back so the model can try
something else.

Confinement is not sufficient on its own, because the root is whatever
directory you launched from — often a home directory, which contains ``.env``,
``.ssh`` and the rest. So there is a second rule: ``is_sensitive`` refuses
credential files *wherever* they sit, inside the root included. See its
docstring for why that one is a flat refusal rather than a prompt.

``run_command`` is outside both rules — a shell is a shell, and ``type .env``
would work. That is precisely why commands are confirmed and reads are not.
─────────────────────────────────────────────────────────────────────────────

Every tool returns a string, including its errors. An exception here would end
the agent's turn; a string saying "no such file" is something the model can read
and act on, which is almost always what you want.
"""
from __future__ import annotations

import difflib
import os
import platform
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from majordomo import markers

#: Longer than this and a tool result starts crowding out the conversation.
#: Truncation is always stated, so the model can ask for a narrower slice.
MAX_RESULT_CHARS = 8_000

#: How long a command may run before it is killed, when nothing says otherwise.
#:
#: The default rather than the limit: `brain.agent_command_timeout` overrides it,
#: because two minutes is right for a stuck test run and wrong for `npm install`
#: on a cold cache — which is not a hypothetical, it is why this became a config
#: value. See `command_runner` for why the override is a closure and not an
#: argument.
COMMAND_TIMEOUT = 120

#: How long a networked `gh` call may take. Separate from COMMAND_TIMEOUT
#: because the trade-off differs: a local command that hangs for two minutes is
#: a stuck test run, while `gh pr create` is a round trip to GitHub and 10s — the
#: value `workers/github.py` uses for minting a token — would fail on a slow
#: connection for no reason.
NETWORK_TIMEOUT = 60


class ExecutableMissing(Exception):
    """A required external program is not on PATH."""


class StopRun(Exception):
    """The user asked for the whole run to stop, not for one call to be refused.

    ── WHY "STOP" HAD TO BECOME A DIFFERENT ANSWER FROM "NO" ────────────────
    ``cli._ask_to_allow`` used to catch ``KeyboardInterrupt`` and return ``"n"``,
    which made Ctrl+C at ``allow this? [y/N]`` byte-for-byte identical to typing
    no: one call declined, the key remembered in ``cli.Gate._declined``, and the
    loop straight on to the next tool call — then ``declined already — not
    asking again`` for the rest of the run. Measured on a real run: fourteen of
    twenty-four steps spent that way. **There was no way to stop an agent going
    in circles except to answer every remaining prompt.**

    ── AND WHY THIS IS NOT JUST LETTING THE INTERRUPT THROUGH ───────────────
    That was tried and is recorded in ``cli._asked_at_the_terminal``: the
    interrupt escaped ``_run_command`` before the kill, orphaning the process
    tree, *"and nothing on the way out caught it either, so a `mj chat` run lost
    its outcome, its report and both turns after the user had already spent
    approvals on it."* Both things have to hold at once — the run ends, and
    everything it did is still reported — so this is a controlled stop that
    ``agent.run`` turns into an ordinary ``stopped_because``, exactly like the
    step cap.

    Here rather than in ``agent`` because ``cli`` raises it and ``agent`` catches
    it, and both already import this module. A new import edge for one exception
    would be the only reason either of them knew about the other.

    Deliberately **not** raised by ``_asked_at_the_terminal``: Ctrl+C at ``still
    running after 120s - keep waiting?`` means *stop waiting*, which kills that
    command, keeps what it printed, and carries the run on. Two prompts, two
    meanings for one keystroke, both written down.
    """


def _resolve_exe(name: str) -> str:
    """Find an executable, by path rather than by name.

    Resolved through ``shutil.which`` rather than handed to the OS as a bare
    name, for the reason ``workers/github.py`` records: on Windows a scoop or npm
    install is a ``.cmd`` shim, which ``subprocess`` will not execute without a
    shell. ``which`` finds the shim by PATHEXT and returns a path that runs
    directly, so ``shell=False`` stays possible.

    (``scaffold.py`` passes a bare ``"git"`` and gets away with it because a
    failed ``git init`` there is only a warning. A tool cannot be so relaxed.)
    """
    import shutil

    found = shutil.which(name)
    if not found:
        raise ExecutableMissing(f"{name} is not on PATH")
    return found


def _decode_output(raw: bytes) -> str:
    """Bytes from a child process to text, trying UTF-8 before the locale codec.

    Separate from ``_decode``, which is for *file* contents and leads with a
    byte-order mark. Process output has no BOM and a different problem: what
    codec it is in depends on which program wrote it.

    ── WHY A FALLBACK AND NOT A CHOICE ──────────────────────────────────────
    Neither single answer is right, which I established by measuring rather
    than reasoning. On this machine, for one em dash:

        git            emits e2 80 94   — UTF-8, whatever the console code page
        a python child emits 97         — cp1252, from its own locale

    So forcing UTF-8 makes ``git log`` correct and breaks every Windows-native
    command (``97`` is not valid UTF-8 at all — "invalid start byte"), and
    keeping the locale codec does the exact opposite, silently, which is how
    ``git log`` came back mangled.

    The way out is that **UTF-8 is self-validating**: byte sequences that are not
    UTF-8 are overwhelmingly detectable as such, while cp1252 maps almost
    everything to *something* and so can never report a failure. Trying the
    strict, checkable codec first and falling back to the permissive one is
    therefore reliable in a way the reverse ordering could never be.
    """
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        import locale

        return raw.decode(locale.getpreferredencoding(False), errors="replace")


def _run(argv: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    """Run a program directly — no shell — and hand back the completed process.

    The one seam both the ``git`` and ``github`` tools go through, which is what
    lets tests run git for real and stub ``gh`` at a single point. Two seams
    (``which`` *and* ``subprocess.run``) is the fragility the network guard in
    ``conftest`` was written about.

    ── ON THE DECODING ──────────────────────────────────────────────────────
    ``encoding="utf-8"`` is not decoration. ``text=True`` alone decodes with the
    locale codec — **cp1252** on a default Windows install — while git and ``gh``
    emit UTF-8 regardless of the console code page. Measured across em dashes,
    ellipses, emoji, CJK, Devanagari and accented Latin: every one of them
    *silently mojibakes*, and only a C1 control byte raises. Silent corruption is
    the worse outcome, because a ``UnicodeDecodeError`` would at least be
    noticed — instead the model is handed mangled text and told it is the commit
    message. This project's own history is full of em dashes, so ``git log`` here
    was the trigger case.

    Raises:
        ExecutableMissing: via ``_resolve_exe``.
        subprocess.TimeoutExpired, OSError: left to the caller, because what a
            timeout *means* differs per tool — for ``git`` it is a retry, and for
            ``gh pr create`` the pull request may already exist.
    """
    return subprocess.run(
        [_resolve_exe(argv[0]), *argv[1:]],
        cwd=str(Path(cwd).resolve()),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _format_result(result: subprocess.CompletedProcess) -> str:
    """The shape every command result takes. Shared so they cannot drift.

    Accepts a process captured either as bytes or as text, because its two
    callers differ: ``_run`` knows it is talking to git or ``gh`` and can demand
    UTF-8, while ``run_command`` runs anything and has to sniff. Both end up
    here so the ``exit code N`` / ``stdout:`` / ``stderr:`` shape is written once.

    When both streams are non-empty, stderr gets a reserved share of the
    budget taken from its **tail** — failure summaries live there, and a long
    stdout would swallow them entirely under the naive join-then-truncate.
    ``_truncate`` is not touched: ``read_file`` depends on head-keeping and on
    ``_whole_lines_kept`` finding the notice at the end.
    """

    def text(stream) -> str:
        if stream is None:
            return ""
        return _decode_output(stream) if isinstance(stream, bytes) else stream

    parts = [f"exit code {result.returncode}"]
    out, err = text(result.stdout), text(result.stderr)
    out_s, err_s = out.strip(), err.strip()
    if out_s and err_s:
        # Reserve a quarter of the budget for stderr so a long stdout cannot
        # displace it. Take stderr from the tail — failure summaries live there.
        # The notice is inserted when stdout is cut: a shortened string that does
        # not say so reads as the whole of a shorter thing.
        err_budget = MAX_RESULT_CHARS // 4
        stdout_budget = MAX_RESULT_CHARS - err_budget
        if len(out_s) > stdout_budget:
            out_s = out_s[:stdout_budget] + f"\n{TRUNCATION_NOTICE}"
        if len(err_s) > err_budget:
            err_s = err_s[-err_budget:]
        parts.append("stdout:\n" + out_s)
        parts.append("stderr:\n" + err_s)
        return "\n".join(parts)
    if out_s:
        parts.append("stdout:\n" + out_s)
    if err_s:
        parts.append("stderr:\n" + err_s)
    return _truncate("\n".join(parts))


@dataclass(frozen=True)
class Tool:
    """One capability, plus whether using it needs a human to say yes."""

    name: str
    description: str
    parameters: dict
    #: Reads run freely; anything that changes the world asks first.
    needs_confirmation: bool = False
    #: Narrows the gate to *particular calls*. Consulted only when
    #: ``needs_confirmation`` is already true, so a tool is either never gated,
    #: always gated, or gated by this predicate — never accidentally ungated.
    gate: Callable[[dict], bool] | None = None
    #: Returns an ``"ERROR: …"`` string when these arguments cannot be used at
    #: all, else "". Checked *before* the gate, so a call that could never run
    #: does not interrupt anyone to ask about it — see ``Tool.unusable``.
    #:
    #: **The boundary is wider than "cannot run", and deliberately so.** A call
    #: is also refused when an ungated tool returns the same thing and the error
    #: says which — ``_refuse_listing`` was the first case, and its docstring
    #: argues it against ``_refuse_missing_directory``'s recorded objection to
    #: exactly this widening. ``_refuse_tool_shadowing`` is the second, on the
    #: same ground. Its ``mkdir`` rows are a **third** and narrower ground, kept
    #: distinct deliberately: not "a free tool does this" but "this call cannot
    #: help" — the original purpose — applied for the first time to a call that
    #: *succeeds*. The condition on the wider half is strict: there
    #: has to be an *exact* free equivalent, and the error has to name it, so
    #: the model is redirected rather than stopped. Anything short of that
    #: belongs in a tool description, not here.
    #:
    #: Takes the project root as well as the arguments, because one refusal
    #: needs it: a ``cd`` to a directory that is not there is worth answering
    #: with *the directory that is*, and a near-miss against it is worth
    #: pointing out. The two older rejects are pure functions of their argv and
    #: ignore it. Anything that wants the root must still be a pure function of
    #: these two — ``_git_reject`` records the rule, and why
    #: ``_refuse_foreign_repo`` stays after the gate instead: it shells out.
    reject: Callable[[Path, dict], str] | None = None

    def unusable(self, root: Path, arguments: dict) -> str:
        """Why this call cannot run, or "" if it can.

        Exists because of what a real session looked like::

            git (bad arguments)
            allow this? [y/N] y
            · git (bad arguments)

        The model sent the wrong shape, the gate dutifully asked permission for
        a call already known to be impossible, and the user approved nothing
        happening. A prompt that cannot lead anywhere is worse than no prompt:
        it spends the one thing the gate depends on, which is being worth
        reading.
        """
        if self.reject is None:
            return ""
        try:
            return self.reject(root, arguments)
        except Exception:  # pragma: no cover - a validator must never raise
            return ""

    def requires_approval(self, arguments: dict) -> bool:
        """Does **this** call need a human? The single answer to that question.

        Some tools are read *and* write depending on their arguments — ``git``
        is the reason this exists, where ``log`` changes nothing and ``commit``
        changes everything. A per-tool boolean cannot express that, and the
        alternatives are worse:

        - Splitting into ``git`` and ``git_write`` hands the model a lever on its
          own gate, and the argument classifier would still be needed to stop it
          calling the wrong one.
        - Widening ``needs_confirmation`` to ``bool | Callable`` is the trap. A
          function object is **truthy**, so every ``if tool.needs_confirmation``
          in the codebase would keep compiling, keep passing, and silently mean
          "always gate". A union that degrades to the wrong answer rather than an
          error is not a refactor.

        Note what is *not* here: nothing in ``schema()`` reports this. The model
        is told about the split in prose, and finds out it guessed wrong from an
        error message. Declaring it on the wire would be write-ness asserted by
        the least trustworthy party, and we would then have to either trust it
        (a hole) or ignore it (dead weight).
        """
        if not self.needs_confirmation:
            return False
        return self.gate is None or self.gate(arguments)

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _obj(**properties) -> dict:
    required = [name for name, spec in properties.items() if spec.pop("_required", True)]
    return {"type": "object", "properties": properties, "required": required}


# ---------------------------------------------------------------------------
# Classifying a git invocation
#
# ── WHY THIS IS NOT JUST "READS ARE FREE" ──────────────────────────────────
# The obvious split — log/status/diff free, commit/push gated — is wrong, and
# it took measuring to see why. ``read_file`` flatly refuses ``.env`` because
# "there is no answer to 'shall I send your private key to OpenRouter?' that
# should be yes". But git prints file contents too:
#
#     read_file(".env")      ERROR: holds credentials and cannot be read
#     git show HEAD:.env     prints it, verbatim
#     git log -p             prints it, verbatim
#
# So a free ``git show`` would be a brand-new ungated path to exactly the thing
# the denylist exists to stop, and the model would not even have to try: it is
# the normal way to read an old version of a file. This is the same hole
# ``within`` closes for ``grep``, for the reason recorded there — grep prints
# matching *lines*, so confining the directory is not enough.
#
# Hence two rules rather than one. Content-printing reads are gated, and any
# argument naming a credential file is refused outright.
# ---------------------------------------------------------------------------

#: Subcommands that only ever report. An **allowlist**: a subcommand nobody
#: thought of must be gated, because next year's git will have one and being
#: wrong in that direction costs a prompt rather than a mistake.
#:
#: ── WHY ``cat-file`` IS NOT HERE ─────────────────────────────────────────────
#: It was, and that was a hole as bad as the one this whole classification
#: exists to close. Two free calls:
#:
#:     git ls-tree HEAD            100644 blob 15f649ce…  .env
#:     git cat-file blob 15f649ce  OPENROUTER_API_KEY=sk-SUPERSECRET
#:
#: and the key is in a provider's logs with no human in the loop.
#: ``_refuse_sensitive_argument`` cannot help, because there is no path in that
#: argv — only a hash.
#:
#: The rule that actually holds is not "does it print file contents": ``blame``
#: prints a whole file and is free, which is fine, because ``read_file`` is free
#: too and the path can be checked. The rule is **whether the thing it prints
#: can be reviewed before it runs**. A path can; an object id cannot. So any
#: subcommand addressing content by object id is gated, and ``cat-file`` and
#: ``diff-tree`` are plumbing whose whole job is exactly that.
#:
#: Worth noting that ``cat-file -p`` *was* already gated — by coincidence, since
#: ``-p`` is in ``_GIT_PATCH_FLAGS`` for ``log -p``. The ``blob`` spelling takes
#: no flag and sailed straight through. Protection that holds for one spelling
#: of a command and not the obvious adjacent one is not protection.
#:
#: This is the same lesson as ``within`` two docstrings up: naming which file is
#: allowed is not enough when the tool can reach the contents another way.
_GIT_READS = frozenset({
    "status", "log", "show-branch", "blame", "rev-parse", "rev-list",
    "describe", "shortlog", "ls-files", "ls-tree",
    "merge-base", "name-rev", "whatchanged", "count-objects", "version",
})

#: Two-word reads, where the subcommand alone does not settle it.
_GIT_READ_PAIRS = frozenset({("stash", "list")})

#: Reads *only* while they are listing. Bare they report; with an argument they
#: create or delete, and `branch -D` must never run unasked.
#:
#: ``stash`` was here and should never have been: bare ``git stash`` is
#: ``git stash push``, not ``git stash list``. It ran free and silently reverted
#: uncommitted work — and the inversion was complete, because ``stash pop``, the
#: *recovery*, asked permission while the destruction did not. Every other member
#: genuinely lists when bare.
_GIT_LISTERS = frozenset({"branch", "tag", "remote", "config"})

#: Flags that make a listing subcommand do something else.
_GIT_LIST_FLAGS = frozenset({
    "-a", "-r", "-v", "-vv", "-l", "--all", "--list", "--verbose", "--remotes",
    "--show-current", "--contains", "--merged", "--no-merged", "--sort",
})

#: Flags that turn a report into a dump of file contents. ``log`` is free until
#: one of these appears, at which point it is as revealing as ``read_file``.
_GIT_PATCH_FLAGS = frozenset({"-p", "-u", "--patch", "--full-diff", "--raw"})

#: Subcommands that print file contents by default, so they are always gated.
_GIT_PRINTS_CONTENT = frozenset({"show", "diff", "difftool"})

#: ...unless the output is restricted to names and counts.
_GIT_SUMMARY_FLAGS = frozenset({
    "--stat", "--numstat", "--shortstat", "--dirstat", "--summary",
    "--name-only", "--name-status", "--check", "--quiet",
})


def _git_reject(args) -> str:
    """Everything about a git call that can be refused without running anything.

    ── WHY REFUSALS BELONG BEFORE THE GATE ──────────────────────────────────
    A refusal is a call that cannot run, so asking about it is the same mistake
    as asking about a malformed one — and worse here, because of what it looks
    like::

        run: git push --force
        allow this? [y/N] y
        ERROR: force-pushing is refused by this tool…

    The user is asked to authorise a force push, agrees, and is then told no.
    That does not merely waste the prompt, it misrepresents what the tool will
    do. ``unusable``'s docstring had the principle right and this was wired to
    only one of its two sources.

    **One refusal deliberately stays after the gate:** ``_refuse_foreign_repo``
    shells out to ``git rev-parse``, and running git before the user has agreed
    to anything is a different trade from reading the argv. Everything here is a
    pure function of the arguments; that one is not. If a refusal is ever added,
    the question to ask is which of those two it is.

    The handler calls this too, so the gate and the handler cannot disagree
    about what is refusable — the only thing that makes skipping a prompt safe.
    """
    argv = _argv(args, "git")
    if isinstance(argv, str):
        return argv

    if argv[0].startswith("-"):
        return (
            f"ERROR: {argv[0]!r} comes before the subcommand, and this tool "
            f"accepts no options there — they can redirect git outside the "
            f"project or change how it behaves. Start with the subcommand."
        )

    return _refuse_sensitive_argument(argv) or _refuse_force_push(argv)


def _gh_reject(args) -> str:
    """The same, for gh. See ``_git_reject`` for why these run before the gate."""
    argv = _argv(args, "gh")
    if isinstance(argv, str):
        return argv

    noun, _verb = _gh_pair(argv)
    if noun in _GH_REFUSED:
        return (
            f"ERROR: `gh {noun}` is refused by this tool and will be refused "
            f"every time — it handles credentials, or bypasses the read/write "
            f"split entirely. If the user needs it, they should run it "
            f"themselves."
        )

    if noun == "api":
        return _refuse_sensitive_api_path(argv)
    return _redirect_bare_owner(argv)


def _redirect_bare_owner(argv: list[str]) -> str:
    """"ERROR: …" for ``gh repo view <owner>``, naming ``repo list`` instead.

    ── WHY A REFUSAL AND NOT A NOTE ─────────────────────────────────────────
    Measured. ``gh repo view Navaneethp007`` is not an error to gh: it finds the
    profile repository — ``Navaneethp007/Navaneethp007``, the README with the
    animated banner — and returns **exit 0**. So it looks like a success, says
    nothing about the twenty other repositories under that account, and the run
    that sent it went on to search the global index and spend five more steps on
    a stranger's project with a similar name.

    A result that looks right and answers a different question is the worst
    thing this tool can return, and a note appended to a successful-looking
    result is read as commentary. ``_refuse_listing``'s test applies and is met:
    there is an exactly equivalent free tool and it is strictly better.

    Only for a target with no ``/`` in it. ``repo view owner/name`` is the whole
    point of the subcommand, and ``repo view`` with no target at all means the
    repository you are in, which is also fine.
    """
    noun, verb = _gh_pair(argv)
    if (noun, verb) != ("repo", "view"):
        return ""
    # The word immediately after the verb, and only if it is a word. Filtering
    # flags out of the whole tail instead would promote a *flag's value* into
    # the target slot -- `repo view --json name owner/x` would read as the
    # target "name" and be refused for having no slash. `_gh_pair`'s docstring
    # records the same mistake made one classifier earlier. gh puts the
    # positional first, so this is where a target is.
    rest = argv[2:]
    if not rest or rest[0].startswith("-") or "/" in rest[0]:
        return ""
    targets = rest
    return (
        f"ERROR: `gh repo view {targets[0]}` names an owner, not a repository — "
        f"it would return that account's profile repository and tell you "
        f"nothing about the rest. To see what {targets[0]} has, send "
        f'["repo", "list", "{targets[0]}"], which needs no approval. For one '
        f'repository, name it in full: ["repo", "view", "{targets[0]}/<name>"].'
    )


#: Decoding passes before giving up. Three is well past anything a real path
#: needs; the cap exists so a pathological input cannot spin here.
_MAX_UNQUOTE_PASSES = 4


def _fully_unquoted(text: str) -> str:
    """Percent-decode until it stops changing.

    One pass was enough for ``%2Eenv``, which GitHub reads as ``.env``, and not
    enough for ``%252Eenv`` — that decodes to ``%2Eenv``, which a single pass
    then compares literally and lets through.

    Whether GitHub itself decodes twice is not something I can establish without
    a live API call, and guessing is the wrong move either way: decoding to a
    fixed point removes the question instead of betting on the answer. ``unquote``
    is idempotent once no ``%`` remains, so the loop terminates on its own and
    the cap is belt rather than braces.
    """
    from urllib.parse import unquote

    for _ in range(_MAX_UNQUOTE_PASSES):
        decoded = unquote(text)
        if decoded == text:
            return text
        text = decoded
    return text


def _refuse_sensitive_api_path(argv: list[str]) -> str:
    """"ERROR: …" if an API path names a credential file, else "".

    ``gh api repos/o/n/contents/.env`` returns the file base64-encoded, and was
    a free read — while ``read_file(".env")`` refuses and ``git show HEAD:.env``
    refuses. The denylist had two doors covered and a third standing open.

    This does **not** inherit the ``gh pr diff`` exception. That one is scoped to
    the diff of a pull request somebody asked to have reviewed, and is justified
    on those grounds. ``api …/contents/…`` is arbitrary file read across the
    whole scope of the user's token — including every private repository it
    reaches — which is a different thing wearing the same "it is only remote"
    label. The asset ``is_sensitive`` protects is the user's own secrets, and a
    private repo of theirs is exactly where those live.
    """
    for item in argv[1:]:
        if item.startswith("-"):
            continue
        candidate = _fully_unquoted(item.split("?")[0])
        # As segments: `.ssh/id_rsa` has to be caught on either.
        for segment in candidate.split("/"):
            if segment and is_sensitive(Path(segment)):
                return (
                    f"ERROR: {item!r} names a credential file. It cannot be read "
                    f"through the API any more than through read_file — a read "
                    f"means the contents reach a model provider, and the token "
                    f"here reaches the user's private repositories. Ask the user "
                    f"what is configured there instead."
                )
    return ""


def _reject_argv(args, program: str) -> str:
    """"ERROR: …" if these arguments are unusable, else "".

    The same `_argv` the handler calls, so the gate and the handler cannot
    disagree about what is runnable — which is the only way this is safe, since
    skipping the prompt for an invalid call is only correct while the call truly
    cannot execute.
    """
    result = _argv(args, program)
    return result if isinstance(result, str) else ""


def _git_subcommand(args) -> str:
    """The subcommand, or "" when there is not one."""
    for item in args or []:
        text = str(item)
        if not text.startswith("-"):
            return text
    return ""


def _git_needs_approval(args) -> bool:
    """Does this git invocation need a human? Defaults to yes.

    ── WHY THIS IS TWO FUNCTIONS ────────────────────────────────────────────
    It was one, as a chain of short-circuits — which meant the *order* of the
    branches was part of the policy, and nothing said so. Adding
    ``stash list`` as a read put a special case above the patch-flag gate, so
    ``git stash list -p`` dumped a stashed diff for free. Three defects in this
    one classifier had that shape: ``-p`` protecting ``cat-file`` only by
    coincidence, ``stash`` being the one lister that does not list, and then a
    special case placed ahead of a general guard while explaining why it could
    not go through the general path.

    So the unconditional refusals live here and the allowlist lives in
    ``_git_is_read``, which can only ever answer "is this one of the known
    reads". A branch added to the allowlist *cannot* be placed above a gate,
    because the gate is not in that function. Order stops being load-bearing.
    """
    items = [str(item) for item in (args or [])]
    subcommand = _git_subcommand(items)
    if not subcommand:
        return True

    flags = {item for item in items if item.startswith("-")}
    rest = [item for item in items if not item.startswith("-")][1:]

    # Unconditional: a report that has become a file dump. `log -p`,
    # `show --raw`, `stash list -p`. Nothing in the allowlist can undo this,
    # which is the whole reason it is not in the allowlist's function.
    if flags & _GIT_PATCH_FLAGS:
        return True

    return not _git_is_read(subcommand, flags, rest)


def _git_is_read(subcommand: str, flags: set[str], rest: list[str]) -> bool:
    """Is this one of the enumerated reads? Unknown is not a read.

    Only ever consulted *after* the unconditional gates in
    ``_git_needs_approval``, so nothing here can make a dangerous call free.
    """
    if (subcommand, rest[0] if rest else "") in _GIT_READ_PAIRS:
        # `stash list`: harmless, and unreachable through `_GIT_LISTERS` because
        # bare `stash` is a write.
        return True

    if subcommand in _GIT_PRINTS_CONTENT:
        # Free only when the output is reduced to names and counts, which is
        # what "what changed?" usually means and which reveals nothing.
        return bool(flags & _GIT_SUMMARY_FLAGS)

    if subcommand in _GIT_READS:
        return True

    if subcommand in _GIT_LISTERS:
        # Listing only: no positional arguments, and no flag we do not know to
        # be a listing flag. `branch` is free, `branch -D old` is not.
        unknown = {f for f in flags if f.split("=")[0] not in _GIT_LIST_FLAGS}
        return not (rest or unknown)

    return False


# ---------------------------------------------------------------------------
# Classifying a gh invocation
#
# The same allowlist discipline as git, with one difference that changes the
# stakes: a write here is **outward facing**. A bad commit is recoverable with
# git; a pull request opened or a comment posted under your name on somebody
# else's repository is not. So the gated set is shown with its body (see
# ``preview_call``), and ``cli`` refuses it outright when nobody is watching.
# ---------------------------------------------------------------------------

#: ``(noun, verb)`` pairs that only ever report.
_GH_READS = frozenset({
    ("pr", "view"), ("pr", "list"), ("pr", "diff"), ("pr", "checks"),
    ("pr", "status"),
    ("issue", "view"), ("issue", "list"), ("issue", "status"),
    ("repo", "view"), ("release", "view"), ("release", "list"),
    # `repo list` reports and nothing else, exactly like the two `list` pairs
    # above it -- and leaving it out had a measured cost. It is the only command
    # that answers "what does this person have", `search repos` was free, and a
    # model picking the cheap read got one result for an account with twenty
    # repositories. Forty steps of reading strangers' repositories followed.
    ("repo", "list"),
    # `run list` only. `run view --log` dumps a CI log, and CI logs routinely
    # contain tokens that were masked in the web UI but not in the raw output —
    # a realistic secret path, and one no local denylist can reach.
    ("run", "list"), ("workflow", "list"),
    ("cache", "list"), ("label", "list"), ("search", "prs"),
    ("search", "issues"), ("search", "repos"),
})

#: Nouns refused outright, whatever the verb. Not classified — excluded.
#:
#: ``auth`` would print or change a credential through a model. The rest manage
#: secrets and keys, which is never something to do by proxy.
#:
#: ``api`` **was** here, refused on the grounds that it is "an arbitrary HTTP
#: client carrying the user's token". That argument does not survive contact:
#: every ``gh`` subcommand carries the token, ``pr view`` as much as ``api``, and
#: nothing here can read it either way — it is held by a CLI the user
#: authenticated themselves.
#:
#: The real distinction is narrower and does not justify a refusal. ``api`` is
#: the one subcommand whose read/write-ness is not in its name: everything else
#: is decided by ``(noun, verb)``, while ``gh api repos/x`` reads and
#: ``gh api -X POST repos/x/issues`` writes. That makes it harder to classify,
#: not impossible — see ``_gh_api_writes``. Refusing it also cost something
#: real: reading the files of a repository you do not have locally, which is
#: exactly what someone asking "summarise this repo" wants.
_GH_REFUSED = frozenset({
    "auth", "secret", "ssh-key", "gpg-key", "config", "alias",
    "codespace", "variable",
})

#: Flags that set the method explicitly. ``--method GET`` is a read even with
#: fields attached — gh then sends them as a query string.
_GH_METHOD_FLAGS = ("-X", "--method")

#: Flags that add request parameters. Their mere presence makes gh switch to
#: POST unless a method says otherwise, which its own ``--help`` states: "adding
#: request parameters will automatically switch the request method to POST". So
#: the absence of ``-X`` is **not** enough to call something a read.
_GH_FIELD_FLAGS = ("-f", "--raw-field", "-F", "--field", "--input")

#: Methods that only read.
_GH_READ_METHODS = frozenset({"get", "head"})

#: Endpoints that return bytes nobody can review before the call is made.
#:
#: ── THE QUESTION, ASKED OF ENDPOINTS THIS TIME ───────────────────────────────
#: ``_GIT_READS`` settled the rule locally: it is not "does this print file
#: contents" — ``blame`` does and is free, because the path can be checked —
#: it is **whether what gets printed can be reviewed before it runs**. A path
#: can be; an object id cannot.
#:
#: That rule was then applied to subcommand names and not to this endpoint
#: surface, so the same two-step came straight back over HTTP::
#:
#:     gh api repos/o/n/git/trees/HEAD?recursive=1   paths and blob shas
#:     gh api repos/o/n/git/blobs/<sha>              the file, by sha
#:
#: which is ``ls-tree`` → ``cat-file blob`` with a different transport. The
#: archives belong here for the same reason at larger scale — a tarball is the
#: whole repository including whatever was committed to it — and so do the raw
#: log endpoints, which are what ``gh run view --log`` wraps. Gating the wrapper
#: and leaving the endpoint free was the same mistake twice in one feature.
#:
#: ``git/trees`` stays free: names and shas, no content, exactly as ``ls-tree``
#: is free locally. The sha oracle is harmless once nothing free resolves a sha.
#:
#: Gated rather than refused, matching ``show`` and ``diff`` locally — a human
#: can reasonably say yes to any of these. Only credential *paths* are refused.
_GH_OPAQUE_CONTENT = (
    "/git/blobs/",      # a file addressed by sha, with no path to inspect
    "/tarball",         # the whole repository
    "/zipball",
    "/logs",            # CI output; what `gh run view --log` wraps
)


def _gh_api_returns_unreviewable_content(argv: list[str]) -> bool:
    """Does this endpoint hand back bytes nobody vouched for? See above."""
    for item in argv[1:]:
        if item.startswith("-"):
            continue
        path = "/" + item.split("?")[0].strip("/")
        if any(marker in path or path.endswith(marker.rstrip("/"))
               for marker in _GH_OPAQUE_CONTENT):
            return True
    return False

#: Flags a read may carry. An **allowlist**, for the reason the subcommands are
#: one: the first version detected dangerous spellings instead, and
#: ``gh api -XDELETE repos/owner/repo`` went through ungated — Go's ``pflag``
#: accepts an attached value, so ``-XDELETE`` is ``-X DELETE``, which matched
#: nothing and fell through to "read". That is a repository deleted with no
#: prompt, and ``-XPOST …/comments`` posting under the user's name past the one
#: gate that refuses outward posts even under ``--yes``.
#:
#: Detecting spellings means enumerating them correctly forever, against a CLI
#: whose parser we do not control: after ``-XDELETE`` comes ``-sXDELETE``
#: clustering, and then whatever pflag adds next. Allowlisting means an
#: unrecognised flag is simply gated, and the question stops being "did I think
#: of this spelling".
_GH_API_READ_FLAGS = frozenset({
    "-H", "--header", "--cache", "-i", "--include", "-q", "--jq",
    "-t", "--template", "--paginate", "--slurp", "--silent", "-s",
    "--verbose", "--hostname",
})


def _gh_api_writes(argv: list[str]) -> bool:
    """Would this ``gh api`` call change something? Defaults to yes.

    Three things decide it, and all three are in the argv — which is the whole
    reason this can be classified rather than refused:

    - an explicit ``--method``, which wins outright;
    - otherwise the presence of field flags, because gh silently switches to
      POST when parameters are added;
    - otherwise GET, which is a read.

    ``gh api graphql`` is the honest exception and stays a write. A GraphQL
    mutation lives in the *query body*, not in a flag, so no amount of argv
    inspection can tell a read from a write — and a classifier that cannot state
    its own rule is the thing this project keeps getting wrong.
    """
    words = [a for a in argv[1:] if not a.startswith("-")]
    if words and words[0].lower() == "graphql":
        return True

    if _gh_api_returns_unreviewable_content(argv):
        return True

    # The method first, in its own pass. It outranks everything else: with an
    # explicit `--method GET`, gh sends any fields as a query string, so they no
    # longer imply a write. A single pass got that wrong by returning on the
    # field before it had read the method.
    method = ""
    asked_for_a_method = False
    for index, item in enumerate(argv):
        flag, _, inline = item.partition("=")
        if flag in _GH_METHOD_FLAGS:
            asked_for_a_method = True
            method = inline or (argv[index + 1] if index + 1 < len(argv) else "")
        elif item.startswith("-X") and len(item) > 2:
            # `-XDELETE`, which pflag reads as `-X DELETE`. The field branch
            # below already knew about attached values and this one did not,
            # which is how a repository-deleting call classified as a read.
            asked_for_a_method = True
            method = item[2:].lstrip("=")

    if asked_for_a_method:
        # A method flag with nothing after it reads as "" — unknown intent, so
        # gated, rather than falling through to the flag allowlist and out as a
        # read.
        return method.strip().lower() not in _GH_READ_METHODS

    for item in argv:
        if not item.startswith("-"):
            continue
        flag = item.partition("=")[0]

        if flag in _GH_FIELD_FLAGS or (
            # The attached form, `-fkey=value`, which gh also accepts.
            item.startswith(("-f", "-F")) and len(item) > 2
        ):
            # Parameters with no method, so gh switches to POST by itself.
            return True

        if flag not in _GH_API_READ_FLAGS and not item.startswith("-X"):
            # Unrecognised. Gated, which is what makes the spelling of `-X`
            # stop mattering — this is an allowlist, so a flag nobody enumerated
            # is a flag nobody vouched for.
            return True

    return False


def _gh_pair(args) -> tuple[str, str]:
    """The ``(noun, verb)`` of a gh invocation, each "" when absent.

    Only the **leading** non-flag words, stopping at the first option. Taking
    them from wherever they sat let a flag's value fill the slot::

        ["--repo", "pr", "--template", "view", "issue", "create"]

    classified as ``pr view`` while the command was ``issue create``. Nothing
    executed, because ``gh`` parses the command before its flags and rejects
    that form — but that left the safety resting on an external CLI's argument
    parser rather than on this classifier, and the tool description actively
    teaches ``--repo``. Stopping at the first ``-`` makes the above ``("", "")``,
    which is gated, and leaves every real form working.
    """
    words: list[str] = []
    for item in args or []:
        text = str(item)
        if text.startswith("-"):
            break
        words.append(text)
        if len(words) == 2:
            break
    return (words[0] if words else ""), (words[1] if len(words) > 1 else "")


def _gh_needs_approval(args) -> bool:
    """Does this gh invocation need a human? Defaults to yes.

    One deliberate exception to "content-printing reads are gated", stated here
    rather than left as a silent inconsistency: ``gh pr diff`` prints the diff of
    the change you are being asked about. It is remote content the user already
    has in their browser, it is the *point* of reading a pull request, and gating
    it would make "review this PR" a prompt for every file. The local denylist
    was never going to reach a remote diff either way.

    ``gh run view`` is **not** in the read set, for the opposite reason — see
    ``_GH_READS``.
    """
    argv = [str(item) for item in (args or [])]
    noun, _verb = _gh_pair(argv)

    if noun == "api":
        # The one subcommand whose read/write-ness is in its flags rather than
        # its name, so it is classified separately rather than by the pair.
        return _gh_api_writes(argv)

    return _gh_pair(args) not in _GH_READS


TOOLS: dict[str, Tool] = {
    "read_file": Tool(
        name="read_file",
        description=(
            "Read a file and return its contents. Text files come back with "
            "line numbers; PDFs and Word (.docx) files are converted to text "
            "for you, so use this for those too rather than reaching for a "
            "shell command. Read a file before editing it, so the edit matches "
            "what is actually there."
        ),
        parameters=_obj(
            path={"type": "string", "description": "Path to read — relative to the project, or absolute for a file outside it"},
            from_line={
                "type": "integer",
                "description": "First line to read, 1-based. Omit to start at the top.",
                "_required": False,
            },
            to_line={
                "type": "integer",
                "description": "Last line to read, inclusive. Omit to read to the end.",
                "_required": False,
            },
        ),
        # Ungated, so this costs no prompt. What it saves is the *rendering*: a
        # model sent a list of all 298 line numbers as `from_line` and
        # `to_line`, `_window_label` interpolated both raw, and about 3,000
        # characters went to the screen and then into the digest, where it
        # pushed the run's real `edited:` line out of the trail entirely.
        # `_line_window` already refused the call — it just did so after all
        # of that. Literally the same function, so the gate and the handler
        # cannot disagree.
        reject=lambda _root, arguments: _read_reject(arguments),
    ),
    "list_files": Tool(
        name="list_files",
        description=(
            "List files under a directory, recursively. Returns paths relative "
            "to the project root."
        ),
        parameters=_obj(
            directory={"type": "string", "description": "Directory within the project"},
            pattern={
                "type": "string",
                "description": "Optional glob, e.g. '*.py'",
                "_required": False,
            },
        ),
    ),
    "grep": Tool(
        name="grep",
        description=(
            "Search file contents for a regular expression. Returns matching "
            "lines with their file and line number."
        ),
        parameters=_obj(
            pattern={"type": "string", "description": "Regular expression"},
            directory={
                "type": "string",
                "description": "Where to search; defaults to the project root",
                "_required": False,
            },
            glob={
                "type": "string",
                "description": "Limit to files matching this, e.g. '*.py'",
                "_required": False,
            },
        ),
    ),
    "write_file": Tool(
        name="write_file",
        description=(
            "Create a file, or replace one entirely. Missing parent directories "
            "are created for you, so there is no need to make them first. "
            "Prefer edit_file for a change to an existing file — a full rewrite "
            "loses anything you did not know was there. Writing an empty string "
            "over a file that is not empty is refused: use delete_file to "
            "remove a file."
        ),
        parameters=_obj(
            path={"type": "string", "description": "Path within the project"},
            content={"type": "string", "description": "The complete file contents"},
        ),
        needs_confirmation=True,
        reject=lambda root, arguments: _write_reject(root, arguments),
    ),
    "delete_file": Tool(
        name="delete_file",
        description=(
            "Delete one file. There is no undo, so use it when a file should "
            "not exist — not to clear one out, which write_file does, and not "
            "to change one, which edit_file does. It will not delete a "
            "directory."
        ),
        parameters=_obj(
            path={"type": "string", "description": "Path within the project"},
        ),
        needs_confirmation=True,
        reject=lambda root, arguments: _delete_reject(root, arguments),
    ),
    "edit_file": Tool(
        name="edit_file",
        description=(
            "Replace an exact string in a file. The old text must appear "
            "exactly once — if it appears twice or not at all the edit is "
            "refused, because a near-miss silently changing the wrong line is "
            "worse than a failure you can see. Include surrounding lines to "
            "make it unique."
        ),
        parameters=_obj(
            path={"type": "string", "description": "Path within the project"},
            old={
                "type": "string",
                "description": (
                    "Exact text to replace, as the file has it — without the "
                    "line numbers read_file puts down the left"
                ),
            },
            new={"type": "string", "description": "What to replace it with"},
        ),
        needs_confirmation=True,
        reject=lambda root, arguments: _edit_reject(root, arguments),
    ),
    "run_command": Tool(
        name="run_command",
        description=(
            "Run a shell command and return its output. It already runs in the "
            "project directory, so do not cd there first — to run in a folder "
            "below it, pass that folder as `directory` rather than chaining a "
            "cd, which costs a separate approval each time. Use it for tests, "
            "linters, installs and build steps — not for editing files, which "
            "edit_file does more safely; not for git, which the git tool does "
            "without a shell and without asking for read-only commands; and "
            "not for looking around, which list_files, read_file and grep do "
            "without asking at all. It cannot answer prompts, so pass a "
            "non-interactive flag where one exists. Commands are stopped after "
            "a time limit, so do not start anything that runs until stopped — "
            "no dev servers, watchers or REPLs."
        ),
        parameters=_obj(
            command={"type": "string", "description": "The command to run"},
            directory={
                # Genuinely optional, so `_required` is off: a model forced to
                # send it would send "." or "" and the gate would have to read
                # those as "the root", which is a second spelling of the
                # default. Absent means absent.
                "_required": False,
                "type": "string",
                "description": (
                    "Optional. A folder below the project directory to run it "
                    "in, like 'portfolio'. Leave it out to run in the project "
                    "directory itself."
                ),
            },
        ),
        needs_confirmation=True,
        # The whole call, because `directory` is part of what is being refused
        # and a refusal after the prompt is a prompt that approved nothing.
        # A lambda like its siblings, because `TOOLS` is built at import and
        # `_reject_call` is defined three thousand lines below it.
        reject=lambda root, arguments: _reject_call(root, arguments),
    ),
    "git": Tool(
        name="git",
        description=(
            "Run git in the project repository. Pass the arguments as a list, "
            "e.g. [\"log\", \"--oneline\", \"-5\"] or "
            "[\"commit\", \"-m\", \"Fix the parser\"]. Inspecting the "
            "repository — status, log, branch listings, diff --stat — runs "
            "straight away. Anything that changes it, and anything that prints "
            "file contents, is shown to the user for approval first."
        ),
        parameters=_obj(
            args={
                "type": "array",
                "items": {"type": "string"},
                "description": "Arguments to git, without the word 'git'",
            },
        ),
        needs_confirmation=True,
        gate=lambda arguments: _git_needs_approval(arguments.get("args")),
        reject=lambda _root, arguments: _git_reject(arguments.get("args")),
    ),
    "ask_user": Tool(
        name="ask_user",
        description=(
            "Ask the user one short question and get their answer back. For a "
            "decision only they can make: which of two files they meant, "
            "whether a directory you cannot reach is the right one, which of "
            "two approaches to take. Not for permission to act -- writes and "
            "commands are already shown and confirmed -- and not for anything "
            "you could find out by reading the project. Ask once, act on the "
            "answer; a run may ask twice at most."
        ),
        parameters=_obj(
            question={
                "type": "string",
                "description": "One question, in one sentence, in plain words",
            },
        ),
    ),
    "progress": Tool(
        name="progress",
        description=(
            "Mark one of the task's numbered steps finished, or say you are "
            "stuck on it. Free, and interrupts nobody -- send it in the same "
            "reply as your next tool call and it costs you no step at all. The "
            "result tells you which steps are still open, so this is also how "
            "you keep track of where you are in a long task, and it is what "
            "lets the run tell the user what landed and what did not."
        ),
        parameters=_obj(
            step={
                "type": "integer",
                "description": "Which numbered step, counting from 1",
            },
            # Both optional, because the common call is "step 3 is done" and a
            # tool that made the model spell that out every time would be
            # ignored for the reason the whole round exists: the cheapest honest
            # call has to be the shortest one.
            state={
                "type": "string",
                "enum": ["done", "blocked"],
                "description": 'Default "done"',
                "_required": False,
            },
            note={
                "type": "string",
                "description": "If blocked, what you need in one sentence",
                "_required": False,
            },
        ),
    ),
    "system_info": Tool(
        name="system_info",
        description=(
            "Report the machine this is running on: OS and version, CPU count, "
            "memory, free disk space on the project's drive, the shell "
            "run_command uses, and the terminal. Takes no arguments and asks "
            "nobody. Use it instead of guessing a shell command — one that "
            "reports this has to be approved, and the right spelling differs "
            "per platform."
        ),
        parameters=_obj(),
    ),
    "github": Tool(
        name="github",
        description=(
            "Work with GitHub through the gh CLI. Pass the arguments as a "
            "list. Defaults to the repository you are in, and works on **any** "
            "repository with --repo, so this is how you look at a repo on "
            "GitHub — do not go searching the local disk for it:\n"
            "  [\"repo\", \"view\", \"owner/name\"]\n"
            "  [\"issue\", \"list\", \"--repo\", \"owner/name\"]\n"
            "  [\"pr\", \"view\", \"12\", \"--comments\"]\n"
            "To see what somebody has, list their repositories — this is the "
            "only command that answers that:\n"
            "  [\"repo\", \"list\", \"<user>\"]\n"
            "  [\"api\", \"users/<user>/repos\"]\n"
            "If you do not know the owner of a repository you can name, find it "
            "with [\"search\", \"repos\", \"<name>\"] rather than guessing one. "
            "**search matches text, not ownership, and cannot see private "
            "repositories** — so few results, or none, is not evidence that "
            "there is nothing there, and it is never the way to list a "
            "person's work. "
            "Reading — repo view, pr view, pr list, pr diff, issue view, issue "
            "list, and search repos/prs/issues — runs straight away. Anything "
            "that creates, merges, closes or comments is shown to the user for "
            "approval first, because other people can see it.\n"
            "To read a repository's files without having it locally, use the "
            "REST API, which is also a free read:\n"
            "  [\"api\", \"repos/owner/name/readme\"]\n"
            "  [\"api\", \"repos/owner/name/contents/path/to/file\"]\n"
            "  [\"api\", \"repos/owner/name/git/trees/HEAD?recursive=1\"]\n"
            "Writing through the API — -X POST, or any -f/-F field, which makes "
            "gh POST by itself — is shown for approval. Clone only when you need "
            "many files or to run the code."
        ),
        parameters=_obj(
            args={
                "type": "array",
                "items": {"type": "string"},
                "description": "Arguments to gh, without the word 'gh'",
            },
        ),
        needs_confirmation=True,
        gate=lambda arguments: _gh_needs_approval(arguments.get("args")),
        reject=lambda _root, arguments: _gh_reject(arguments.get("args")),
    ),
}


def schemas() -> list[dict]:
    """Every tool, in the shape the API wants."""
    return [tool.schema() for tool in TOOLS.values()]


#: Chat's only tool, and the reason it is a tool at all.
#:
#: ── WHY A SENTENCE WAS NEVER GOING TO WORK ───────────────────────────────────
#: Chat has no tools, deliberately, so the only way it could say "this needs the
#: agent" was to write ``NEEDS_AGENT:`` into its own prose and hope the parser
#: caught it. ``prompts.needs_agent`` then keeps the **first non-blank line**
#: and discards the rest. Measured, on one real conversation: a forty-line task
#: arrived as
#:
#:     scaffold a Next.js 14 portfolio at C:\\Users\\nvps7\\portfolio. Do NOT
#:     read or list anything outside that directory. Create exactly these
#:     files:**
#:
#: -- ending in a colon, the file list in the 27 dropped lines, carrying ``**``
#: from the markdown. And twice the model wrote offer-shaped prose with no
#: marker at all, so ``[Handed to the agent.]`` appeared with nothing behind it.
#: Across eight transcripts: 16 offer-shaped turns, 3 of 7 offers duds.
#:
#: Six rounds of prompt rules tried to make that reliable. A tool call cannot
#: drift, cannot be cut to one line, and cannot be *described* by accident --
#: and the argument has no first-line rule, so the whole task arrives.
#:
#: ── AND WHY GIVING CHAT A TOOL IS NOT GIVING CHAT TOOLS ──────────────────────
#: ``chat._offer_agent``'s premise survives intact: *"the agent reads files
#: freely, with no prompt, and slipping that into the most casual surface you
#: have is not a thing to do silently."* This one reads nothing and writes
#: nothing. It proposes, and ``Run it? [y/N]`` and ``project_directory`` are
#: still in front of it, unchanged.
#:
#: Not in ``TOOLS``: nothing executes it, ``set(TOOLS) == set(HANDLERS)`` is
#: asserted, and ``schemas()`` is the *agent's* list -- an agent that could see
#: this would hand its own task to itself.
HANDOFF_TOOL = Tool(
    name="hand_off",
    description=(
        "Hand this task to the agent, which can read and change files in the "
        "user's project, run commands, and use git and the GitHub CLI. Use it "
        "when the user wants something *done* rather than discussed. Put the "
        "whole task in `task`, including every step and every file — the agent "
        "cannot see this conversation except as background, so a task that "
        "stops mid-thought is one it has to guess the rest of. Say nothing "
        "about handing off in your reply: the user is asked to approve it, and "
        "claiming it has started when it has not is worse than silence."
    ),
    parameters=_obj(
        task={
            "type": "string",
            "description": (
                "The complete task, in as many lines as it takes. Plain text, "
                "no markdown."
            ),
        },
    ),
)


def chat_schemas() -> list[dict]:
    """The tools a chat turn sends. One, and it only proposes work.

    A function rather than a constant list, for ``schemas()``'s reason: the
    shape of a tool on the wire is ``Tool.schema()``'s business and nowhere
    else's.
    """
    return [HANDOFF_TOOL.schema()]


def declared(name: str) -> list[str]:
    """The parameters a tool's schema offers, in declaration order.

    Read from the schema rather than from the handler's signature, because the
    schema is what the *model* was shown. A handler may take more than it
    advertises — ``read_file`` accepts ``line_range`` as an alias it does not
    declare — and an answer about what the model should have sent has to be
    about the contract it was given.
    """
    tool = TOOLS.get(name)
    if tool is None:
        return []
    properties = tool.parameters.get("properties")
    return list(properties) if isinstance(properties, dict) else []


def unknown_arguments(name: str, arguments: FromModel) -> list[str]:
    """Which of these arguments the tool neither declares nor quietly accepts.

    The aliases are excluded deliberately. ``read_file`` honours ``line_range``
    without declaring it, so reporting it as unknown would be a correction of
    something that worked — which is how a helpful note becomes noise the model
    learns to skip.
    """
    if not isinstance(arguments, dict):
        return []
    accepted = set(declared(name)) | _ALIASES.get(name, set())
    return [key for key in arguments if key not in accepted]


def describe_unknown(name: str, dropped: list[str]) -> str:
    """One line naming what was ignored and what the tool does take."""
    takes = ", ".join(declared(name)) or "nothing"
    which = ", ".join(f"`{key}`" for key in dropped)
    was = "was" if len(dropped) == 1 else "were"
    return f"{which} {was} ignored — {name} takes: {takes}"


#: Arguments a handler honours without advertising them.
#:
#: One entry, and it earns its place: the model sends ``line_range`` for
#: ``read_file`` whether or not anything says it may, so the handler coerces it
#: the way ``_argv`` strips a leading ``"git"``. Undeclared because the schema
#: should teach one spelling, not two — but accepted, because being strict about
#: it is what produced the thirteen-step loop in the first place.
_ALIASES: dict[str, set[str]] = {"read_file": {"line_range"}}


# ---------------------------------------------------------------------------
# Confinement
# ---------------------------------------------------------------------------


class Refused(Exception):
    """A path a tool will not touch. Caught as one thing by every tool."""


class OutsideProject(Refused):
    """A path resolved to somewhere outside the project root."""


class Sensitive(Refused):
    """A path names a credential file. Refused wherever it lives."""


#: Directories whose entire contents are off limits, matched on any path segment.
#:
#: ``.majordomo`` is this program's own state directory, and it is the sharpest
#: entry here: ``chats/`` holds every saved conversation, so a run able to read
#: it could read every secret anyone ever typed into one — pasted keys,
#: connection strings, whatever the user told it in confidence — without
#: tripping any of the per-file rules below, because a transcript is not named
#: like a credential. It is listed as a directory rather than a set of names so
#: that whatever is added under it later is covered on arrival.
_SECRET_DIRS = frozenset(
    {".ssh", ".aws", ".gnupg", ".azure", ".kube", ".docker", ".majordomo"}
)

#: Exact filenames that hold credentials.
_SECRET_NAMES = frozenset(
    {
        "credentials",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        ".netrc",
        ".pgpass",
        ".htpasswd",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        ".bash_history",
        "secrets.json",
        "credentials.json",
        "service-account.json",
    }
)

#: Filenames that hold credentials *only* in particular directories, mapped to
#: the parent directory names that make them sensitive (compared lowercased).
#:
#: ``hosts.yml`` is the GitHub CLI's token store — cleartext OAuth tokens, at
#: ``~/.config/gh/hosts.yml`` or ``~/AppData/Roaming/GitHub CLI/hosts.yml``. It
#: cannot go in ``_SECRET_NAMES``, because ``hosts.yml`` is also what every
#: Ansible inventory in the world is called, and refusing to read one of those
#: would be a bug with no security story behind it.
_SECRET_IN_DIRS: dict[str, frozenset[str]] = {
    "hosts.yml": frozenset({"gh", "github cli"}),
}

#: Filename patterns: .env and its variants, private keys, keystores.
_SECRET_PATTERNS = (
    re.compile(r"^\.env(\..+)?$"),
    re.compile(r"^.+\.(pem|key|p12|pfx|jks|keystore|ppk)$"),
    re.compile(r"^\.?(secrets?|credentials)\.(ya?ml|json|toml|ini)$"),
)


def _at_or_below(base: Path, target: Path) -> bool:
    """Is an *already resolved* ``target`` at or below an already resolved ``base``?

    Pure comparison, no filesystem access — which is what separates it from
    ``within``. ``resolve`` has to ask this of two bases now, and asking via
    ``within`` would re-resolve a path that was just resolved and turn an
    ``OSError`` into a silent ``False``.
    """
    return target == base or base in target.parents


def within(base: Path, target: Path) -> bool:
    """Is ``target`` at or below ``base``, after both are resolved?

    ``resolve`` checks the *directory* a tool was pointed at. It does not check
    what comes back from walking it — and two things escape that way:

    - **A model-supplied glob.** ``list_files(pattern="../*")`` and
      ``grep(glob="../*")`` are handed straight to ``rglob``, which happily
      walks upward. No symlink required.
    - **A junction or symlink inside the tree**, which ``rglob`` follows out.

    Both land on tools with ``needs_confirmation=False``, so there is no prompt,
    and ``grep`` prints matching *lines* — the contents leave the machine for a
    model provider. Every path a walk yields is checked, not just the root.
    """
    try:
        real = target.resolve()
    except OSError:
        return False
    return real == base or base in real.parents


def is_sensitive(target: Path) -> bool:
    """Does this path name something that holds a credential?

    Confinement alone is not enough once the root is a home directory, which is
    where this will usually be run from. Reads are ungated by design — asking
    before every file would make the agent useless — but a read means the
    contents go into a request to a third-party model provider. So a question
    as ordinary as "why is my API key not working?" would ship ``.env`` off the
    machine without a single prompt.

    A bad edit is recoverable with git. A leaked key is not: it is already gone
    by the time you see it, and the remedy is revocation. That asymmetry is why
    this is a flat refusal rather than a confirmation — there is no answer to
    "shall I send your private key to OpenRouter?" that should be yes.

    Once ``resolve`` is given a ``read_base``, this list stops being the second
    wall and becomes the *only* one, so it was measured against a real home
    directory rather than a project tree. That measurement is what added
    ``.git-credentials``, the GitHub CLI's ``hosts.yml``, ``.bash_history`` and
    the ``.majordomo`` tree: all four were readable, and none of them looks
    like a key to the patterns that were written with a repository in mind.
    """
    name = target.name.lower()
    if name in _SECRET_NAMES:
        return True
    if any(pattern.match(name) for pattern in _SECRET_PATTERNS):
        return True
    parts = [part.lower() for part in target.parts]
    if name in _SECRET_IN_DIRS and len(parts) >= 2:
        if parts[-2] in _SECRET_IN_DIRS[name]:
            return True
    return any(part in _SECRET_DIRS for part in parts)


def resolve(root: Path, candidate: str, *, read_base: Path | None = None) -> Path:
    """Resolve a model-supplied path, refusing anything outside ``root``.

    Resolution happens *before* the check because that is the only order that
    works: ``../../.ssh/id_rsa`` and a symlink out of the tree both look
    ordinary until resolved.

    ``read_base`` is a *second* directory the path may sit under, and
    ``None`` — the default — means the root is the only one, which is what
    every write goes on using. It exists because a task routinely names a file
    the project does not contain: *"read the resume in Downloads and build a
    portfolio in portfolio/"* had no action that could satisfy it, because the
    file tools could only read where they could write.

    Both bases are allowed rather than only the wider one, because a project
    can live outside the profile that ``read_base`` names (``D:\\code\\x``) and
    must stay fully readable.

    Only ``read_file`` passes it. The two walking tools do not: ``grep`` reads
    every candidate file it finds and prints matching lines to a model
    provider with no prompt, so pointing its base at a home directory is an
    ungated recursive read of the profile, not "read a named file". A caller
    that never passes the keyword keeps today's behaviour exactly.

    Raises:
        OutsideProject: the path escapes ``root`` — and ``read_base`` too, when
            one was given.
        Sensitive: the path names a credential file, wherever it sits. This one
            applies even *inside* the root — a project's own ``.env`` is exactly
            as leakable as one in your home directory. With ``read_base`` set it
            is the *only* wall left standing, which is why its pattern list
            covers credentials that live in a home directory rather than a
            project.
    """
    base = Path(root).resolve()
    try:
        target = (base / candidate).resolve()
    except OSError as exc:
        raise OutsideProject(f"could not resolve {candidate!r}: {exc}") from exc

    if not _at_or_below(base, target):
        if read_base is None:
            raise OutsideProject(
                f"{candidate!r} is outside the project directory ({base}). "
                f"Writes are confined to the project; reads can use an absolute path."
            )
        wider = Path(read_base).resolve()
        if not _at_or_below(wider, target):
            raise OutsideProject(
                f"{candidate!r} is outside both the project directory ({base}) "
                f"and the directory the agent may read from ({wider})"
            )
    if is_sensitive(target):
        raise Sensitive(
            f"{candidate!r} holds credentials and cannot be read or written. "
            f"If you need what is configured there, ask the user rather than "
            f"opening the file."
        )
    return target


#: The notice ``_truncate`` appends. Named so a caller can *ask* whether a result
#: was cut rather than reasoning about its length: comparing against
#: ``MAX_RESULT_CHARS`` is arithmetic about a side effect, and gets the boundary
#: wrong for a body that is exactly the limit and was never truncated.
TRUNCATION_NOTICE = f"… truncated at {MAX_RESULT_CHARS} characters."


def was_truncated(text: str) -> bool:
    """Did ``_truncate`` cut this? The fact, rather than an inference from it."""
    return TRUNCATION_NOTICE in text


def _whole_lines_kept(body: str) -> int:
    """How many whole numbered lines survived truncation.

    Asked of the returned text, not computed from ``MAX_RESULT_CHARS``, for the
    reason ``was_truncated`` already gives: comparing against the limit is
    arithmetic about a side effect and gets the boundary wrong.

    ``_truncate`` cuts at a character, so the last line in the body is usually a
    fragment, and it does not count. A caller resuming from a partial line would
    ask for text it has already seen half of, and ``edit_file`` matches on exact
    text. Zero is a real answer: one line can be longer than the whole budget.
    """
    cut = body[: body.rindex(TRUNCATION_NOTICE)]
    # One of those newlines is the one `_truncate` puts before the notice.
    return max(cut.count("\n") - 1, 0)


#: How much of one rendered argument may reach a screen line or a trail
#: subject. Nothing capped argument rendering anywhere before this —
#: ``describe_call`` shortens two arguments by hand (``write_file``'s content
#: to a length, ``edit_file``'s ``old`` to sixty characters) and everything
#: else was interpolated whole. A model sent 298 line numbers as a list, twice,
#: and ~3,000 characters landed on the screen and in the digest.
#:
#: Forty, because a real window is ``(lines 210-298)`` and anything that cannot
#: fit in forty characters is not a window.
_ARGUMENT_CHARS = 40


def _short(value) -> str:
    """One argument, rendered for a human, at a bounded length.

    Labelled when cut, the rule ``_truncate`` states: a shortened string that
    does not say so reads as the whole of a shorter thing. ``…`` rather than
    the full notice because this goes inside a parenthesis on one line.
    """
    text = str(value)
    return text if len(text) <= _ARGUMENT_CHARS else text[:_ARGUMENT_CHARS] + "…"


def _window_label(arguments: dict) -> str:
    """`` (lines 20-40)`` for a read that asked for a window, else ``""``.

    Shows what was *asked for* rather than what ``_line_window`` made of it, so
    a malformed range still reads as the model sent it. The gate line is a
    record of the request, and correcting it here would hide the one argument
    that explains why a result looks nothing like the whole file.
    """
    # Shortened after the None checks, not before: `_short` returns the string
    # "None" for a missing argument, so reading it first put that string in
    # `first`/`last` for every branch that does not use them.
    if arguments.get("from_line") is None and arguments.get("to_line") is None:
        # `line_range` is an alias the model reaches for; `_ALIASES` maps it for
        # the handler, and showing it unmapped is still truer than showing
        # nothing at all.
        spread = arguments.get("line_range")
        return f" (lines {_short(spread)})" if spread is not None else ""
    if arguments.get("to_line") is None:
        return f" (from line {_short(arguments['from_line'])})"
    if arguments.get("from_line") is None:
        return f" (to line {_short(arguments['to_line'])})"
    first = _short(arguments["from_line"])
    last = _short(arguments["to_line"])
    return f" (lines {first}-{last})"


def _truncate(text: str) -> str:
    """``text``, cut at ``MAX_RESULT_CHARS`` and told so.

    The notice names **no parameters**, and that is the fix for a measured loop
    rather than a style preference. It used to say "Narrow the request — a line
    range, a tighter pattern — to see more", which is vocabulary borrowed from
    two particular tools and wrong for most of the five callers: `list_files`
    has neither, an extracted document has no lines, and `git` had to append
    its own correction because "a line range" means nothing to a model looking
    at a diff.

    Worse, `read_file` had no line range at all. So the notice instructed the
    model to send `line_range`, nothing accepted it, the whole file came back
    identically, and the model widened the range thirteen times until the turn
    cap — on 2026-10-12, twice in one session.

    A tool that knows a narrower way in says so itself, after this, using
    ``was_truncated`` — the pattern ``git`` already established.
    """
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + f"\n{TRUNCATION_NOTICE}"


# ---------------------------------------------------------------------------
# The tools themselves. Every one returns a string, errors included.
# ---------------------------------------------------------------------------


#: Directories never worth a model's context, and never worth walking.
#:
#: The framework build caches were added after a measurement on a real project:
#: ``list_files`` on a Next.js app returned 126 lines, of which **81 lines and
#: 3,363 of 4,887 characters were ``.next/``** — 69% of everything the model was
#: shown about the project whose build it had been asked to fix.
#:
#: Only names that are unambiguously build output. ``out``, ``target`` and
#: ``coverage`` are build directories in some projects and perfectly good source
#: directories in others, and this repository is the argument: ``build`` is in
#: the list and could as easily have been real. A wrong entry here is invisible
#: — the files simply are never mentioned — which is the reason to hold the bar
#: at "unambiguous" rather than at "usually".
#:
#: Shared with ``grep``, so this narrows what a search reaches too. Intended: a
#: match inside a build cache is a match in a copy. Pointing ``directory`` *at*
#: one still lists it, by the asymmetry ``_walk`` documents below.
_NOISE = frozenset({".git", "__pycache__", ".pytest_cache", "node_modules",
                    ".venv", "venv", ".mypy_cache", "dist", "build",
                    ".next", ".nuxt", ".svelte-kit", ".turbo",
                    ".parcel-cache", ".ruff_cache", ".tox"})

#: How many files one walk looks at before it stops and says so.
#:
#: Surviving a bad entry is not enough on its own to make the walk usable. A
#: home directory holds 1,133,642 files and takes 124 seconds to cross even with
#: ``_NOISE`` pruned — a dead agent turn rather than an answer. 20,000 is
#: generous for a project (this repository is 77) and crosses in 1.4 seconds.
#:
#: This is a limit on the *walk*; ``MAX_RESULT_CHARS`` is a limit on the
#: *output*. Either can bite without the other, which is why there are two.
MAX_WALK_FILES = 20_000

#: Appended when the ceiling was reached. Named for the same reason as
#: ``TRUNCATION_NOTICE``: a caller asks whether a walk was cut short rather than
#: inferring it from the number of results.
WALK_CEILING_NOTICE = (
    f"… stopped after looking at {MAX_WALK_FILES:,} files. "
    "Narrow it to a subdirectory, or use a tighter pattern."
)

#: Appended to a successful read whose file lived outside the project root.
#: Named so a caller can ask — the same pattern ``TRUNCATION_NOTICE`` set.
OUTSIDE_PROJECT_NOTICE = "(read from outside the project directory)"


def read_was_outside(text: str) -> bool:
    """Did this read reach a file outside the project directory?

    Asked of the result, not derived from the path at digest time: the path
    is what the model supplied, not necessarily where the file resolved to,
    and re-resolving at digest time would be filesystem I/O inside a function
    documented as a pure projection, whose answer can differ from the answer
    at read time.
    """
    return OUTSIDE_PROJECT_NOTICE in text


@dataclass(frozen=True)
class Walk:
    """What a walk found, and what it could not read.

    ``skipped`` is the distinction ``memory.read_all_detailed`` draws and this
    module did not: one unreadable entry out of a million is a different event
    from a failed walk, and reporting neither is how a listing came back short
    with nothing to say for itself.
    """

    files: list[Path]
    skipped: int = 0
    stopped_early: bool = False

    def notes(self) -> list[str]:
        """The lines a tool appends after its own output.

        Appended *after* ``_truncate`` by every caller, so a long result cannot
        swallow the one part of the answer that explains itself.
        """
        notes = []
        if self.skipped == 1:
            notes.append("(1 entry could not be read)")
        elif self.skipped:
            notes.append(f"({self.skipped} entries could not be read)")
        if self.stopped_early:
            notes.append(WALK_CEILING_NOTICE)
        return notes


def _walk(
    base: Path, target: Path, pattern: str = "", ceiling: int = 0
) -> Walk:
    """Every file at or below ``target`` matching ``pattern``, confined to ``base``.

    Replaces ``sorted(target.rglob(...))``, which had three faults.

    - **``sorted`` materialises the generator**, so one unreadable entry
      anywhere below ``target`` raised out of the entire listing. A home
      directory has a stale npm cache in it somewhere, which is why the
      cheapest, ungated tool in the set was unusable there. Note that a ``try``
      around the loop *body* cannot fix this: the raise comes from the iterator.
    - **``rglob`` cannot prune**, so ``_NOISE`` was applied to paths it had
      *already* yielded and the walk descended through ``node_modules`` in full.
      The set's own comment said "never worth walking" and nothing acted on it.
    - **Nothing bounded it.**

    ``os.walk``'s ``onerror`` is the seam for the first: a callback turns a fatal
    raise into a count. Leaving it at the default swallows the error silently,
    which is the other wrong answer.

    One walk, both callers. ``list_files`` and ``grep`` had already drifted —
    only one of them guarded ``is_dir`` — and a rule applied to one sibling and
    not the other is how every path defect in this module started.

    Confinement is unchanged and still checked per yield: ``within`` resolves
    each path and fails closed, ``is_sensitive`` reads its name. Two differences
    worth knowing:

    - ``os.walk`` does not follow directory symlinks where ``rglob`` did, so one
      route out of the tree closes. The cost is that a symlinked subdirectory
      *inside* the project is no longer listed.
    - Pruning replaces the old ``_worth_reading`` filter, so pointing this
      deliberately *at* ``node_modules/foo`` now lists it instead of returning
      nothing. Asking for a directory by name is a different act from walking
      into it, and only the second is noise.

    ``ceiling`` lowers ``MAX_WALK_FILES`` for one call, and exists for
    ``project_map``, which runs *before the first model call* and would
    otherwise inherit a bound chosen for a tool the model asks for. The default
    of ``0`` means "the module's", so both tools are untouched. See
    ``_MAP_WALK_CEILING`` for why a caller would want a smaller one.
    """
    pattern = (pattern or "*").strip() or "*"
    # `Path.match` anchors from the right, which is exactly the `**/` that
    # `rglob` prepends — so the recursion is already implied, and leaving a
    # literal `**/` on would make `**/*.py` miss files at the top level.
    while pattern.startswith("**/"):
        pattern = pattern[3:]

    skipped = 0

    def note_failure(_exc: OSError) -> None:
        nonlocal skipped
        skipped += 1

    found: list[Path] = []
    seen = 0
    stopped_early = False
    most = ceiling or MAX_WALK_FILES
    for directory, subdirectories, names in os.walk(target, onerror=note_failure):
        # In place, and before descending.
        subdirectories[:] = [d for d in subdirectories if d not in _NOISE]
        here = Path(directory)
        for name in names:
            seen += 1
            if seen > most:
                stopped_early = True
                break
            path = here / name
            # Cheapest first: both of these are string work, and they discard
            # most candidates before anything touches the filesystem.
            if not path.match(pattern) or is_sensitive(path):
                continue
            # `within` resolves, which walks every component of the path — 20,000
            # of those is twelve seconds. It is only ever *needed* for a link:
            # `base` is resolved, `os.walk` does not follow directory symlinks,
            # so anything else `names` holds is beneath `base` by construction.
            # One `lstat` replaces the resolve in the common case.
            if path.is_symlink():
                # A link points wherever it likes, including out of the tree,
                # at a directory, or at nothing at all. All three are checked
                # here and nowhere else.
                if not path.is_file() or not within(base, path):
                    continue
            found.append(path)
        if stopped_early:
            break

    return Walk(files=sorted(found), skipped=skipped, stopped_early=stopped_early)


def _relative(base: Path, path: Path) -> str:
    """``path`` as the model should see it: relative to the project, forward slashes.

    ``base`` is resolved and ``os.walk`` does not leave the tree, so every path
    ``_walk`` yields is literally beneath ``base`` and this cannot raise — the
    ``ValueError`` that the old ``rglob`` version was exposed to is gone with the
    walk rather than caught.

    Deliberately the *unresolved* path. Resolving first would report a symlink
    under its target's name, which is not the name the model asked about.
    """
    return str(path.relative_to(base)).replace("\\", "/")


#: The arguments that name a path inside the project.
#:
#: From the schemas rather than guessed: ``path`` for read/write/edit, and
#: ``directory`` for list/grep.
_PATH_ARGUMENTS = ("path", "directory")



#: How much of the briefing a project map may take.
#:
#: Derived the way ``chat.AGENT_BRIEFING_CHARS`` is, and the two are the only
#: things in the seed that are sized rather than given. Measured whole, label
#: included: this repository is 2,012 characters and the Next.js app that
#: prompted the change is 1,550 once ``.next`` is pruned.
#:
#: 2,500 rather than the 2,100 that would just admit both, and the headroom is
#: the point: one file over the budget does not shorten the map, it **changes
#: which map you get**, from every file to the top level. That cliff is
#: invisible from outside, so the constant sits clear of where the measured
#: projects are rather than exactly at it. Above this there is nothing to buy,
#: because the fallback is strictly better than a slice of a recursive listing.
#:
#: ~2,500 characters is roughly 600 tokens. ``agent.run`` re-sends the seed on
#: every one of up to ``MAX_TURNS`` calls and ``compact`` can never fold it, so
#: this is ~15k tokens across a full run — under half of what the conversation
#: briefing already spends, and bought against the model calls it saves.
#:
#: The budget governs the **whole returned string** on both branches, label and
#: all. Measuring only the listing is how the two branches first disagreed:
#: this repository was accepted at 2,012 characters against a 2,000 budget.
PROJECT_MAP_CHARS = 2_500

#: How many files the map's own walk looks at before giving up on completeness.
#:
#: Not ``MAX_WALK_FILES``. That is 20,000, chosen for a tool the model asks for,
#: and its own comment measures a home directory at **124 seconds** even with
#: ``_NOISE`` pruned. This walk runs before the first model call, on a directory
#: that is routinely ``C:\Users\<name>`` because that is what pressing Enter at
#: the prompt gives you, so inheriting that bound would mean a two-minute freeze
#: before the agent said anything.
#:
#: 500 because the budget above cannot show more than about 250 paths at any
#: plausible path length, so a project with more files than this is going to get
#: the top level regardless. Double that, so the "it fits whole" decision is
#: never taken on a walk that stopped early.
_MAP_WALK_CEILING = 500

#: The two labels, and the difference between them is the point.
#:
#: A listing has to say which of the two things it is, because a *silently*
#: partial one is how a model becomes confidently wrong: capped at any size
#: worth re-sending, a recursive alphabetical listing of a monorepo is fifty
#: lines of ``apps/admin/...``, and the cheapest reading of that is "this
#: project is the admin app" with nothing in the seed to disagree.
#:
#: So there is no partial recursive state at all. Either every file, or the top
#: level, each labelled for what it is.
_MAP_EVERYTHING = "Every file in the project:"
_MAP_TOP_LEVEL = "The project's top level, and only that:"

#: Appended when even the top level did not fit. Named like
#: ``WALK_CEILING_NOTICE``, and counting entries rather than characters because
#: ``TRUNCATION_NOTICE`` states ``MAX_RESULT_CHARS`` and would be a false
#: sentence at this budget.
MAP_ELIDED_NOTICE = "… and {more:,} more here. list_files will show them."


def project_map(root: Path, budget: int = PROJECT_MAP_CHARS) -> str:
    """The project's files, for the agent's briefing. "" when they cannot be read.

    ── WHAT THIS IS FOR ─────────────────────────────────────────────────────
    The agent used to be told the project *path* and nothing about its contents,
    so its first move had to be a discovery call — and measured, it spent those
    calls on the shell: ``ls .``, then ``ls -la``, then ``dir /s /a``. Each one
    is a model call against the step budget **and** an approval prompt, because
    ``run_command`` is gated unconditionally and ``ls`` is indistinguishable
    from ``rm -rf`` to ``Tool.requires_approval``.

    Four things already told the model not to do that: ``run_command``'s own
    description, ``agent.BROWSING_NOTE``, the README, and a test's docstring.
    They fail for one structural reason, and it is not that they are too gentle
    — it is *where* they are. A tool description is read once the model has
    already chosen that tool; the note arrives after the approvals are spent;
    the README is never read at all. This is in the first message, before
    anything has been decided, and it answers the question instead of
    forbidding the wrong way to ask it.

    ── WHY THERE IS NO TRUNCATED RECURSIVE LISTING ──────────────────────────
    See ``_MAP_EVERYTHING``. Complete, or the top level, never a slice.

    ── WHAT IT OWES ITS CALLER ──────────────────────────────────────────────
    **Never an ``ERROR:``.** Every other string in this module is a tool result,
    where an error is the answer. This one is part of a prompt, so a failure has
    to read as absence: an unreadable or vanished root yields ``""`` and
    ``agent.run`` omits the section. ``Tool.unusable`` has the house style for a
    validator that must not raise; this is the same rule one layer up.

    **Nothing that can forge the fence.** It sits immediately before
    ``BACKGROUND_OPEN`` in the same message, so a file named
    ``<<<END EARLIER CONVERSATION>>>.md`` — legal on POSIX — would close a fence
    it is not inside, or open one. ``markers.defang_background`` is shared with
    ``chat.agent_briefing`` for this. A path containing a newline is dropped
    outright rather than defanged: there is nothing to preserve in it and it
    would break the one-path-per-line shape everything below assumes.

    **The same exclusions as the tool.** ``is_sensitive`` is applied on both
    paths, because the top-level branch does its own ``scandir`` and would
    otherwise *name* ``.env`` in the prompt — the one place in this module
    where listing a path and reading it are equally bad.
    """
    try:
        base = Path(root).resolve()
        if not base.is_dir():
            return ""
    except OSError:
        return ""

    whole = _map_everything(base, budget)
    return whole or _map_top_level(base, budget)


def _map_everything(base: Path, budget: int) -> str:
    """The recursive listing, or "" if it is incomplete or too big to send.

    ``skipped`` disqualifies it as surely as ``stopped_early`` does, and that
    is the finding this function was written with and missed. A directory the
    process cannot enumerate is counted there and dropped — and because
    ``_walk`` collects files only, the directory itself never appears either.
    Measured on a project of four files with one denied subdirectory: two
    files listed, no mention of the subdirectory, under a label that asserts
    completeness. Which is precisely what ``_MAP_EVERYTHING`` argues against,
    and what ``Walk.notes`` already exists to prevent for the tools.

    It does not become a *note* here, though, and that is deliberate: this
    is the branch that could not see inside the directory, so it is the wrong
    one to report from. Declining sends it to ``_map_top_level``, whose own
    ``scandir`` names the unreadable directory correctly and needs no caveat.
    It matters most where the root is a home directory, which is full of
    directories a user process may not enumerate.
    """
    try:
        walk = _walk(base, base, ceiling=_MAP_WALK_CEILING)
    except OSError:
        return ""
    if walk.stopped_early or walk.skipped:
        return ""
    # Defanged per path rather than over the whole string at the end, so what
    # is measured against the budget below is the text that is returned.
    paths = [
        markers.defang_background(path)
        for path in (_relative(base, p) for p in walk.files)
        if "\n" not in path
    ]
    if not paths:
        # An empty project is not a failure, but it is also not worth a section
        # of the prompt. The top-level branch will say the same thing shorter.
        return ""
    listing = f"{_MAP_EVERYTHING}\n" + "\n".join(paths)
    # The label counts against the budget. See `PROJECT_MAP_CHARS`.
    if len(listing) > budget:
        return ""
    return listing


def _map_top_level(base: Path, budget: int) -> str:
    """One level, directories marked. The fallback that is always complete."""
    entries = []
    try:
        with os.scandir(base) as scan:
            for entry in scan:
                if entry.name in _NOISE or "\n" in entry.name:
                    continue
                try:
                    is_directory = entry.is_dir()
                except OSError:
                    # Counted nowhere, unlike `_walk`'s `skipped`. This is a
                    # prompt, and "3 entries could not be read" is a sentence
                    # about this program rather than about the project.
                    continue
                if is_sensitive(base / entry.name):
                    continue
                # Defanged here, so the budget below measures what is sent.
                name = markers.defang_background(entry.name)
                entries.append(f"{name}/" if is_directory else name)
    except OSError:
        return ""
    if not entries:
        return ""

    # The notice is *reserved* before an entry is accepted, not appended after
    # the loop. Appending it after is how this branch returned 2,529 characters
    # against a 2,500 budget — the same defect `PROJECT_MAP_CHARS` records on
    # the other branch, one round later and one branch over. The reservation
    # shrinks as entries drop, because the count inside the notice does.
    #
    # A budget too small for one entry plus its notice therefore yields "",
    # and the section is omitted. That is the right answer: `list_files` is
    # still there, and a listing of one arbitrary entry is not orientation.
    ordered = sorted(entries)
    kept: list[str] = []
    spent = len(_MAP_TOP_LEVEL)
    for index, name in enumerate(ordered):
        left_out = len(ordered) - index - 1
        reserved = (
            len(MAP_ELIDED_NOTICE.format(more=left_out)) + 1 if left_out else 0
        )
        if spent + len(name) + 1 + reserved > budget:
            break
        kept.append(name)
        spent += len(name) + 1
    if not kept:
        return ""
    if len(kept) < len(ordered):
        kept.append(MAP_ELIDED_NOTICE.format(more=len(ordered) - len(kept)))
    return _MAP_TOP_LEVEL + "\n" + "\n".join(kept)

def canonical_paths(root: Path, arguments: dict) -> dict:
    """The model's path arguments in the form the tools report back.

    ── WHY THE ARGUMENT AND NOT THE FIVE RENDERINGS OF IT ───────────────────
    A real run produced the gate line::

        write C:\\Users\\nvps7\\escalation-timer\\src/lib/escalation.ts (3437 chars)

    which majordomo did not build: ``describe_call`` prints ``arguments["path"]``
    verbatim and ``write_file`` echoes the same string back. Both were the
    model's, which had glued the absolute root it was told in the seed
    (backslashes) onto a relative path it wrote itself (forward slashes).

    Nothing was broken — ``resolve`` does ``base / candidate`` and an absolute
    right-hand side replaces the base — but ``list_files`` and ``grep`` already
    promise *"relative to the project, forward slashes"* through ``_relative``,
    while the write tools echoed whatever they were handed. One transcript, two
    conventions, and the model feeds those strings straight back as arguments.

    Fixing it at each rendering was the obvious move and the wrong one: the gate
    renders through ``confirm(call.name, call.arguments)``, typed
    ``Callable[[str, dict], bool]``, which has no root to give ``describe_call``
    — so threading one through means widening that protocol across ``agent.run``,
    ``cli.terminal``, ``chat.Terminal`` and some sixteen test lambdas, all for a
    display concern. Canonicalising the argument once instead means the gate
    line, the handler's receipt, the stored ``Step`` and the transcript agree,
    with no signature changed anywhere.

    **Only absolute paths, and only inside the root.** A relative argument is
    already the form we want and is left exactly alone, which keeps
    ``_relative``'s deliberate choice of the *unresolved* path — a symlink must
    not be renamed to its target. A path that escapes the root is left raw so
    ``resolve`` refuses it quoting what was actually asked for, which is the one
    message where the literal string is the point.
    """
    base = Path(root).resolve()
    canonical = dict(arguments)
    for name in _PATH_ARGUMENTS:
        value = canonical.get(name)
        if not isinstance(value, str) or not value:
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            continue
        try:
            target = candidate.resolve()
        except OSError:
            continue
        if target != base and base not in target.parents:
            continue
        canonical[name] = str(target.relative_to(base)).replace("\\", "/")
    return canonical


#: Formats recognised by their first bytes, mapped to what to call them.
#:
#: Named rather than lumped together as "binary", because the remedy differs and
#: the model acts on what it is told. "report.pdf is a PDF" leads somewhere;
#: "report.pdf is not text" invites a second attempt at the same file.
_MAGIC = (
    (b"%PDF-", "a PDF"),
    (b"PK\x03\x04", "a zip-based file (.docx, .xlsx, .pptx and .zip all look like this)"),
    (b"\xd0\xcf\x11\xe0", "an old Office file (.doc/.xls/.ppt)"),
    (b"\x89PNG", "a PNG image"),
    (b"\xff\xd8\xff", "a JPEG image"),
    (b"GIF8", "a GIF image"),
    (b"\x7fELF", "a compiled binary"),
    (b"\x1f\x8b", "a gzip archive"),
    (b"SQLite format 3", "a SQLite database"),
)

#: Magic that is also ordinary text, so it needs corroboration before it means
#: anything. ``MZ`` is a DOS executable header *and* two printable letters — a
#: note opening "MZ is the prefix used by PE binaries" was refused by name, and
#: the refusal tells the model not to retry, so it could not recover. The other
#: printable signatures here are long enough to be unambiguous on their own.
_AMBIGUOUS_MAGIC = ((b"MZ", "a Windows executable"),)

#: How much of a file to inspect. A text file's first kilobytes settle it, and
#: reading the whole of a 400MB binary to decide it is binary is absurd.
_SNIFF_BYTES = 4096


def _decode(raw: bytes) -> str:
    """Bytes to text, honouring a byte-order mark.

    ``describe_binary`` already decides UTF-16 is text rather than binary, so
    reading it back as UTF-8 produced a line of characters separated by spaces —
    technically not a refusal, practically still garbage. Windows tools write
    UTF-16 with a BOM often enough to be worth the four lines.
    """
    boms = (
        (b"\xff\xfe", "utf-16"),
        (b"\xfe\xff", "utf-16"),
        (b"\xef\xbb\xbf", "utf-8-sig"),
    )
    for bom, encoding in boms:
        if raw.startswith(bom):
            try:
                return raw.decode(encoding)
            except (UnicodeDecodeError, ValueError):
                break
    return raw.decode("utf-8", errors="replace")


def describe_binary(path: Path, head: bytes | None = None) -> str:
    """What kind of non-text file this is, or ``""`` if it reads as text.

    The reason this exists: ``read_text(errors="replace")`` does not fail on a
    PDF. It returns the bytes as replacement characters, the model summarises
    the noise, and you get a confident answer about a document nobody read. A
    tool that cannot do something must say so — silently returning garbage is
    the worst of the three options.

    ``head`` lets a caller that has already read the file hand the bytes over
    rather than have them read a second time.
    """
    if head is None:
        try:
            with open(path, "rb") as handle:
                head = handle.read(_SNIFF_BYTES)
        except OSError:
            return ""

    for magic, description in _MAGIC:
        if head.startswith(magic):
            return description

    # Only believed when something else in the head is non-text.
    has_nul = b"\x00" in head
    for magic, description in _AMBIGUOUS_MAGIC:
        if head.startswith(magic) and has_nul:
            return description

    # A NUL byte is the classic tell, and the one that catches formats not
    # listed above. UTF-16 text trips it too — but only a byte-order mark
    # settles that, because `decode("utf-16")` succeeds on almost any
    # even-length byte string and happily called a binary blob text.
    utf16_bom = (b"\xff\xfe", b"\xfe\xff")
    if b"\x00" in head and not head.startswith(utf16_bom):
        return "a binary file"
    return ""


def _line_window(
    from_line: FromModel, to_line: FromModel, line_range: FromModel
) -> tuple[int, int] | str:
    """The 1-based inclusive window to read, or an ERROR string.

    ``(1, 0)`` means "no window given" — read the whole file.

    ``line_range`` is accepted as an alias for the pair, because **the model
    sends it**. Measured on 2026-10-12: asked for part of a 237-line file it
    sent ``line_range=[220, 280]`` thirteen times, widening the range each time,
    because the argument was being swallowed and the whole file kept coming
    back. That is the same reasoning ``_argv`` gives for stripping a leading
    literal ``"git"`` — a model will send it about half the time, and the
    alternative is an error the user has to read. A two-element list of numbers
    has exactly one sensible reading, which is the test that docstring sets for
    when coercion is allowed.
    """
    if line_range is not None and (from_line is None and to_line is None):
        if not isinstance(line_range, (list, tuple)) or len(line_range) != 2:
            return (
                "ERROR: `line_range` must be two numbers, [first, last] — or "
                "send `from_line` and `to_line` instead"
            )
        from_line, to_line = line_range

    window = []
    for label, value, default in (
        ("from_line", from_line, 1),
        ("to_line", to_line, 0),
    ):
        if value is None:
            window.append(default)
            continue
        # A model sends "220" as often as 220, and a numeric string has one
        # reading. Anything else is named rather than guessed at.
        try:
            window.append(int(value))
        except (TypeError, ValueError):
            return (
                f"ERROR: `{label}` must be a line number, not "
                f"{type(value).__name__}"
            )

    first, last = window
    if first < 1:
        return "ERROR: `from_line` starts at 1, not 0"
    if last and last < first:
        return f"ERROR: `to_line` ({last}) is before `from_line` ({first})"
    return first, last


def _no_such(kind: str, given: str, target: Path) -> str:
    """"ERROR: no file at x", plus where the tool actually looked.

    Five handlers reported a miss by echoing the model's own string back —
    ``no directory at src/lib`` — which cannot distinguish a wrong relative
    path from a wrong project root. ``resolve`` already names the root when it
    refuses a path for being outside the project, and ``_check_toplevel`` names
    both the absolute path and the root, so these five were the inconsistency
    rather than a policy waiting to be invented. One helper so they cannot
    drift, which is the reason ``_format_result`` gives for existing at all.

    The sentence about relative paths is not decoration. ``canonical_paths``
    records a measured failure on this very surface — the model "had glued the
    absolute root it was told in the seed (backslashes) onto a relative path it
    wrote itself (forward slashes)" — so putting five more absolute paths into
    results without steering back would lean on a known fault.
    """
    return (
        f"ERROR: no {kind} at {given} — resolved to {target}. "
        f"Relative paths are resolved from the project directory."
    )


def _read_reject(arguments: dict) -> str:
    """Why this ``read_file`` call cannot run, or "".

    Nothing of its own: ``_line_window`` has refused a list since the day it
    was written, and this only moves the moment of refusal in front of
    ``describe_call``. That ordering is the whole value — see the comment on
    the registration. Ignores the root, like ``_git_reject`` and ``_gh_reject``.
    """
    window = _line_window(
        arguments.get("from_line"),
        arguments.get("to_line"),
        arguments.get("line_range"),
    )
    return window if isinstance(window, str) else ""


def _read_file_in(
    root: Path,
    path: str,
    from_line: FromModel,
    to_line: FromModel,
    line_range: FromModel,
    read_base: Path | None,
) -> str:
    """The body of ``read_file``, with the read base as an ordinary argument.

    Private and positional, so that the two spellings of this tool — the bare
    ``read_file`` and the one ``reader`` closes over a base — cannot disagree
    about what is refused. The same arrangement ``run_command`` and
    ``command_runner`` share through ``_command_in``.
    """
    window = _line_window(from_line, to_line, line_range)
    if isinstance(window, str):
        return window
    first, last = window

    try:
        target = resolve(root, path, read_base=read_base)
    except Refused as exc:
        return f"ERROR: {exc}"
    # True when the file resolved outside the project root but within the read
    # base. `read_base is None` means confined: an outside file would have
    # raised `OutsideProject` above, so it can never be True in that case.
    outside = read_base is not None and not _at_or_below(Path(root).resolve(), target)
    if not target.is_file():
        return _no_such("file", path, target)

    # Extraction is tried before the refusal, so a PDF reads as text where the
    # extra is installed and refuses clearly where it is not. Each failure names
    # itself — the extra, an encrypted file and a scan need different answers,
    # and "cannot read it" for all three sends the model in circles.
    from majordomo import documents

    if documents.can_extract(target):
        if last or first > 1:
            # Extracted text has no line numbers to range over — `extract`
            # returns prose, not a numbered body. Saying so beats quietly
            # ignoring the window and handing back something that looks like
            # the slice that was asked for.
            return (
                f"ERROR: {path} is a document, so it has no line numbers to "
                f"range over. Read it whole, or use grep to find a passage."
            )
        try:
            body = _truncate(documents.extract(target)) or "(no text)"
            if outside:
                body += f"\n{OUTSIDE_PROJECT_NOTICE}"
            return body
        except documents.ExtractionError as exc:
            return f"ERROR: {exc}"

    kind = describe_binary(target)
    if kind:
        return (
            f"ERROR: {path} is {kind}, not text — I cannot read it. Do not try "
            f"again with a different tool; tell the user what the file is."
        )

    try:
        text = _decode(target.read_bytes())
    except OSError as exc:
        return f"ERROR: could not read {path}: {exc}"

    lines = text.splitlines()
    if not lines:
        return f"(empty file)\n{OUTSIDE_PROJECT_NOTICE}" if outside else "(empty file)"

    # Numbered from the real position in the file, never from 1 — a slice whose
    # numbers restart is worse than no numbers, because `edit_file` matches on
    # exact text and a model reasoning about "line 12" of a window would be
    # talking about a different line to everyone else.
    end = min(last, len(lines)) if last else len(lines)
    window_lines = lines[first - 1 : end]
    numbered = "\n".join(
        f"{n:>5}  {line}" for n, line in enumerate(window_lines, first)
    )

    if not window_lines:
        # Past the end rather than empty. Stated, because the loop this whole
        # parameter exists to stop was the model widening a range and getting
        # the same thing back with nothing saying why.
        return f"(no lines {first}-{last or 'end'} — the file ends at {len(lines)})"

    out = _truncate(numbered) or "(empty file)"
    if was_truncated(out):
        # The hint `_truncate` used to give generically, now given by the tool
        # that can actually honour it — and naming parameters that exist, which
        # is the whole of the 2026-10-12 defect.
        #
        # Naming the *window that came back* is the rest of that fix, and it was
        # missing until 2026-10-27. Saying only how long the file is leaves the
        # model to work out where it got to from a body cut mid-line: one
        # measured run read a 256-line file six times to see 256 lines. The
        # suffix below says it for a ranged read, and was gated off for exactly
        # the read that needs it most — the first one.
        kept = _whole_lines_kept(out)
        if kept:
            out += (
                f"\n(lines {first}-{first + kept - 1} of {len(lines)} — the "
                f"rest was cut. Read on with from_line={first + kept}.)"
            )
        else:
            # No whole line fitted, so there is no offset to resume from that
            # would make progress. Naming the tool that can help, rather than
            # inviting a retry that cannot.
            out += (
                f"\n(line {first} of {len(lines)} is longer than one result can "
                f"hold. Use grep to find what you need inside it.)"
            )
    elif last or first > 1:
        # Which slice this actually is, appended after `_truncate` so a long
        # slice cannot swallow the part that says what it is — the ordering
        # `list_files` uses for its walk notice.
        out += f"\n(lines {first}-{end} of {len(lines)})"
    # Appended last — after `_truncate` and after the window note — so the cap
    # cannot eat it and nothing sandwiches it between lines it doesn't belong to.
    if outside:
        out += f"\n{OUTSIDE_PROJECT_NOTICE}"
    return out


def read_file(
    root: Path,
    path: str = "",
    from_line: FromModel = None,
    to_line: FromModel = None,
    line_range: FromModel = None,
    **_ignored,
) -> str:
    """Read a file, confined to ``root``. The spelling in ``HANDLERS``.

    No read base, so this is exactly what it has always been — which is what
    keeps the dozens of tests that call ``tools.read_file(project, …)``
    directly, and ``chat.read_into``, asserting the thing they were written to
    assert rather than silently gaining a wider reach.
    """
    return _read_file_in(root, path, from_line, to_line, line_range, None)


def reader(read_base: Path | None) -> Callable[..., str]:
    """``read_file`` with a second directory it may read from. For ``agent.run``.

    A closure rather than a parameter, and here that is not tidiness but the
    guard itself. Handlers are called ``handler(project, **call.arguments)``
    and the arguments are the *model's*, unfiltered against the schema — every
    handler ends in ``**_ignored``, and an unknown argument is merely named
    afterwards. So a ``read_base`` parameter would be one the model could set:
    ``read_file(path="…", read_base="C:/")`` would widen its own base to the
    whole disk. It is captured, and it is not named in the signature below
    either.

    ``None`` is a real and ordinary value here — it means confined, which is
    what an unconfigured read base resolves to — so this factory is safe to
    wire before the policy that fills it in exists.

    The same separation ``command_runner`` keeps: ``agent`` resolves the config
    and hands this module a plain ``Path``, so ``tools`` still knows nothing
    about ``Config``.
    """

    def read(
        root: Path,
        path: str = "",
        from_line: FromModel = None,
        to_line: FromModel = None,
        line_range: FromModel = None,
        **_ignored,
    ) -> str:
        # The same body as the bare `read_file`, so the two spellings of this
        # tool cannot disagree about what is refused.
        return _read_file_in(root, path, from_line, to_line, line_range, read_base)

    return read


def list_files(root: Path, directory: str = ".", pattern: str = "", **_ignored) -> str:
    try:
        target = resolve(root, directory or ".")
    except Refused as exc:
        return f"ERROR: {exc}"
    if not target.is_dir():
        return _no_such("directory", directory or ".", target)

    base = Path(root).resolve()
    walk = _walk(base, target, pattern)

    found = [_relative(base, path) for path in walk.files]
    body = _truncate("\n".join(found)) if found else "(nothing matched)"
    if was_truncated(body):
        # Its own way in, now that `_truncate` names no parameters. "A line
        # range" was never one of them for a listing.
        body += (
            "\n(Narrow it with `pattern`, e.g. '*.py', or point `directory` "
            "at a subdirectory.)"
        )
    # After `_truncate`, so a long listing cannot swallow the part that says the
    # listing is incomplete.
    return "\n".join([body, *walk.notes()])


def grep(
    root: Path, pattern: str = "", directory: str = ".", glob: str = "", **_ignored
) -> str:
    # An empty pattern is a valid regex that matches every line in every file,
    # so it answered "search for nothing" with the whole project, one line at a
    # time. The refusal names the tool that answers the question the model was
    # probably asking -- `_refuse_listing`'s shape, for the same reason: there
    # is somewhere strictly better to go, so say where.
    if not as_text(pattern).strip():
        return (
            "ERROR: no pattern given — grep needs something to search for. To "
            "see what is there rather than search it, use list_files."
        )
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"ERROR: bad regular expression: {exc}"
    try:
        target = resolve(root, directory or ".")
    except Refused as exc:
        return f"ERROR: {exc}"
    # The sibling guard `list_files` had and this did not. Without it a file
    # passed as `directory` walked nothing and reported "(no matches)", which
    # reads as "your pattern is wrong" rather than "that is not a directory".
    if not target.is_dir():
        return _no_such("directory", directory or ".", target)

    base = Path(root).resolve()
    # grep prints matching *lines*, so confining the directory is not enough on
    # its own: a "../*" glob, or a symlink pointing out, would print a file's
    # contents one line at a time from outside the project. `_walk` checks every
    # path it yields.
    walk = _walk(base, target, glob)

    hits: list[str] = []
    for path in walk.files:
        # Same reason as read_file, one step worse: grep prints matching
        # *lines*, so a binary file contributes mangled bytes that look like
        # findings.
        # Read once. `describe_binary` opened every candidate and then the
        # search opened it again — and the search used a bare UTF-8 decode, so
        # the BOM-marked UTF-16 files the sniff deliberately let through came
        # back as garbage matches.
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if describe_binary(path, head=raw[:_SNIFF_BYTES]):
            continue
        lines = _decode(raw).splitlines()
        rel = _relative(base, path)
        for number, line in enumerate(lines, 1):
            if regex.search(line):
                hits.append(f"{rel}:{number}: {line.strip()[:200]}")

    body = _truncate("\n".join(hits)) if hits else "(no matches)"
    if was_truncated(body):
        body += "\n(Narrow it with a tighter pattern, or `glob` to fewer files.)"
    return "\n".join([body, *walk.notes()])


#: The type of a tool argument as it actually arrives.
#:
#: These handlers are called `HANDLERS[name](project, **call.arguments)` and
#: `call.arguments` is JSON a *model* produced — so a parameter the schema
#: declares as a string can turn up as a list, a number or a dict. That is why
#: the `isinstance` guards below exist, and why `agent._run_one` wraps the call
#: in `except TypeError`.
#:
#: Annotating them `str` made those guards unreachable *on paper* while staying
#: reachable in fact, which is the worst of both: a checker flags the guard, and
#: a reader trusts a signature that cannot be enforced. `FromModel` says where
#: the value came from, and the guard is the thing that makes it a `str`.
FromModel = Any


def _write_reject(root: Path, arguments: dict) -> str:
    """Why this ``write_file`` call cannot run, or "".

    Before the gate, for the reason ``Tool.unusable`` and ``_git_reject`` both
    set out: a prompt that cannot lead anywhere spends the one thing the gate
    depends on, and approving a write that is then refused *misrepresents what
    the tool will do*. The three argv tools got this; the three file tools did
    not, and a measured run asked the user to approve the same impossible
    ``edit_file`` eight times.

    Called by the handler too, so the two cannot disagree about what is
    refusable — the only thing that makes skipping a prompt safe, and what
    ``test_the_gate_and_the_handler_agree_on_every_refusal`` enforces.

    A pure function of ``(root, arguments)``. It reads the filesystem, which
    ``_refuse_missing_directory`` already establishes is allowed here; what is
    not allowed is shelling out, which is why ``_refuse_foreign_repo`` stays
    after the gate.
    """
    content = arguments.get("content", "")
    if not isinstance(content, str):
        # Say what was wrong rather than coercing. A list of lines is ambiguous
        # about its line endings and trailing newline, and quietly guessing
        # produces a file that looks right and diffs wrong.
        return (
            f"ERROR: `content` must be a string, not "
            f"{type(content).__name__} — send the whole file as one string"
        )
    path = arguments.get("path", "")
    try:
        target = resolve(root, path)
    except Refused as exc:
        return f"ERROR: {exc}"
    if not content:
        try:
            occupied = target.is_file() and target.stat().st_size > 0
        except OSError:
            occupied = False
        if occupied:
            # The measured case this exists for. `edit_file` has guarded its own
            # empty argument for as long as it has existed — "`old` is empty
            # — use write_file to create a file" — and this one did not, so
            # the only check on `content` was its type. Zero bytes over a real
            # file is almost always an attempted delete, and now there is a tool
            # that does that honestly.
            return (
                f"ERROR: refusing to write 0 characters over {path}, which is "
                f"not empty. To remove the file use delete_file. To genuinely "
                f"blank it, say so to the user and let them decide."
            )
        if not target.exists() and _looks_like_a_folder(path):
            # The other half, measured on a real run: `write portfolio (0
            # chars)` was the model **improvising a mkdir**, because there is no
            # directory tool and this is the one that creates things. It then
            # spent four approvals on `write portfolio` / `delete portfolio` /
            # `write portfolio`, because `portfolio/package.json` cannot be
            # written underneath a *file* called `portfolio` -- `[WinError 183]
            # Cannot create a file when that file already exists`.
            #
            # Exactly the shape of the older measured case where an agent with
            # no delete tool wrote zero bytes instead. Same cause: a missing
            # tool, improvised with this one.
            #
            # So the answer the model needs is not "that is not allowed" but
            # "you do not need to do this at all", and this is the only place it
            # will read it -- the note goes where the mistake is made, which is
            # `_INSPECTION_COMMANDS`' argument for putting the free-tool advice
            # in the tool's own refusal.
            return (
                f"ERROR: nothing to write — {path} does not exist, has no "
                f"extension and the content is empty, so this looks like an "
                f"attempt to create a folder. You do not need to: write_file "
                f"creates parent directories, so writing {path}/<file> "
                f"directly creates {path} on the way."
            )
    return ""


def _looks_like_a_folder(path: str) -> bool:
    """Would a reader take this name for a directory rather than a file?

    The one judgement in ``_write_reject``, and it is narrow on purpose: an
    empty write to a **new, extensionless** path. That is what improvising a
    ``mkdir`` looks like, and it is not what any real empty file looks like --
    ``__init__.py``, ``py.typed``, ``.gitkeep`` and ``.keep`` are the whole
    population of files people deliberately create empty, and every one of them
    is either suffixed or a dotfile.

    So the two cases separate cleanly and neither needs the other's permission:
    ``write_file("portfolio", "")`` is refused with the advice it needs, and
    ``write_file("pkg/__init__.py", "")`` still works, silently, as it always
    has.

    A guess in the sense ``_BROWSING_LIMIT`` labels itself, but a cheap one to
    be wrong about: the cost of a false refusal is one error naming the way
    through, and the cost of a false allow is the file the model asked for.
    """
    name = Path(path).name
    return bool(name) and not Path(name).suffix and not name.startswith(".")


def write_file(
    root: Path, path: str = "", content: FromModel = "", **_ignored
) -> str:
    refusal = _write_reject(root, {"path": path, "content": content})
    if refusal:
        return refusal
    target = resolve(root, path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.is_file()
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"ERROR: could not write {path}: {exc}"
    return f"{'Replaced' if existed else 'Created'} {path} ({len(content)} chars)"


def _delete_reject(root: Path, arguments: dict) -> str:
    """Why this ``delete_file`` call cannot run, or "". See ``_write_reject``
    for why this is before the gate and shared with the handler."""
    path = arguments.get("path", "")
    try:
        target = resolve(root, path)
    except Refused as exc:
        return f"ERROR: {exc}"
    if target.is_dir():
        return (
            f"ERROR: {path} is a directory, and this tool deletes one file at a "
            f"time. Delete the files you mean individually, or ask the user to "
            f"remove the directory."
        )
    if not target.is_file():
        # Named rather than silently succeeding. "Already gone" and "wrong path"
        # need different answers, and reporting success for both is how a typo
        # becomes a task that reports itself finished.
        return _no_such("file", path, target)
    return ""


def delete_file(root: Path, path: str = "", **_ignored) -> str:
    """Remove one file. Gated, confined, and refused on a credential path.

    The agent is asked to delete files and could not, so it improvised: told to
    delete a ``types.ts`` full of fake DOM declarations, it tried ``edit_file``
    three times and then wrote zero bytes over it. An empty module is not a
    deleted one — every ``import { X } from './types'`` still resolved and
    now exported nothing, which is a worse build error than the one it was sent
    to fix, and the directory was not a repository. Four approvals to make a
    fixable problem unrecoverable.

    One file, never a directory. That restraint is the whole of its safety: a
    wrong file delete costs one file, and a wrong directory delete costs
    everything underneath it. ``run_command`` remains available for the rare
    case that really is a tree, and it is confirmed for exactly this reason.
    """
    refusal = _delete_reject(root, {"path": path})
    if refusal:
        return refusal
    target = resolve(root, path)
    try:
        target.unlink()
    except OSError as exc:
        return f"ERROR: could not delete {path}: {exc}"
    return f"Deleted {path}"


#: `read_file` emits ``f"{n:>5}  {line}"``, so a line copied out of a result
#: carries spaces, digits and two more spaces before anything real. Matched
#: per line rather than with MULTILINE, because the two are the same here and
#: one of them says what it means.
_GUTTER = re.compile(r"^\s*\d+  ")


def _without_gutter(old: str) -> str:
    """``old`` with `read_file`'s line numbers removed, or "" if it had none.

    The trap this exists for: `read_file` numbers its output and says in its
    own comment that it does so because *"edit_file matches on exact text"* —
    and then nothing anywhere told the model the numbers are the reader's
    rather than the file's. A model that sends back what it read got
    ``that text does not appear``, which is true, is a dead end, and invites a
    re-read. One measured run read a 298-line file eleven times in narrowing
    slices around two failed edits.

    Returning "" for text that had no gutter is what keeps the caller honest:
    the diagnosis is only offered when stripping actually changes something
    *and* the stripped form then matches exactly once. A guess about why an
    edit failed is its own dead end.
    """
    lines = old.split("\n")
    stripped = [_GUTTER.sub("", line, count=1) for line in lines]
    if stripped == lines:
        return ""
    return "\n".join(stripped)


#: How close a line in the file has to be to the one the model sent before the
#: refusal shows it. Shares ``_NEAR_MISS_RATIO``'s job and not its number: that
#: one compares two absolute paths, where 0.8 drops an unrelated drive, and this
#: compares two lines of source, where the common case is the same line with
#: different leading whitespace and the difference to catch is small. A guess,
#: said plainly, like its sibling.
_EDIT_NEAR_RATIO = 0.6

#: How many lines of the file the near miss may show. Bounded because this
#: string becomes a tool result and then part of the next request — the
#: budget ``MAX_RESULT_CHARS`` defends, one refusal at a time.
_NEAR_MISS_LINES = 3


def _nearest_line(text: str, wanted: str) -> str:
    """The line of ``text`` most like ``wanted``, as ``"  <n>: <line>"``, or "".

    What the model sent is nowhere in the system: ``describe_call`` keeps the
    first sixty characters of the first line, the digest keeps the error's
    headline, and the arguments are never stored. A measured run failed the
    same edit eight times and left nothing anyone could diagnose — not the
    model, not the user, not me reading the log afterwards.

    So the refusal shows what *is* there instead. An observation, never a
    cause: the nearest line, with its number, and an invitation to compare. The
    last round's review found this function's sibling asserting a cause it had
    not established, and the rule it produced applies here with more force,
    because a near miss is a guess by construction.

    **Shown without the line-number gutter**, which is the one formatting
    decision here that matters: ``read_file`` numbers its output, that is how
    an unusable ``old`` gets built in the first place, and a refusal that
    answered with more numbered text would be teaching the trap it is trying
    to undo.
    """
    target = wanted.strip()
    if not target:
        return ""
    best, score = 0, 0.0
    for index, line in enumerate(text.split("\n")):
        ratio = difflib.SequenceMatcher(None, line.strip(), target).ratio()
        if ratio > score:
            best, score = index, ratio
    if score < _EDIT_NEAR_RATIO:
        return ""
    lines = text.split("\n")
    start = max(best - _NEAR_MISS_LINES // 2, 0)
    window = lines[start : start + _NEAR_MISS_LINES]
    return "\n".join(
        f"  {start + offset + 1}: {line}" for offset, line in enumerate(window)
    )


def _edit_reject(root: Path, arguments: dict) -> str:
    """Why this ``edit_file`` call cannot run, or "".

    The one that prompted all of this. Measured on a real run: eight identical
    ``edit_file`` calls, eight ``allow this? [y/N] y``, eight refusals, the file
    unchanged, and twenty of twenty-four steps gone. Every check below is a pure
    read, so every one of those prompts was avoidable — see ``_write_reject``
    for the rule, and ``Tool.unusable`` for the sentence it comes from.
    """
    for label in ("old", "new"):
        value = arguments.get(label, "")
        if not isinstance(value, str):
            return (
                f"ERROR: `{label}` must be a string, not "
                f"{type(value).__name__} — send the exact text, newlines included"
            )
    path = arguments.get("path", "")
    old = arguments.get("old", "")
    try:
        target = resolve(root, path)
    except Refused as exc:
        return f"ERROR: {exc}"
    if not target.is_file():
        return _no_such("file", path, target)
    if not old:
        return "ERROR: `old` is empty — use write_file to create a file"

    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        return f"ERROR: could not read {path}: {exc}"

    count = text.count(old)
    if count == 0:
        bare = _without_gutter(old)
        if bare and text.count(bare) == 1:
            # Named, not applied. `count > 1` below already refuses to guess
            # which of several places was meant, for the reason stated there,
            # and a write that did not match what was asked is the worst thing
            # this tool can do. So the model is told what to send instead.
            #
            # An observation, not a cause. The guard only proves that
            # stripping something gutter-shaped makes this match: a file
            # holding `42  widgets` and an `old` of `43  widgets` passes it,
            # and nothing there came from read_file.
            return (
                f"ERROR: that text does not appear in {path} — but it does "
                f"once the numbers are taken off the left of it. Those look "
                f"like read_file's line numbers, which are not in the file. "
                f"Send `old` exactly as the file has it."
            )
        near = _nearest_line(text, old.split("\n")[0])
        if near:
            return (
                f"ERROR: that text does not appear in {path}. The nearest "
                f"thing in the file is:\n{near}\n"
                f"Compare it with what you sent — leading spaces count."
            )
        return f"ERROR: that text does not appear in {path}"
    if count > 1:
        # Replacing the first of several is how an edit silently lands on the
        # wrong line. Make the model disambiguate instead.
        return (
            f"ERROR: that text appears {count} times in {path} — include more "
            f"surrounding lines so it is unique"
        )
    return ""


def edit_file(
    root: Path, path: str = "", old: FromModel = "", new: FromModel = "", **_ignored
) -> str:
    refusal = _edit_reject(root, {"path": path, "old": old, "new": new})
    if refusal:
        return refusal

    target = resolve(root, path)
    # The read is reported as a read. Inside the write's `try` an OSError on
    # the read said "could not write", and a UnicodeDecodeError -- not an
    # OSError -- escaped to `agent._run_one`'s defensive catch instead of
    # returning its own message. Both need the file to change between
    # `_edit_reject` above and this line, which is microseconds; the window
    # that matters is the human one, and that one is closed by the handler
    # re-validating at all.
    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return f"ERROR: could not read {path}: {exc}"
    try:
        target.write_text(text.replace(old, new, 1), encoding="utf-8")
    except OSError as exc:
        return f"ERROR: could not write {path}: {exc}"
    return f"Edited {path}"


def shell_name() -> str:
    """What ``run_command``'s ``shell=True`` actually invokes.

    Owned here because this is the module that runs it — the agent states this
    to the model, and a *stated* shell that differs from the real one is worse
    than saying nothing, which is where this started: nothing told the model the
    platform at all. It inferred one from the backslashes in
    ``Project directory: C:\\Users\\...``, which worked with one model and had
    the next reach for ``tail``.

    Asked rather than assumed, because on both platforms the answer is not what
    a reader expects:

    - On Windows ``shell=True`` runs ``COMSPEC`` — **cmd.exe**, not PowerShell.
      Measured: ``ver`` works, ``Get-Date`` is "not recognized".
    - On POSIX it runs ``/bin/sh``, **not bash**. So a bashism fails there too,
      and naming "bash" would invite exactly that.
    """
    if os.name == "nt":
        return Path(os.environ.get("COMSPEC") or "cmd.exe").name
    return "/bin/sh"


def _memory_bytes() -> tuple[int, int]:
    """``(total, available)`` physical memory, or ``(0, 0)`` if nothing answers.

    The stdlib has no portable answer, so there are two platform routes and a
    shrug. Deliberately no dependency: ``psutil`` would give a tidier number and
    this project's one hard rule about extras is that text has none.
    """
    if os.name == "nt":
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _Status()
            status.dwLength = ctypes.sizeof(_Status)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(status)
            ):
                return 0, 0
            return int(status.ullTotalPhys), int(status.ullAvailPhys)
        except Exception:  # pragma: no cover - platform-specific
            return 0, 0
    # `getattr` rather than `os.sysconf`, because the Windows typeshed stubs do
    # not have it at all -- mypy runs on this machine, and an `ignore` would
    # suppress every future attribute error on `os` in the same breath.
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:  # pragma: no cover - Windows reaches the branch above
        return 0, 0
    try:  # pragma: no cover - POSIX only
        size = sysconf("SC_PAGE_SIZE")
        return size * sysconf("SC_PHYS_PAGES"), size * sysconf("SC_AVPHYS_PAGES")
    except (OSError, ValueError):  # pragma: no cover
        return 0, 0


def _gigabytes(value: int) -> str:
    return f"{value / (1024 ** 3):.1f} GB" if value else "unknown"


#: The first Windows 11 build. Everything at or above it reports release "10".
_WINDOWS_11_BUILD = 22000


def _windows_release(release: str, version: str) -> str:
    """``platform.release()``, corrected for the one value it gets wrong.

    It answers ``"10"`` on Windows 11 — this machine is Windows 11 Home and
    said ``Windows 10 (10.0.26300)``, printing the right answer and the wrong
    one in the same line. The build number beside it *is* the discriminator, so
    nothing had to be looked up to know better.

    Worth the special case rather than leaving it: the point of ``system_info``
    is that the agent stops guessing, and a confidently wrong fact is worse than
    the "unknown" everything else here is careful to degrade to.

    Unparseable version strings fall back to what ``platform`` said. A narrow
    guard, not ``_fact``'s: letting this raise would cost the whole ``os`` line,
    architecture and all, over the one field in it that is in doubt.
    """
    if release != "10":
        return release
    try:
        build = int(version.rpartition(".")[2])
    except ValueError:
        return release
    return "11" if build >= _WINDOWS_11_BUILD else "10"


def _terminal_name() -> str:
    """Which terminal this is running in, as far as the environment admits.

    No API answers this, so it is read from the variables terminals set about
    themselves. ``WT_SESSION`` is Windows Terminal, ``TERM_PROGRAM`` is VS Code,
    iTerm and others, ``TERM`` is the POSIX answer. None of them present means a
    plain console — ``conhost`` on Windows — which is itself the answer, not a
    failure.
    """
    if os.environ.get("TERM_PROGRAM"):
        return os.environ["TERM_PROGRAM"]
    if os.environ.get("WT_SESSION"):
        return "Windows Terminal"
    if os.environ.get("TERM"):
        return os.environ["TERM"]
    return "conhost" if os.name == "nt" else "unknown"


def _fact(label: str, produce: Callable[[], str]) -> str:
    """``"label: value"``, or ``"label: unknown"`` if producing it went wrong.

    A helper rather than a ``try`` per fact, and the difference is not tidiness.
    Written out longhand, two of the seven were wrong in the first version and
    my own test found both: the memory lookup was called *outside* its guard
    (its internals are guarded, which is not the same as the call being safe),
    and the terminal fallback called the very function that had just raised,
    **from inside the handler**, so the exception escaped anyway.

    One guard, applied uniformly, cannot have either shape of hole.
    """
    try:
        return f"{label}: {produce()}"
    except Exception:
        # Bare, and that is the point: every caller below is a read of something
        # about the machine, and *any* failure of one has to read as absence.
        # `OSError` would have caught neither of the two bugs above.
        return f"{label}: unknown"


def system_info(root: Path, **_ignored) -> str:
    """What machine this is. Free, because it changes nothing and asks nobody.

    ── WHY IT EXISTS ────────────────────────────────────────────────────────
    Before it, the agent knew the shell and the project map and nothing else:
    no OS version, no CPU, no memory, no disk, no idea which terminal. Anything
    it needed it had to guess a shell command for, and that command is gated —
    so "will this build here?" cost an approval and a guess at ``systeminfo``
    against ``uname -a``, which is the same shape as the ``ls``/``dir`` guessing
    ``_refuse_listing`` was written for.

    ── ZERO PARAMETERS, ON PURPOSE ──────────────────────────────────────────
    There is one question and no way to narrow it usefully, and a tool with no
    arguments cannot be called wrongly — which puts it out of reach of the whole
    class of fault ``repaired_arguments`` exists to absorb.

    ── EVERY LOOKUP IS GUARDED SEPARATELY ───────────────────────────────────
    The rule is ``project_map``'s, whose comment states it: a failure here has
    to read as *absence*, never as something gone wrong. So each fact degrades
    to "unknown" on its own — an unreadable drive does not cost you the CPU
    count, and a ``ctypes`` call that a Windows build declines does not take the
    run down. A system-info tool that can raise is worse than none, because it
    fails on the step where someone was trying to find out why things were
    failing.

    That guarantee is ``_fact``'s, uniformly, rather than a ``try`` written out
    seven times — see there for the two holes the longhand version had.

    ``shell_name()`` rather than a second answer to the same question, so this
    and the agent's seed cannot disagree about which shell runs a command.
    """
    def operating_system() -> str:
        release = _windows_release(platform.release(), platform.version())
        return (
            f"{platform.system()} {release} "
            f"({platform.version()}), {platform.machine()}"
        )

    def cpus() -> str:
        # Not `{os.cpu_count() or 'unknown'} logical`, which read as a quantity
        # -- "unknown logical" -- where the rest of this tool says "unknown" and
        # means absence. One spelling for not knowing something.
        count = os.cpu_count()
        return f"{count} logical" if count else "unknown"

    def memory() -> str:
        total, available = _memory_bytes()
        return f"{_gigabytes(total)} total, {_gigabytes(available)} free"

    def disk() -> str:
        usage = shutil.disk_usage(root)
        return f"{_gigabytes(usage.free)} free of {_gigabytes(usage.total)}"

    def terminal() -> str:
        size = shutil.get_terminal_size()
        return f"{_terminal_name()}, {size.columns}x{size.lines}"

    return "\n".join(
        _fact(label, produce)
        for label, produce in (
            ("os", operating_system),
            ("python", platform.python_version),
            ("cpus", cpus),
            ("memory", memory),
            (f"disk ({root})", disk),
            ("shell for run_command", shell_name),
            ("terminal", terminal),
        )
    )


#: Shell words that arrive somewhere before doing anything.
_DIRECTORY_CHANGERS = ("cd", "chdir", "pushd")

#: How close a failed path has to be to the project root before the refusal
#: invites a comparison between the two. A guess, not a measurement: 0.8 keeps
#: ``C:\Users\nvs7\x`` against ``C:\Users\nvps7`` (0.93 on the measured case)
#: and drops an unrelated drive. Said plainly because the last round found a
#: "measured" constant that had quietly stopped being one.
_NEAR_MISS_RATIO = 0.8


def _first_clause(command: str) -> str:
    """The command line up to its first separator. Not a shell parser.

    The only question asked of it is "does this line *begin* by changing
    directory", so the separators are enough and the quoting rules are not. A
    ``cd`` in a later clause is deliberately out of scope: ``npm i && cd dist
    && ls`` is ordinary work, and the shape worth catching is a line whose whole
    purpose is to arrive somewhere first.

    ``&&`` is split before ``&`` so the longer operator wins; the order of this
    tuple is load-bearing.
    """
    out = command
    for separator in ("&&", "||", ";", "|", "&"):
        out = out.split(separator)[0]
    return out.strip()


def _first_token(command: str) -> str:
    """The first word of a command line, lowercased, or "".

    One place, because there were four: this function, the ``cd`` refusal's
    message, the gate's "is this the program I already approved" question, and
    ``agent._is_browsing``. Four spellings of "the word at the front" is four
    chances for one of them to disagree with the others, which is the shape of
    defect this package keeps paying for elsewhere.

    The whole line rather than ``_first_clause``, which is the same answer by
    construction -- the first word cannot be in a later clause -- and does not
    need the separator table to be right.
    """
    parts = command.strip().split()
    return parts[0].lower() if parts else ""


def _starts_by_changing_directory(command: str) -> bool:
    """Does this line open with ``cd``, ``chdir`` or ``pushd``?"""
    return _first_token(command) in _DIRECTORY_CHANGERS


def _clauses(command: str) -> list[str]:
    """Every clause of a command line, in order. Still not a shell parser.

    ``_first_clause`` answers "what does this line start with" and throws the
    rest away. Counting them is a different question -- *how many things does
    this line run* -- and the gate needs it, because an approval that
    generalises must not generalise over a command it never saw.

    Quoting is ignored here as it is there, and the consequence is worth
    stating: ``echo "a && b"`` counts as two. That direction is the safe one.
    It makes the gate ask again about a line it could have let through, where
    the other direction would let an unseen second command run.
    """
    return [part.strip() for part in re.split(r"&&|\|\||;|\||&", command) if part.strip()]


#: Suffixes that name the same program as the bare word, on Windows.
#:
#: Not read from ``PATHEXT``: the answer has to be the same on every machine
#: that reads a transcript, and this is used to key an approval.
_PROGRAM_SUFFIXES = ("exe", "cmd", "bat", "com")


def _one_program(command: str) -> str:
    """The single program this line runs, or "" when it runs more than one.

    ── WHAT THIS IS FOR ─────────────────────────────────────────────────────
    An ``a`` at the gate -- approve this program for the rest of the task -- has
    to be keyed on something. Two obvious choices are both wrong.

    **Not the exact command line.** Measured: a run was asked about
    ``npm install``, then ``timeout 60 npm install``, then ``npm install
    --legacy-peer-deps``, then ``npm run build``. Byte-identical matching would
    have recognised two of those eight prompts.

    **Not the first word.** Every one of those eight lines began ``cd
    escalation-timer &&``, because the agent was rooted above the project. An
    ``a`` keyed on the first word would have been an ``a`` on ``cd``, which is
    most of a shell.

    So: a leading directory change is skipped, and the program is the first word
    of what follows.

    ── AND WHY IT REFUSES A CHAINED LINE ────────────────────────────────────
    The blast radius, which is the only part of this that can hurt someone. If
    one remembered program let any line containing it through, then an ``a`` on
    ``npm`` would silently run ``npm install && rm -rf dist`` -- an approval the
    user gave for one program, spent on a command they never read. So after the
    optional ``cd`` there must be **exactly one** clause left. Anything chaining
    more than one command is shown and confirmed every time, however familiar
    its first word.

    That rule is deliberate and is the thing to keep if this is ever widened.

    ── AND WHY THE SUFFIX IS DROPPED ────────────────────────────────────────
    ``git.exe status`` is the same program as ``git status``, and both callers
    want the same answer for it: ``_refuse_tool_shadowing`` was redirecting one
    spelling and letting the other past, and an ``a`` remembered for ``git``
    would otherwise not cover ``git.exe``. One name per program, so neither
    question can be answered differently by spelling it longer.

    It is not a fix for the whole family -- ``./git``, ``cmd /c gh …`` and a
    dozen others still reach the same place, which the redirect's own docstring
    says plainly. ``.exe`` is in because it is nearest the obvious spelling.
    """
    clauses = _clauses(command)
    if clauses and _starts_by_changing_directory(clauses[0]):
        clauses = clauses[1:]
    if len(clauses) != 1:
        return ""
    program = _first_token(clauses[0])
    stem, dot, suffix = program.rpartition(".")
    if dot and suffix.lower() in _PROGRAM_SUFFIXES:
        return stem
    return program


def _directory_target(command: str) -> str:
    """The path a leading ``cd`` moves to, or "" when there is not one.

    The whole remainder of the clause is the operand, not its first
    whitespace-separated token: ``cd "C:\\Program Files\\x"`` would otherwise
    yield ``"C:\\Program`` and be reported as a missing directory, which is a
    false refusal on a command that works.

    ``shlex`` is not used for the quotes. ``shlex.split(posix=True)`` treats a
    backslash as an escape and eats every Windows path handed to it, while
    ``posix=False`` keeps the quotes it was asked to remove. Stripping one
    matched pair is the entire requirement and has no platform behaviour to get
    wrong.
    """
    head, _, tail = _first_clause(command).partition(" ")
    if head.lower() not in _DIRECTORY_CHANGERS:
        return ""
    tail = tail.strip()
    # cmd's `/d` changes drive as well as directory and is the form most real
    # Windows command lines use. Not skipping it would exempt exactly those.
    if tail[:3].lower() == "/d ":
        tail = tail[3:].strip()
    if len(tail) >= 2 and tail[0] == tail[-1] and tail[0] in "\"'":
        tail = tail[1:-1]
    return tail


def _approval_key(command: str, directory: FromModel = "") -> str:
    """What an ``a`` at the gate remembers, or "" when nothing can be.

    ``directory`` is the explicit argument, where there is one, and it stands in
    for the ``cd`` operand below: the user was shown ``(in portfolio)`` and
    approved *that*, so it is as much a part of what they agreed to. With it,
    one ``a`` covers a program in a folder for the whole task -- which is the
    case that cost a measured run every prompt it had, because each command in
    the subproject was a `cd` the key had never seen.

    The program **and the place it was to run in**, because ``_one_program``
    skips a leading directory change and the operand it skipped is part of what
    the user was shown and approved. Keyed on the program alone, an ``a`` given
    for ``cd app && npm install`` also covered ``cd C:\\elsewhere && npm run
    whatever`` -- a different `package.json`, outside the project, and
    ``npm run`` is arbitrary code. That is the same "approval spent on a command
    nobody read" the chained-clause rule exists to stop: the clause count caught
    an unseen *program* and exempted an unseen *location*.

    The operand is the literal text, not a resolved path. ``cd app`` and ``cd
    ./app`` are therefore different keys and the gate asks again, which is the
    safe direction, and it avoids deciding that two spellings "are the same" --
    ``_git_reject``'s docstring has what a second definition of that costs.

    The measured win survives whole, and the reason is narrower than this used
    to claim. All eight prompts in the run this was built for began ``cd
    escalation-timer &&``, but they do **not** share one key: ``timeout 60 npm
    install`` keys on ``timeout``, because that is the program the line runs.
    Six share the ``npm`` key, so one ``a`` there still answers five. The number
    was right and the stated reason was not -- the class of thing
    ``_NEAR_MISS_RATIO``'s comment was added to catch.
    """
    program = _one_program(command)
    if not program:
        return ""
    # **Both locations, always.** Taking the argument *instead of* the `cd`
    # operand would reopen the hole this docstring was written about: an `a` on
    # (portfolio, npm) would then also cover `cd C:\elsewhere && npm run
    # whatever` sent with the same `directory`, because the key could not tell
    # the two apart. Each slot is one place the command was shown to go, and an
    # approval covers the pair.
    #
    # NUL, so no directory operand can collide with a separator.
    return f"{as_text(directory).strip()}\0{_directory_target(command)}\0{program}"


def _looks_absolute(target: str) -> bool:
    """Is this a whole path rather than one relative to where we already are?

    A token holding ``%``, ``$``, a backtick or ``!`` is left alone: it is an
    expansion, and its value is not knowable from here. On Windows a leading
    ``/`` is a flag far more often than a root, so it counts only on POSIX.
    """
    if any(character in target for character in "%$`!"):
        return False
    if re.match(r"^[A-Za-z]:[\\/]", target):
        return True
    if target.startswith("\\\\"):
        return True
    return target.startswith("/") and os.name != "nt"


def _refuse_missing_directory(root: Path, command: str) -> str:
    """"ERROR: …" for a command that opens by moving somewhere that is not there.

    ── WHAT THIS IS FOR ─────────────────────────────────────────────────────
    Measured. The model was told ``Project directory: C:\\Users\\nvps7`` in the
    seed and then ran::

        cd "C:\\Users\\nvs7\\escalation-timer" && dir -Recurse | findstr "src"

    ``nvs7``. One character, in a path it had retyped and hand-escaped into
    JSON. cmd.exe said "The system cannot find the path specified", and the run
    then spent **eleven further steps and eleven further approvals** walking the
    filesystem to find out where it was, hitting the step cap having built
    nothing. The user reports the same corruption recurring, so it is treated
    here as expected input rather than as an accident.

    ── WHY THIS IS A REFUSAL AND NOT ADVICE ─────────────────────────────────
    Because of what ``&&`` does: the shell stops at the failed ``cd`` and
    nothing after it runs. The call is therefore impossible, which is exactly
    what ``Tool.reject`` promises to catch and what makes skipping the prompt
    honest — ``unusable``'s docstring has the principle, that "a prompt that
    cannot lead anywhere is worse than no prompt".

    An earlier draft refused an absolute ``cd`` *as such*, on the grounds that
    ``run_command`` already starts in the project directory. That was dropped
    and should stay dropped. It is a spelling filter rather than a guard —
    ``cd ..`` and ``cd ..\\..`` are relative, would have been allowed, and walk
    exactly the same tree, since ``run_command`` is deliberately outside the
    path rules. The eleven probes would have rerun in a different spelling. It
    would also have widened ``reject`` from "cannot run" to "discouraged", and
    the next refusal added would inherit the looser meaning.

    That last sentence came true: ``_refuse_listing`` is the next refusal and it
    *is* on the wider ground. What it rests on is the *first* objection above
    rather than this one — there was no free equivalent of ``cd``, so refusing
    one spelling of it only moved the cost, where ``list_files`` is exactly what
    ``ls`` does and the error names it. This warning was right about the price,
    and it is paid in ``Tool.reject``'s comment, which now states both halves of
    the boundary instead of one.

    ── WHY IT HOLDS UP THE RIGHT PATH ───────────────────────────────────────
    A refusal that says only "that is not there" throws away what is known. The
    comparison is offered only on a near miss, because inviting one between two
    paths with nothing in common is noise. It is measured against a *same-length
    prefix* of the target: the target usually carries a subdirectory the root
    does not, and comparing the whole strings scores the real case at 0.59,
    below any threshold worth having.

    This is not a confinement boundary and must not be described as one.
    ``cmd /c "cd …"``, ``bash -lc``, ``make -C``, ``git -C`` and
    ``npm --prefix`` all reach the same places; catching those would mean
    parsing an arbitrary shell line, which this module avoids everywhere else
    (``git`` and ``gh`` take argv lists and run without a shell). One
    impossible shape is refused. Nothing is policed.
    """
    target = _directory_target(command)
    if not target or not _looks_absolute(target):
        return ""
    try:
        if Path(target).is_dir():
            return ""
    except OSError:
        # Unusable as a path for some other reason. The shell can say so.
        return ""

    base = str(Path(root).resolve())
    ratio = difflib.SequenceMatcher(
        None, target[: len(base)].casefold(), base.casefold()
    ).ratio()
    near = (
        f" — compare it with what you wrote"
        if ratio >= _NEAR_MISS_RATIO
        else ""
    )
    return (
        f"ERROR: there is no directory at {target}, so this command cannot "
        f"run: the shell stops at the failed `{_first_token(command)}` "
        f"and nothing after it happens.\n"
        f"The project directory is {base}{near}. run_command already starts "
        f"there, so a path relative to it needs no prefix — and to look around, "
        f"list_files and grep take a path as an argument and ask nobody."
    )



#: Programs whose whole job is to list a directory, which `list_files` does for
#: free. Three, and the membership is the whole of the care in this rule.
#:
#: ``find`` is **not** here. On Windows ``find`` searches text inside files
#: (``find "foo" x.txt``), a different program with a different purpose; on
#: POSIX it carries ``-delete`` and ``-exec``. Telling those apart means parsing
#: flags, which this module refuses to do everywhere else, and ``find`` was not
#: in the measured sequence, so excluding it costs nothing.
#:
#: ``cat``/``type``/``head``/``tail`` are not here either, though ``read_file``
#: is their free equivalent. They are pipeline and redirection citizens, and
#: ``cat a b > c`` is a single clause that **writes a file**. Nothing is closed
#: by refusing them anyway: ``read_file`` already refuses credential files, so
#: a refusal here would only move where that is answered.
_LISTING_PROGRAMS = frozenset({"ls", "dir", "tree"})


def _refuse_listing(command: str) -> str:
    """"ERROR: …" for a command that only lists, which an ungated tool does.

    ── WHAT THIS IS FOR ─────────────────────────────────────────────────────
    Measured. Asked to look at a project, the agent spent its opening steps on
    ``ls .``, then ``ls -la``, then ``dir /s /a`` — guessing the shell's
    syntax, one model call and **one approval prompt each**, because
    ``run_command`` is gated unconditionally and ``ls`` is indistinguishable
    from ``rm -rf`` to ``Tool.requires_approval``.

    Four things already said not to: ``run_command``'s own description,
    ``agent.BROWSING_NOTE``, the README, and a test's docstring. They fail for
    one reason and it is not that they are too gentle — it is where they are. A
    tool description is read once the model has already picked that tool; the
    note arrives after the approvals are gone; the README it cannot read.

    ── WHY THIS IS A REFUSAL, WHEN ``cd`` AS SUCH IS NOT ────────────────────
    ``_refuse_missing_directory`` rejected exactly this shape of rule and the
    rejection is worth reading before changing this: an absolute ``cd`` was
    "a spelling filter rather than a guard", because ``cd ..`` reaches the same
    place and "the eleven probes would have rerun in a different spelling". It
    also warned that this widens ``reject`` from "cannot run" to "discouraged",
    and that the next refusal would inherit the looser meaning. Both are true
    here and the second is paid for in ``Tool.reject``'s own comment, which now
    states the wider boundary.

    What makes this one worth it is the half that differs. There was no free
    equivalent of ``cd``, so refusing it only moved the cost. ``list_files``
    *is* the equivalent of ``ls``, exactly, and the error names it — so the
    model has somewhere strictly better to go, and with ``project_map`` in the
    briefing it has no reason to look in the first place.

    **It is still not a boundary and must not be described as one.**
    ``cmd /c dir``, ``python -c "import os"`` and a dozen other spellings reach
    the same listing, and none of them is caught. What this buys is that the
    *obvious* spelling stops costing the user an approval, and that the model is
    pointed at the tool rather than left to guess a shell. One shape is
    redirected. Nothing is policed.

    ── THE TWO EXCLUSIONS IN THE RULE ITSELF ────────────────────────────────
    ``_one_program`` rather than ``_first_token``, because it already encodes
    both rules this needs and its docstring asks to be widened this way: it
    skips a leading ``cd``, so ``cd src && dir /s`` is caught and the error can
    name the directory; and it returns "" for anything with more than one
    clause, so ``ls -la && npm test`` goes to the gate untouched.

    **Redirection is let through.** ``ls -R > tree.txt`` is one clause whose
    first program is ``ls``, and it *creates a file*. Refusing it would destroy
    work on the grounds that it looked like browsing. A ``cd`` operand never
    contains ``<`` or ``>``, so testing the whole line is safe.
    """
    if _one_program(command) not in _LISTING_PROGRAMS:
        return ""
    if any(character in command for character in "<>"):
        return ""
    directory = _directory_target(command)
    where = f'directory="{directory}"' if directory else "the directory you want"
    return (
        f"ERROR: that only lists — use list_files with {where}, which is free "
        "and interrupts nobody. It gives paths, not sizes or dates; if you need "
        "those, run a command that reports them rather than one that lists."
    )


#: Shell programs this project has a dedicated tool for, or no need for, and
#: what to say.
#:
#: The first two rows redirect to a tool that does the same job. The ``mkdir``
#: rows redirect to one that makes the job unnecessary, which is a *different*
#: argument rather than a sloppier one — see the entry.
#:
#: ── WHAT IS DELIBERATELY NOT IN HERE ─────────────────────────────────────
#: A measured session ran ``mkdir``, ``dir``, ``del``, ``rmdir``, ``move`` and
#: ``echo "x" > temp.txt`` while holding ``write_file``, ``delete_file`` and
#: ``list_files``. Only ``dir`` (in ``_refuse_listing``) and ``mkdir`` below
#: belong here, and the rest were each rejected for a reason:
#:
#: - ``del``, ``erase`` -- ``delete_file`` is **gated**, so the half of
#:   ``Tool.reject``'s wider boundary that matters here, an *exactly equivalent
#:   free* tool, does not transfer. No approval is saved and nothing is gained.
#: - ``rmdir``, ``rm`` -- no equivalent exists at all. ``delete_file`` refuses a
#:   directory outright and its docstring names this route as the intended one:
#:   *"run_command remains available for the rare case that really is a tree."*
#:   Refusing it would contradict a deliberate design decision.
#: - ``copy``, ``move``, ``ren`` -- no equivalent, and emulating one is three
#:   calls, two approvals, and silent corruption of anything ``read_file``
#:   refuses as binary.
#: - ``type``, ``cat``, ``findstr`` -- excluded on the record in
#:   ``_LISTING_PROGRAMS``' comment, as "pipeline and redirection citizens";
#:   and ``agent._INSPECTION_COMMANDS`` and ``BROWSING_NOTE``'s tests depend on
#:   these *reaching the gate*, so refusing them would silently gut that
#:   coverage rather than break it.
#: - ``echo "x" > f`` -- redirection, which ``_refuse_listing`` declines to
#:   touch because ``ls -R > tree.txt`` creates a file and refusing it "would
#:   destroy work on the grounds that it looked like browsing".
_SHADOWED_PROGRAMS = {
    "git": (
        "the git tool, which runs it without a shell — and runs status, log, "
        'diff --stat and branch listings without asking anyone. Pass ["log", '
        '"--oneline", "-5"]-style arguments as a list.'
    ),
    "gh": (
        "the github tool, which runs it without a shell — and runs repo view, "
        "repo list, pr view, pr list, pr diff, issue view, issue list and "
        'search without asking anyone. Pass ["repo", "list", "<user>"]-style '
        "arguments as a list."
    ),
    # ── THE ONE ROW ON A DIFFERENT ARGUMENT ──────────────────────────────
    # Not "an ungated tool does this", which is the ground `_refuse_listing`
    # and the two rows above stand on. The claim is narrower and older: **this
    # call cannot help**, which is `Tool.reject`'s original purpose. Nothing
    # can be inside an empty directory until something writes into it, and
    # `write_file` makes the directory when it does — `target.parent.mkdir(
    # parents=True, exist_ok=True)`, advertised in its own description.
    #
    # What is new is that the refused call *succeeds*. Every previous
    # "cannot help" refusal was about a call that would have failed. Said here
    # rather than discovered later, because this file keeps a ledger of each
    # widening of `reject` and this is the third.
    #
    # Measured: `mkdir -p C:\...\portfolio` on cmd.exe — POSIX syntax on the
    # wrong shell, which exits 0 and creates a directory called `-p` beside the
    # one that was wanted.
    #
    # Still not a boundary. `cmd /c mkdir`, `New-Item -ItemType Directory` and
    # `python -c "os.makedirs(...)"` all reach the same place and none of them
    # is caught. One spelling is redirected; nothing is policed.
    "mkdir": (
        "the write_file tool, which creates missing parent directories — so "
        "there is no folder to make first. Write the file you actually want "
        "and the folder arrives with it. That is the same answer write_file "
        "gives when asked to create a path with no extension."
    ),
    # cmd.exe's own spelling. Not a program on POSIX, so the row costs nothing
    # there.
    "md": (
        "the write_file tool, which creates missing parent directories — so "
        "there is no folder to make first. Write the file you actually want "
        "and the folder arrives with it."
    ),
}


def _refuse_tool_shadowing(command: str) -> str:
    """"ERROR: …" for a shell line running a program that has its own tool.

    ── WHAT THIS IS FOR ─────────────────────────────────────────────────────
    Measured, three days after the `github` tool's argument bug shipped. One
    malformed call was answered with "the arguments were not valid JSON" --
    false, so uncorrectable -- and the model abandoned the tool. Every GitHub
    call in the forty steps after that was ``run_command gh ...``: **one
    approval each**, and the tool's own refusals (``gh auth``, ``gh secret``)
    bypassed completely, because to ``run_command`` a line beginning ``gh`` is
    just a line.

    Four things already said not to: ``run_command``'s own description,
    ``agent.SYSTEM``, the README, and the tool descriptions. They fail for the
    reason ``_refuse_listing`` records about its own four -- not that they are
    too gentle, but *where* they are: a description is read once the model has
    already picked that tool.

    ── WHY THIS IS A REFUSAL ────────────────────────────────────────────────
    The same half that earns ``_refuse_listing`` its place. There is an exactly
    equivalent tool and it is **strictly better**: free for reads rather than
    one approval each, and carrying refusals the shell has none of. The model
    has somewhere better to go and the error names it.

    ── IT IS A REDIRECT, NOT A BOUNDARY ─────────────────────────────────────
    ``cmd /c gh ...``, ``powershell gh ...``, ``python -c "..."`` and a dozen
    other spellings reach the same place and none is caught -- the sentence
    ``_refuse_listing`` already carries about ``cmd /c dir``, and it must be
    kept here too. **Nothing is policed.** What this buys is that the obvious
    spelling stops costing the user an approval.

    ``_one_program`` rather than the first token, for everything its docstring
    says: a leading ``cd`` is skipped, and a chained line returns "" and goes to
    the gate untouched -- so ``npm test && git commit -am wip`` is still shown
    and confirmed rather than refused on a technicality.
    """
    advice = _SHADOWED_PROGRAMS.get(_one_program(command))
    if not advice:
        return ""
    return f"ERROR: do not run that through a shell — use {advice}"


def _reject_command(root: Path, command: FromModel) -> str:
    """Why this command cannot run, or "". The gate and both handlers share it.

    ``_git_reject`` states why that sharing is the only thing which makes
    skipping a prompt safe: the gate and the handler cannot be allowed to
    disagree about what is refusable. It also absorbs the two shape guards that
    ``run_command`` and ``command_runner.run`` were carrying as identical
    copies, so the rule is wired once rather than twice.
    """
    # A list here would reach subprocess with shell=True and fail somewhere far
    # less legible. Same guard as write_file and edit_file.
    if not isinstance(command, str):
        return (
            f"ERROR: `command` must be a string, not {type(command).__name__} "
            f"— send the whole command line as one string"
        )
    if not command.strip():
        return "ERROR: no command given"
    # Impossible before merely redundant: a `cd` to a directory that is not
    # there is the more specific answer, and `cd nowhere && dir` satisfies both.
    return (
        _refuse_missing_directory(root, command)
        or _refuse_listing(command)
        or _refuse_tool_shadowing(command)
    )


def run_command(
    root: Path, command: FromModel = "", directory: FromModel = "", **_ignored
) -> str:
    return _command_in(root, command, directory, COMMAND_TIMEOUT)


def _command_in(
    root: Path,
    command: FromModel,
    directory: FromModel,
    timeout: int,
    keep_waiting: Callable[[str], bool] | None = None,
) -> str:
    """Settle *where* the command runs, then run it. The shared body.

    ── WHY THERE IS A ``directory`` AT ALL ──────────────────────────────────
    Measured on a real conversation. The agent's root was ``Downloads`` and the
    project it had just created was ``Downloads\\portfolio``, one level down, so:

        npm install    ->  exit 0, "up to date, audited 1266 packages"
        npm run dev    ->  exit 1, npm ERR! Missing script: "dev"

    The install walked up to a ``node_modules`` above and gave the project
    nothing **while reporting success**, which is worse than failing. And the
    second error reads as a *file* problem, so the model spent three steps
    trying to add a ``dev`` script to a `package.json` that already had one.

    Everything below the root was reachable only as ``cd portfolio && …``, and
    ``_approval_key`` keys on the ``cd`` operand as well as the program -- for a
    good reason, stated there -- so that is a different key from the ``npm`` the
    user had already approved. Every command in the subproject was a fresh
    prompt, the user declined one, and the run died re-sending it.

    So the location becomes an *argument* rather than a shell trick: one
    approval covers the program in that folder, the gate can show where it will
    run before anyone answers, and ``_one_program`` sees one clause.

    ── CONFINED BY THE SAME RULE AS EVERY OTHER PATH ────────────────────────
    ``resolve`` -- not a new check. A ``directory`` of ``..`` or an absolute
    path elsewhere is refused exactly as ``read_file``'s ``path`` would be, and
    the command string itself stays outside the path rules for the reason this
    module states twice: parsing arbitrary shell for paths is worse than honest.

    The refused and the missing cases are told apart, because they are different
    mistakes: one is a boundary, the other is a typo or a folder not made yet.
    """
    where, refusal = _where_to_run(root, directory)
    if where is None:
        return refusal
    refusal = _reject_command(where, command)
    if refusal:
        return refusal
    return _run_command(where, command, timeout, keep_waiting)


def _where_to_run(root: Path, directory: FromModel) -> tuple[Path | None, str]:
    """The directory a command will run in, or ``None`` and why not.

    Separate from running it because **two** callers need the answer and they
    must not disagree: the handler, and the pre-gate ``reject`` the ``Tool``
    carries. Without the second, a ``directory`` that is not there would be
    announced, approved by a person, and only then refused -- the exact defect
    ``_run_one``'s comment records about ``git (bad arguments)``: *"a prompt
    approving nothing, spending the only thing the gate has, which is being
    worth reading."*
    """
    named = as_text(directory).strip()
    if not named:
        return Path(root), ""
    try:
        where = resolve(root, named)
    except (OutsideProject, Sensitive) as exc:
        return None, f"ERROR: {exc}"
    if not where.is_dir():
        # Said as absence, and with the root named, because the commonest cause
        # is a folder the task has not created yet.
        return None, (
            f"ERROR: there is no directory {named!r} in {Path(root).resolve()}."
            f" Commands run in the project directory unless you name one below"
            f" it."
        )
    return where, ""


def _reject_call(root: Path, arguments: dict) -> str:
    """The pre-gate screen for a whole ``run_command`` call, directory and all.

    The directory check is the load-bearing half. Handing ``where`` rather than
    ``root`` to ``_reject_command`` below is **advisory only**, and worth saying
    so rather than implying more: ``_refuse_missing_directory`` tests an
    absolute ``cd`` target with ``Path(target).is_dir()`` and uses the root only
    for the near-miss comparison in its message, while ``_refuse_listing`` and
    ``_refuse_tool_shadowing`` ignore the root entirely. It is passed because it
    is the honest answer to "where will this run", not because anything turns
    on it today.
    """
    where, refusal = _where_to_run(root, arguments.get("directory", ""))
    if where is None:
        return refusal
    return _reject_command(where, arguments.get("command", ""))


def command_runner(
    timeout: int, keep_waiting: Callable[[str], bool] | None = None
) -> Callable[..., str]:
    """``run_command`` with ``timeout`` captured. For ``agent.run``.

    A closure rather than a parameter, and that is the whole point. Handlers are
    called ``handler(project, **call.arguments)`` and those arguments are the
    *model's* — so a ``timeout`` parameter would be one the model could set, and
    the first thing a model does when a command is killed is ask for longer.
    A captured value is not reachable that way.

    ``keep_waiting`` is captured for exactly the same reason, and it matters
    more: it is the user's decision, and a model that could reach it could grant
    itself the extension the limit exists to withhold.

    The same separation ``agent_shell`` keeps: ``agent`` resolves the config and
    hands this module a plain int, so ``tools`` still knows nothing about
    ``Config``.
    """

    def run(
        root: Path, command: FromModel = "", directory: FromModel = "", **_ignored
    ) -> str:
        # The same body as the bare `run_command`, so the two spellings of this
        # tool cannot disagree about where a command runs or what is refused.
        return _command_in(root, command, directory, timeout, keep_waiting)

    return run


#: What ``ask_user`` returns when there is nobody to ask.
CANNOT_ASK = (
    "ERROR: there is nobody to ask — this run has no terminal attached. Decide "
    "with what you have and say what you assumed, or stop and explain what you "
    "needed to know."
)

#: What ``ask_user`` returns once a run has spent its questions.
ASKED_ENOUGH = (
    "ERROR: you have already asked {spent} questions in this run, which is the "
    "limit. Decide with what you have and say what you assumed."
)

#: How many questions one run may ask.
#:
#: A guess, labelled one. **Two**, because a model that asks instead of working
#: has found a new way to spend the budget, and the measured need was one
#: question: "the project directory is Downloads and I need to write somewhere
#: else". A run that needs a third conversation is a run that should have ended
#: and said so.
_ASK_LIMIT = 2


def ask_user(_root: Path, question: FromModel = "", **_ignored) -> str:
    """Placeholder so ``HANDLERS`` has an entry. Replaced per run by ``asker``.

    Unreachable in a real run: ``agent.run`` overrides this key the way it
    overrides ``run_command``, because the channel to the user is a closure and
    not something the model can pass. It exists at all because
    ``set(TOOLS) == set(HANDLERS)`` is asserted, and because a tool whose
    handler is missing fails as "no tool called ask_user", which would send the
    model looking for a different spelling.
    """
    return CANNOT_ASK


def progress(
    _root: Path,
    step: FromModel = 0,
    state: FromModel = "done",
    note: FromModel = "",
    **_ignored,
) -> str:
    """Placeholder so ``HANDLERS`` has an entry. Replaced per run by
    ``progress_tracker``.

    The parameters are spelled out rather than swallowed by ``**_ignored``,
    because ``test_every_declared_parameter_is_one_the_handler_accepts`` checks
    the schema against the *signature* — and it caught this one being a bare
    ``**_ignored``, which is exactly the schema/handler divergence it exists to
    notice.

    Unreachable in a real run, for ``ask_user``'s reason above: the step list is
    the task's and is captured in a closure, so the model cannot reach it. What
    it answers if it ever is reached is ``NO_STEPS``, which is also the right
    answer for a task with no numbered steps — so a missing override degrades to
    the honest case rather than to a crash.
    """
    return NO_STEPS


def asker(ask: Callable[[str], str] | None) -> Callable[..., str]:
    """``ask_user`` with the terminal captured. For ``agent.run``.

    ── WHY A LOOP THAT CANNOT ASK IS A LOOP THAT GUESSES ────────────────────
    Measured, and this is the whole case for the tool. An agent was rooted in
    ``Downloads`` and asked to scaffold a project somewhere else. Within three
    steps it had diagnosed its own problem correctly -- *"my working directory
    is locked to Downloads"* -- and the only action that would have helped was
    asking the user to point it elsewhere. It had no channel. So it guessed: a
    ``workdir`` parameter that does not exist, eight spellings of one ``mkdir``,
    and finally a shell command with an absolute path. Fifteen steps, to avoid
    one question.

    A closure rather than a parameter, for ``command_runner``'s stated reason:
    handlers are called ``handler(project, **call.arguments)`` and those
    arguments are the model's, so anything reachable that way is something the
    model can set. The *question* is the model's to write; the channel is not.

    ``ask`` of ``None`` means nobody can be asked -- a piped ``mj do``, a
    headless test -- and says so rather than hanging on a prompt no one will
    see. That is ``keep_waiting``'s convention too: ``cli.terminal()`` passes
    ``None`` when stdin is not a terminal rather than a callable that refuses.

    The count is kept here, in the closure, because it is per run and this
    object is built per run. ``agent`` would otherwise have to thread yet
    another list into ``_run_one``, which is the coupling ``cli.Gate``'s
    docstring declines for the same reason.
    """
    spent = 0

    def ask_user(_root: Path, question: FromModel = "", **_ignored) -> str:
        nonlocal spent
        text = as_text(question).strip()
        if not text:
            return (
                "ERROR: `question` was empty. Ask something specific, in one "
                "sentence."
            )
        if ask is None:
            return CANNOT_ASK
        if spent >= _ASK_LIMIT:
            return ASKED_ENOUGH.format(spent=spent)
        spent += 1
        try:
            answer = ask(f"  {_one_line(text)}\n  your answer: ").strip()
        except (EOFError, KeyboardInterrupt, UnicodeEncodeError):
            # Not `StopRun`. Ctrl+C at a question means "I am not answering
            # that", which the model can work with -- unlike Ctrl+C at the
            # gate, where the thing being refused is an action and the only
            # useful reading is "stop". `UnicodeEncodeError` for the reason
            # `STILL_RUNNING` records: this becomes a real prompt, encoded with
            # the console codepage, and the question is the model's text.
            return "The user did not answer. Decide with what you have."
        return answer or "The user did not answer. Decide with what you have."

    return ask_user


#: What a ``progress`` call with no numbered steps to mark is told.
#:
#: ``TOOLS`` is built at import and the schema is the same for every run, so the
#: model is offered this tool whether or not the task spelled any steps out. The
#: seed only describes it when there are some, so this is reachable mainly by a
#: model that guessed — and it says the thing that stops it guessing again.
NO_STEPS = (
    "ERROR: this task was not written as numbered steps, so there is nothing "
    "to mark. Say what you changed when you are done, as usual."
)


def step_number(value: FromModel) -> int | None:
    """``value`` as a step number, or ``None`` if it is not one.

    Models send ``2``, ``"2"`` and ``"step 2"``. The first two are the same
    number and coercing them is not a guess; the third is, so it is refused.

    Public, like ``program_in``, because ``chat`` reads the same argument back
    out of a saved run to say which steps are finished. Two coercions of one
    argument is how the resume line and the tool come to disagree about what the
    model marked.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = as_text(value).strip()
    return int(text) if text.isdigit() else None


def progress_tracker(steps: list[str]) -> Callable[..., str]:
    """``progress`` with this run's step list captured. For ``agent.run``.

    ── WHAT IT IS FOR ───────────────────────────────────────────────────────
    The run's own answer to "which step am I on", which nothing could answer
    before. Every guard in ``agent`` asks whether one *call* worked —
    ``_already_failed`` on byte-identity, ``_churning`` on one path, ``stuck``
    on a run of unproductive steps — and none of them could ask which *goal*
    the steps had gone to, because no goal existed as an object. Measured:
    thirty-eight steps across three runs, about twenty-four of them inside step
    two of a seven-step brief, and nothing anywhere knew that.

    A closure for ``asker``'s stated reason: handlers are called
    ``handler(project, **call.arguments)``, so anything reachable that way is
    something the model can set. The step list is the *task's*, and the model
    must not be able to rewrite it mid-run — an agent that can edit its own
    plan can excuse itself from it.

    ── WHY THE MARKS ARE ALSO KEPT HERE, AND WHY THAT IS NOT THE RECORD ─────
    ``marked`` composes the roll-up, nothing more. The *authority* on what has
    been marked is the step history — ``agent._stalled_on_a_step`` reads the
    ``progress`` calls back out of ``earlier``, which ``steps_from_messages``
    reconstructs from a saved conversation. So a resumed run's guard is right
    even though this closure is new and empty, and the two cannot disagree about
    anything that matters, because only one of them is consulted for a decision.

    Free and ungated: it changes nothing on disk and interrupts nobody. It is
    also deliberately un-limited, unlike ``ask_user`` — marking the same step
    twice returns the same string, which ``_is_unproductive`` already counts as
    a byte-identical repeat, so the existing guard covers the only abuse.
    """
    marked: dict[int, str] = {}

    def progress(
        _root: Path,
        step: FromModel = 0,
        state: FromModel = "done",
        note: FromModel = "",
        **_ignored,
    ) -> str:
        if not steps:
            return NO_STEPS

        number = step_number(step)
        if number is None or not 1 <= number <= len(steps):
            return (
                f"ERROR: `step` must be a number from 1 to {len(steps)} — the "
                f"steps in this task are numbered, and that is the number to "
                f"send."
            )

        wanted = as_text(state).strip().casefold() or "done"
        if wanted not in ("done", "blocked"):
            return (
                'ERROR: `state` must be "done" or "blocked". Use "blocked" '
                "when you cannot finish a step, and say what you need in "
                "`note`."
            )

        already = marked.get(number)
        marked[number] = wanted
        still_open = [n for n in range(1, len(steps) + 1) if marked.get(n) != "done"]

        said = f"step {number} of {len(steps)} marked {wanted}"
        if already == wanted:
            # Information, not a complaint: a model re-marking a step has lost
            # track of what it already said, and the answer is the open list.
            said += " (it was already)"
        remark = as_text(note).strip()
        if remark:
            said += f" — {_one_line(remark)}"
        if still_open:
            return f"{said}. still open: {', '.join(str(n) for n in still_open)}."
        return f"{said}. every step is marked done — say what you changed and stop."

    return progress


def _one_line(text: str) -> str:
    """``text`` as a single line, so a prompt cannot be made of paragraphs.

    The question is the model's words going straight into an ``input()``
    prompt. A model that sends four lines and a bulleted list would otherwise
    print all of it with ``your answer:`` lost somewhere above.
    """
    joined = " ".join(text.split())
    return joined if len(joined) <= 200 else joined[:197] + "..."


#: The question put to the user when a command outlives its limit.
#:
#: Phrased as a question about *waiting* rather than about the command, because
#: the command is still running while it is on screen and the user is deciding
#: one thing only: whether to go on. The number is cumulative, so saying yes
#: four times shows what it has cost.
#:
#: **ASCII, and that is not a style choice.** This string is the only one in
#: this module that becomes an ``input()`` prompt, and a prompt is encoded with
#: the console's codepage rather than written through ``cli.safe_print``. It
#: held an em dash, and measured: ``cp437``, ``cp850`` and ``cp932`` cannot
#: encode U+2014, so ``input()`` raised ``UnicodeEncodeError`` *out of*
#: ``_wait_out_the_limit`` and past the kill below — leaving the process tree
#: alive holding the pipes, which is the failure the tree kill exists to fix.
#: Every other prompt in the package is plain ASCII for the same reason; the
#: prose with dashes in it goes through ``safe_print``, which can afford them.
STILL_RUNNING = "still running after {seconds}s - keep waiting? [y/N] "


def _wait_out_the_limit(
    process: subprocess.Popen,
    timeout: int,
    keep_waiting: Callable[[str], bool] | None,
) -> tuple[tuple[Any, Any] | None, int]:
    """Wait for a command, asking before giving up on it.

    Returns ``(streams, 0)`` when it finished, and ``(None, seconds)`` when the
    user would not wait any longer -- in which case nothing has been killed yet
    and the caller does that.

    ── WHY ASKING IS THE WHOLE FIX ──────────────────────────────────────────
    Measured. A run was asked to install and build a Next.js project; both
    `npm install` and `npm run build` outran the 120-second limit, and the agent
    spent eight approvals trying to get around it -- including
    `timeout 60 npm install` twice, which on cmd.exe is a *sleep* with different
    syntax. There is no smaller version of an install, so the limit was not
    something the model could work with; it was a wall.

    The user, however, is sitting at the prompt and knows whether the install is
    progressing. Asking them costs nothing, because **the command keeps running
    while the question is on screen** -- a yes is one more ``communicate``
    slice, and nothing has been lost by having asked.

    ── WHY NOT A SILENCE TIMER ──────────────────────────────────────────────
    The tempting alternative is to kill on N seconds of *no output* rather than
    N seconds total, so a long-but-productive command survives. It does not
    work here, for a reason outside this package: npm suppresses its progress
    output when the streams are not a terminal (npm/cli#7507), and these are
    pipes. A piped `npm install` is therefore silent for long stretches and a
    silence timer would kill exactly the command that motivated it.
    ``_decode_output`` is also not chunk-safe, which is the second reason.

    ── WHY NO ATTEMPT COUNTER ───────────────────────────────────────────────
    Each yes grants one more full slice and there is no limit on them, which is
    a departure from ``MAX_DIRECTORY_ATTEMPTS`` and deliberate: there the loop
    was machine-driven and a bound was the only thing that could stop it, while
    here every iteration waits for a person to type a letter. A human answering
    is the bound.

    ── WHY ANY FAILURE TO ASK IS A NO ───────────────────────────────────────
    **Nothing the asker does may skip the kill.** A command is running at this
    point and the only code that will stop it is below. The first version let
    ``KeyboardInterrupt`` through and orphaned the tree; that was guarded in
    ``cli`` and then an em dash in the prompt did the identical thing through
    ``UnicodeEncodeError``. Enumerating the ways an asker can fail is how that
    happened twice, so this stops enumerating: whatever it raises, the answer is
    no and the caller kills the command. ``KeyboardInterrupt`` is still caught
    in ``cli``, where it can print the newline a user who pressed Ctrl+C
    expects — this is the floor under that, not a replacement for it.
    """
    waited = 0
    while True:
        try:
            return process.communicate(timeout=timeout), 0
        except subprocess.TimeoutExpired:
            waited += timeout
            if keep_waiting is None:
                return None, waited
            try:
                answered_yes = keep_waiting(STILL_RUNNING.format(seconds=waited))
            except Exception:
                return None, waited
            if not answered_yes:
                return None, waited


def _stopped_on_the_limit(process: subprocess.Popen, waited: int) -> str:
    """Kill a command that outlived its limit, and say so usefully.

    ── WHAT THIS USED TO THROW AWAY ─────────────────────────────────────────
    The drain after the kill was ``process.communicate(timeout=10)`` with its
    result unassigned -- called for the side effect of closing the pipes, and
    discarding every byte the command had printed. So a build that spent 120
    seconds emitting a real compiler error returned that error to nobody, and
    the model was left with one sentence about a time limit.

    That is most of why the measured run kept *varying the command* rather than
    the approach: there was nothing in the result to reason about. The output is
    now kept, and it is the useful half of this function.

    ── THE TAIL, NOT THE HEAD ───────────────────────────────────────────────
    ``_truncate`` keeps the beginning, which is right for a file and wrong here:
    whatever a killed build has to say is at the *end* of what it printed. So
    this is a deliberate local exception, and it still appends
    ``TRUNCATION_NOTICE`` so ``was_truncated`` keeps answering and the model is
    told it was cut.

    ── WHAT THE MESSAGE MAY AND MAY NOT PROMISE ─────────────────────────────
    It used to say only "command exceeded 120s and was stopped", which is true
    and invites a fix that cannot work: the one inference available is "bound
    the runtime", and on cmd.exe the thing called `timeout` is a *sleep* with
    different syntax. Measured — the model ran `timeout 60 npm install`, got
    "Invalid syntax. Default option is not allowed more than '1' time(s).",
    tried `timeout 60s`, and hit the step cap.

    So the `timeout`-wrapper sentence stays. What goes is *"run a smaller
    step"*, which was the same defect one layer up: there is no smaller version
    of `npm install`, so that was a second remedy the system cannot honour, and
    the fifth instance of this module's recorded bug -- a message implying a
    remedy that does not exist gets retried until the cap. See ``_truncate``,
    where ``line_range`` was widened thirteen times.

    What replaces it is the one lever that does exist:
    ``brain.agent_command_timeout``. It is not the model's to change, so the
    sentence says whose it is. ``cli`` has recommended exactly this to the user
    for as long as the setting has existed; the message never named it.

    There is no ``exit code`` line, because there is no exit code. The command
    was killed, and printing a number would be inventing one.
    """
    _kill_tree(process)
    # Safe now: the tree is dead, so the pipes close and this returns at once.
    # This is the call that used to block for the command's full duration.
    #
    # The 10s bound and the bare `except` are both load-bearing: `_kill_tree` is
    # best effort by construction, so a grandchild that survived `taskkill`
    # would otherwise hang here. Nothing printed is a normal answer -- anything
    # the command buffered rather than flushed is gone -- and the message below
    # reads correctly without it.
    partial = ""
    try:
        stdout, stderr = process.communicate(timeout=10)
        partial = _partial_output(stdout, stderr)
    except Exception:
        pass
    return (
        f"ERROR: command exceeded {waited}s and was stopped by majordomo, "
        f"not by the shell.\n"
        f"A `timeout` wrapper cannot change this, and some commands have no "
        f"smaller version. If this one needs longer, say so and stop — the "
        f"limit is `brain.agent_command_timeout` and only the user can change "
        f"it." + partial
    )


def _partial_output(stdout: Any, stderr: Any) -> str:
    """What a killed command had printed, labelled as incomplete.

    Decoded and shaped here rather than through ``_format_result``, which opens
    with an exit code this has not got. The labels say *partial* because the
    model must not read a half-written test summary as a finished one.

    **The cap is applied once, to the pair.** Measured: tail-keeping each stream
    separately returned 16,126 characters against a ``MAX_RESULT_CHARS`` of
    8,000, because each half was given the whole budget -- and this path can
    fire repeatedly in one run, once per ``keep_waiting`` no. ``_format_result``
    bounds the joined text and so does this. Bounding the join also decides
    *which* half goes when something has to: ``stderr`` is last, so it is what
    survives, which is the right half of a killed build to keep.
    """
    blocks = []
    for label, raw in (("stdout", stdout), ("stderr", stderr)):
        text = (_decode_output(raw) if isinstance(raw, bytes) else raw or "").strip()
        if text:
            blocks.append(f"{label} before it was stopped:\n{text}")
    return ("\n" + _keep_the_tail("\n".join(blocks))) if blocks else ""


def _keep_the_tail(text: str) -> str:
    """``_truncate``, from the other end. See ``_stopped_on_the_limit``."""
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return f"{TRUNCATION_NOTICE}\n{text[-MAX_RESULT_CHARS:]}"


def _kill_tree(process: subprocess.Popen) -> None:
    """Kill a shell command and everything it started. Never raises.

    The child is a shell, and the thing worth killing is its *grandchild* — the
    compiler, the test runner, `npm`. Killing only the shell leaves that running
    **and holding the pipes**, which is the whole reason the timeout did not
    work.
    """
    try:
        if os.name == "nt":
            # No process groups to signal on Windows; `taskkill /T` walks the
            # tree. Its own output is captured so a failure is silent, and its
            # stdin is closed for the reason `_run_command` closes the
            # command's.
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=10,
            )
        else:
            # Ignored because mypy runs against Windows stubs here, where none
            # of these three exist — which is exactly what the branch is for.
            group = os.getpgid(process.pid)  # type: ignore[attr-defined]
            os.killpg(group, signal.SIGKILL)  # type: ignore[attr-defined]
    except Exception:
        # Best effort by construction: the `process.kill()` below is the
        # fallback, and a command we cannot kill must not also take down the run.
        pass
    try:
        process.kill()
    except Exception:
        pass


def _run_command(
    root: Path,
    command: str,
    timeout: int,
    keep_waiting: Callable[[str], bool] | None = None,
) -> str:
    """Run one shell command with a stated limit. The shared body.

    ``keep_waiting`` is asked, when the limit runs out, whether to go on
    waiting -- see ``_wait_out_the_limit``. ``None`` means nobody can be asked,
    and the command is killed as it always was.

    ── WHY THIS IS NOT ``subprocess.run`` ───────────────────────────────────
    It was, and the limit did not work. ``subprocess.run(shell=True,
    capture_output=True, timeout=N)`` kills the shell on expiry and then calls
    ``communicate()`` again to drain the pipes — which blocks until they close,
    and they are held open by the grandchild nobody killed. Measured on
    2026-10-25, a 20-second sleep against a 2-second limit:

        shell=True, capture_output=True      TimeoutExpired after 20.2s
        shell=True, no capture               TimeoutExpired after  2.0s
        shell=False, capture_output=True     TimeoutExpired after  2.0s

    So the first row — the one this used — reported a timeout *after waiting for
    the command it was supposed to interrupt*. ``COMMAND_TIMEOUT`` has therefore
    never bounded anything that spawns a process, which through ``shell=True``
    is every command: the agent sat through the whole of `npm install` and was
    then told it had exceeded 120 seconds. That is the behaviour the misleading
    message was describing, and the message was the smaller half of the bug.

    ``Popen`` plus an explicit tree kill is the fix. The drain after the kill is
    safe because the pipes are closed by then.
    """
    try:
        process = subprocess.Popen(  # noqa: S602 - shell is the point here
            command,
            shell=True,
            cwd=str(Path(root).resolve()),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            # Nothing can answer a question here. Without this the child
            # inherits *our* stdin, which in `mj chat` is the user's keyboard —
            # so `npx create-vite@latest` asking "Ok to proceed? (y)" either
            # eats what the user is typing at the REPL or blocks until the kill,
            # and the transcript shows neither cause. Closed instead, so an
            # interactive command fails at once with its own prompt in the
            # output, which is diagnostic.
            stdin=subprocess.DEVNULL,
            # Bytes, decoded by `_decode_output` below rather than by
            # `text=True`. This runs *arbitrary* commands, so the codec depends
            # on which program wrote the output: `text=True` assumed the locale
            # and silently mangled `git log`, while forcing UTF-8 would break
            # every Windows-native command instead. See `_decode_output`.
            # POSIX only, and a no-op elsewhere: its own session, so `killpg`
            # can take the whole tree. Windows has no equivalent and
            # `_kill_tree` uses `taskkill /T` there instead.
            start_new_session=os.name != "nt",
        )
    except OSError as exc:
        return f"ERROR: could not run it: {exc}"

    streams, waited = _wait_out_the_limit(process, timeout, keep_waiting)
    if streams is None:
        return _stopped_on_the_limit(process, waited)
    stdout, stderr = streams

    # Decoded here rather than inside `_format_result` so the check below sees
    # the whole of stderr. See `_missed_a_path` for why that is not a detail.
    out, err = _decode_output(stdout), _decode_output(stderr)
    formatted = _format_result(
        subprocess.CompletedProcess(command, process.returncode, out, err)
    )
    if process.returncode != 0 and not _missed_a_path(command, err):
        # **A statement of fact, never a diagnosis**, and that is why it is a
        # second line rather than a wider condition on the hint below.
        #
        # Measured: `npm run dev` in the wrong folder answered `npm ERR!
        # Missing script: "dev"`, which names no path, so the hint below -- the
        # only thing that mentions the working directory -- stayed silent. The
        # model read it as a *file* problem and spent three steps adding a
        # script to a `package.json` that already had one.
        #
        # `_missed_a_path`'s narrowness is right and stays: on a non-zero exit
        # "no such file or directory" is one of the commonest *legitimate*
        # outputs in this workload, and the hint below points somewhere. This
        # one cannot be wrong, because it only says where the command ran --
        # which is the fact that was missing and the one nothing else carried.
        formatted += f"\n(ran in {Path(root).resolve()})"
    if process.returncode != 0 and _missed_a_path(command, err):
        # The `gh auth` pattern: a tool that knows a narrower way in says so
        # itself, after the truncation, on its own line.
        #
        # Its payload is recency, not information. `agent.run`'s seed already
        # names the project directory, and `compact` never folds it away — the
        # measured run had it in context for all sixteen steps. A line attached
        # to the failure gets read; a line sixteen steps above it did not.
        formatted += (
            f"\n(the shell could not find that path. Commands already start "
            f"in {Path(root).resolve()} — a path relative to it needs no "
            f"prefix. To look around, list_files and grep take a path and ask "
            f"nobody.)"
        )
    # Last, and the only one of the three that is not conditional on a non-zero
    # exit — which is the whole point of it. The two notes above answer a
    # failure the model can already see; this one answers `exit code 0` on a
    # command that did nothing, which is the result that read as success and
    # cost a measured session 24 of its 38 steps.
    asked = _wanted_input(out, err, process.returncode)
    if asked:
        formatted += "\n" + WANTED_INPUT.format(asked=asked)
    return formatted


#: Shell wordings for "that path is not there", for the hint ``_run_command``
#: appends. Narrow on purpose, because the obvious phrase misfires constantly:
#: "no such file or directory" on a non-zero exit is one of the commonest
#: *legitimate* outputs in this workload with the working directory entirely
#: innocent — ``gcc``'s missing header, ``npm ci`` with no lockfile, a
#: ``FileNotFoundError`` for a file the task is meant to *create*. On those the
#: hint is not merely noise, it points the model at the wrong thing.
#:
#: So the two cmd.exe strings stand alone: cmd says them only about a path and
#: no toolchain emits them. The generic one is accepted only for a command that
#: opens by changing directory, which is the single case where it means what
#: this hint says it means.
#:
#: The cmd.exe wordings are measured on Windows through
#: ``subprocess.Popen(shell=True)``, the path this module actually uses. The
#: POSIX ones are **not** measured here: ``sh`` is dash on some systems and bash
#: on others and the two word this differently, so both known spellings are
#: listed rather than betting on which a given machine produces.
_PATH_MISS_ALWAYS = (
    "the system cannot find the path specified",
    "the system cannot find the file specified",
    "can't cd to",
)
_PATH_MISS_WHEN_CHANGING_DIRECTORY = ("no such file or directory",)


def _missed_a_path(command: str, stderr: str) -> bool:
    """Did the shell fail because a path was not there?

    Asked of **stderr before truncation**, which is the half that matters.
    ``_format_result`` orders the result ``exit code`` / ``stdout`` / ``stderr``
    and then truncates the join, so stderr is the first thing cut — a command
    with voluminous stdout loses it entirely, which is exactly when a failure is
    hardest to read. The ``gh auth`` hint checks the formatted string and shares
    this latent flaw; this does not copy it, and does not fix it there either.
    """
    lowered = stderr.casefold()
    if any(phrase in lowered for phrase in _PATH_MISS_ALWAYS):
        return True
    if not _starts_by_changing_directory(command):
        return False
    return any(
        phrase in lowered for phrase in _PATH_MISS_WHEN_CHANGING_DIRECTORY
    )


#: Colour and cursor movement, removed before any shape test below.
#:
#: **Measured, and the reason the first version of this detector could not have
#: worked.** ``npx create-next-app@latest --ts --tailwind --app --yes`` with
#: stdin closed writes exactly this to stdout and nothing to stderr::
#:
#:     '\x1b[2K\x1b[1G\x1b[36m?\x1b[39m \x1b[1mWhat is your project named?'
#:     '\x1b[22m \x1b[90m»\x1b[39m \x1b[90mmy-app\x1b[39m\x1b7\x1b8'
#:
#: ``prompts`` colours its question whether or not anything is a terminal, so a
#: pattern anchored on ``?`` at the start of the line never reaches it: the line
#: starts with an erase-line and a cursor-home. I had built the pattern against
#: the *rendering* in a transcript and it matched nothing at all.
#:
#: The second alternative catches the two-character escapes — ``\x1b7`` and
#: ``\x1b8``, save and restore cursor — because they are what this line *ends*
#: with and they are not whitespace, so ``strip()`` leaves them in place.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[][()#%]?[0-9A-Za-z=><]")

#: Question shapes, each a literal some known prompt library emits, matched only
#: in the structural position it emits it in.
#:
#: Every arm is narrow on purpose, because this feeds a refusal: three of these
#: in one run stops a command from running at all (``agent._still_wanting_input``),
#: so a false positive here does not add noise, it blocks real work.
#:
#: Rejected arms, and why — each one was tested against this project's own
#: workload before being dropped:
#:
#: - **A bare trailing colon** (``Project name: ``, ``package name: (majordomo)``,
#:   ``Password:``). Right about every one of those and ruinous in general:
#:   ``hint:``, ``stdout:``, ``stderr:`` and every log line ending in a label
#:   would match. PowerShell's case is covered by its literal above instead.
#: - **``›``, ``│``, ``●``, ``>`` as prompt glyphs.** This project's own chat
#:   prompt is ``you › ``, and that string is in ``README.md`` and in
#:   ``keys.py``'s comments — so these arms would fire when the agent reads this
#:   repository's own files.
#: - **A bare ``»`` anywhere on the line.** Same trap one step along: the
#:   guillemet is in this very table, so ``grep``ing or printing *this file*
#:   would match. It is accepted only as ``\s»\s``, the position ``prompts``
#:   writes it in.
#: - **``✔``, ``✓``, ``√``.** These mark an *answered* prompt. ``create-next-app``
#:   prints ``✔ What is your project named? … my-app`` on a **successful** run,
#:   so matching them would fire the note on every clean scaffold and then refuse
#:   the third legitimate one.
#: - **``Press any key to continue``.** The shape is right and the meaning is
#:   wrong: a ``.bat`` ending in ``pause`` prints it *after doing all of its
#:   work*, and the note below would then say that what came after did not
#:   happen, about a script that had just finished. A wrong note is worse than
#:   a missing one, and on the third such call it would refuse a script that has
#:   been succeeding every time.
_PROMPT_TAIL = re.compile(
    r"""
      ^\?\s+\S                      # prompts / inquirer / enquirer
    | \s»\s                         # prompts' pending-default pointer, in position
    | ^[◆◇]\s+\S                    # @clack/prompts — create-vite, create-astro
    | [(\[][yY]/[nN][)\]]\s*\??$    # "Overwrite? (y/N)" — the classic confirm,
                                    #   and pip's "Proceed (Y/n)?" rides it: the
                                    #   trailing `\??` is what covers the
                                    #   question mark *after* the bracket, so a
                                    #   separate pip arm could never fire.
    | \[Y,N\]\?$                    # cmd.exe `choice` — a comma, not a slash,
                                    #   so the arm above cannot reach it
    """,
    re.VERBOSE,
)


def _last_frame(stream: str) -> str:
    """The text a stream left the cursor sitting on, escapes removed.

    ── AND THIS IS THE PRECISION, NOT THE PATTERN ───────────────────────────
    What makes a prompt a prompt is that it is written **without a terminating
    newline**: the cursor has to stay on the line for the answer that is coming.
    Measured — the real bytes above end in ``\\x1b8``, not in ``\\n``.

    Taking the text *after* the last line break is that fact, rather than a
    separate test of it. Output that ends in a newline has nothing after the
    break, so it answers ``""`` here and never reaches a shape at all. That is
    what keeps every ordinary result out: ``git status --short``'s ``?? file``,
    every test and type-check summary, and — the one that matters, because the
    agent reads source for a living — every file whose contents contain
    ``[y/N]``, which includes ``agent.py``'s own docstrings.

    I had this as an explicit ``stream.endswith(("\\n", "\\r"))`` guard as well,
    called it the load-bearing half, and the canary pass disagreed: disabling it
    changed nothing, because the two say the same thing and this one says it
    first. One spelling of the rule, in the place that enforces it.

    The ``\\r`` split is a second, unrelated job: a progress display redraws one
    physical line dozens of times, so the whole of it is "the last line" and
    without this the text tested is a stale frame from the middle of an install.
    """
    return _ANSI.sub("", stream).split("\n")[-1].split("\r")[-1].strip()


def _ends_mid_prompt(stream: str) -> str:
    """The question this stream stopped in the middle of, or "".

    The trailing-newline rule lives in ``_last_frame``, which this rests on.
    """
    line = _last_frame(stream) if stream else ""
    return line if line and _PROMPT_TAIL.search(line) else ""


def _wanted_input(out: str, err: str, returncode: int) -> str:
    """The unanswered question a command ended on, or "".

    Asked of the **decoded but untruncated** streams, separately, at the point
    ``_missed_a_path`` is asked and for the same reason it records:
    ``_format_result`` appends stdout before stderr, strips both, and truncates
    the join — so by the time there is a formatted result, the ordering, the
    trailing newline *and* the tail itself may all be gone.

    ── WHY A ZERO EXIT IS REQUIRED ──────────────────────────────────────────
    Not as detection: the measured command exited **0**, so the exit code
    cannot find this. It is required because of who needs telling. On a
    non-zero exit the result already leads with ``exit code 1`` and the model
    treats it as a failure; the case this exists for is the one where the
    result says ``exit code 0`` and the model reads success. Requiring it
    halves what a false positive can reach, over output the model was already
    handling correctly.

    ── AND WHAT THAT RULED OUT ──────────────────────────────────────────────
    A fourth arm was planned and dropped: the literal runtime messages a program
    emits *after* its prompt — python's ``EOFError: EOF when reading a line``
    and PowerShell's ``Supply values for the following parameters`` — which are
    the only honest way to catch a program that asks and then throws, since the
    question is then not the last thing on the stream.

    Measured, both exit **non-zero**: ``python -c "input('? Pick one')"`` with
    stdin closed returns 1. So the zero-exit requirement above rules the whole
    arm out by construction, and it would have been a guard no canary could
    ever fail — which is worse than no guard. It is also unnecessary: those two
    results say ``EOFError`` in as many words, on a non-zero exit, which is
    already the case the model reads correctly.
    """
    if returncode != 0:
        return ""
    return _ends_mid_prompt(out) or _ends_mid_prompt(err)


#: Appended when a command stopped on a question. ``WANTED_INPUT_HEAD`` is the
#: stable head, so ``agent._still_wanting_input`` can recognise one of these
#: coming back out of a step — including out of a *saved* conversation on a
#: resume, which is why the fact lives in the text rather than on the ``Step``.
#:
#: A **statement of fact, not a diagnosis**, by the rule the ``(ran in …)`` line
#: records: it says the program asked and that whatever came after the question
#: did not happen. It does not say the command achieved nothing — a program may
#: ask half way through real work, and that claim would be wrong exactly where
#: the stakes are highest.
#:
#: It keeps its redirect, unlike the refusal in ``agent.py`` that counts these.
#: A note is not a refusal, so ``agent.SYSTEM``'s rule about what to do with one
#: does not reach it, and on a *first* occurrence "write the files yourself" is
#: the right next move.
WANTED_INPUT = (
    "(this program asked a question — {asked!r} — and nothing here can answer "
    "one: commands run with no input attached. Whatever it would have done "
    "after that question did not happen. Pass the answer as an argument or a "
    "flag, write the files yourself — write_file creates parent directories — "
    "or use ask_user to have the user run it in their own terminal.)"
)
WANTED_INPUT_HEAD = WANTED_INPUT.split("{")[0]


def program_in(command: str) -> str:
    """The one program a command line runs, or "" if it is not one program.

    A public name for ``_one_program``, which ``agent.py`` needs in order to ask
    whether two commands are the same program. Exported rather than reached for
    directly, because nothing in ``agent.py`` reads a private from this module
    and the first one to do it should have to justify itself.
    """
    return _one_program(command)


def asking_key(command: str) -> str:
    """What ``agent`` counts unanswered questions against, or "".

    ``program_in`` is the wrong key for that one job, and ``npx`` is why.
    Measured, after two ``npx create-next-app`` prompts on a Node project::

        npx tsc --noEmit                   refused
        npx vitest run                     refused
        npx eslint . --max-warnings 0      refused
        npx playwright test                refused

    None of those asks a question, so none of them was ever *counted* — and all
    of them were *refused*, because the refusal applied the budget to the
    current call by program alone. The run lost typecheck, lint and tests for
    the rest of its life, and since the refusal is ``ERROR``-prefixed every
    attempt fed ``_is_unproductive`` and walked it toward ``stuck``. ``npx`` is
    the one program name that is simultaneously every interactive scaffolder and
    every non-interactive tool in the ecosystem.

    So: the program **and the first argument that is not a flag**, which for a
    runner is the package it runs. ``program_in``'s rules all still apply first
    — a leading ``cd`` is dropped, a chained line answers ``""`` — so varying
    the directory or the flags still does not escape the budget, which is the
    hole the budget was written for::

        npx create-next-app@latest site --yes   ->  "npx create-next-app@latest"
        npx --yes create-next-app@latest site   ->  "npx create-next-app@latest"
        npx tsc --noEmit                        ->  "npx tsc"

    What it gives up is carry-over between *packages*: ``npx create-vite`` gets
    one attempt of its own after ``npx create-next-app`` has spent the budget.
    That is the right side of the trade — it costs one step, where the program
    key costs every verification command the run has — and it is what makes
    ``STILL_WANTING_INPUT``'s claim that *"the next attempt would stop at the
    same one"* true, which it was not before.

    A program with no non-flag argument keys on itself, so ``npm init`` and a
    bare ``npx`` behave as they did.
    """
    program = _one_program(command)
    if not program:
        return ""
    clauses = _clauses(command)
    if clauses and _starts_by_changing_directory(clauses[0]):
        clauses = clauses[1:]
    for token in clauses[0].split()[1:]:
        if token[:1] not in ("-", "/"):
            return f"{program} {token}"
    return program


def _argv(args, program: str) -> list[str] | str:
    """Model-supplied arguments as a clean argv, or an ERROR string.

    Says what it wants rather than guessing, the same policy ``write_file`` takes
    with a non-string body — except for two coercions that are unambiguous and
    which models get wrong constantly:

    - a leading literal copy of the program's own name — ``"git"`` for the git
      tool, ``"gh"`` for the github one — is **stripped**, because the model will
      send it about half the time and the alternative is an error the user has
      to read;
    - an ``int`` element becomes ``str(5)``, which has exactly one sensible
      reading, unlike joining a list of lines.

    A bare string is *not* split. ``shlex.split`` would re-guess the quoting the
    list exists to remove, and quoting is unresolvable across the three shells
    this project has to live with — see ``cli._shell_quote``.
    """
    if isinstance(args, str):
        return (
            "ERROR: `args` must be a list of separate arguments, not one "
            'string — send ["log", "--oneline"] rather than "log --oneline"'
        )
    if not isinstance(args, (list, tuple)):
        return (
            f"ERROR: `args` must be a list of strings, not "
            f"{type(args).__name__}"
        )

    argv = [str(item) for item in args if str(item) != ""]
    if argv and argv[0] == program:
        argv = argv[1:]
    if not argv:
        return f"ERROR: no arguments given — what should {program} do?"
    return argv


def repaired_arguments(name: str, arguments: dict) -> dict:
    """``arguments``, with a misplaced list put under the key it belongs to.

    Two shapes, both measured, both with one reading. The second is the mirror
    of the first and arrived in the same conversation::

        ["search", "repos", "x"]              -> {"args": [...]}
        {"args": {"args": ["search", ...]}}   -> {"args": [...]}

    The double wrap cost a step: the model sent it, got
    ``args must be a list of strings, not dict``, and retried correctly. A
    correct retry is the good case and it is still a step spent learning
    nothing, on a payload whose intent nobody could mistake.


    ``llm._parse_tool_calls`` hands back ``{"__not_object__": [...]}`` for a
    payload that was valid JSON and not an object. For the two tools that take a
    single array -- ``git`` and ``github`` -- that has **exactly one reading**,
    which is the bar ``_argv``'s docstring already sets for its own coercions:
    "exactly one sensible reading, unlike joining a list of lines".

    Deliberately narrow on both sides. One property, and it must be an array: a
    tool with two parameters has no unambiguous slot for a loose list, and
    guessing one would be the opposite of this project's policy of saying what
    it wants. Anything it cannot place comes back unchanged, and ``agent``
    answers with the accurate error.

    Lives here rather than in ``llm`` because it needs ``TOOLS``, and transport
    does not know about tools -- an import edge worth keeping absent.
    """
    if len(arguments) != 1:
        return arguments
    sent, value = next(iter(arguments.items()))

    # The double wrap: the key is already right and the value is the whole
    # arguments object again. Unwrapped before the type check below, so it joins
    # the one path -- and only when the inner key is the same one, because
    # `{"args": {"path": [...]}}` is a model saying two different things and is
    # not something to pick a winner from.
    if (
        sent != "__not_object__"
        and isinstance(value, dict)
        and set(value) == {sent}
        and isinstance(value[sent], (list, tuple))
    ):
        value = value[sent]
    elif sent != "__not_object__":
        return arguments

    if not isinstance(value, (list, tuple)):
        return arguments

    tool = TOOLS.get(name)
    properties = (tool.parameters.get("properties") or {}) if tool else {}
    if len(properties) != 1:
        return arguments
    key, spec = next(iter(properties.items()))
    if spec.get("type") != "array":
        return arguments
    return {key: list(value)}


#: Prepended to the result when ``repaired_arguments`` placed a bare list.
#:
#: Said in the *result* rather than by refusing the call, because the call is
#: unambiguous and refusing it would spend a step to teach a spelling. It does
#: not begin with ``ERROR``, so ``agent._is_unproductive`` counts the step as
#: the progress it is.
REPAIRED_NOTE = (
    "(note: your arguments arrived as a bare list; they were read as "
    '{{"{key}": [...]}}. Send a JSON object next time.)'
)

#: The same, for the double wrap. Two notes rather than one vaguer one, for the
#: reason ``llm._parse_tool_calls`` records about its two sentinels: a message
#: that describes the wrong fault sends the model round in circles fixing it.
#: ``agent._run_one`` picks between them from the sentinel it can still see.
REWRAPPED_NOTE = (
    '(note: your arguments arrived as {{"{key}": {{"{key}": [...]}}}} — one '
    'wrap too many; they were read as {{"{key}": [...]}}.)'
)


def _refuse_sensitive_argument(argv: list[str]) -> str:
    """"ERROR: ..." if any argument names a credential file, else "".

    ``git show HEAD:.env`` and ``git log -p -- .env`` both print a file the
    denylist refuses outright, so the denylist has to reach in here too. Checked
    on the *last path-looking segment* of each argument, because git spells the
    same file three ways: ``.env``, ``HEAD:.env``, ``-- .env``.

    This does not catch a bare ``git log -p`` over a repository whose history
    contains a ``.env`` — nothing short of scanning the output would, and
    scanning output cannot be done safely. That case is covered by ``-p`` being
    gated instead.
    """
    for item in argv:
        candidate = item.split(":")[-1]
        if not candidate or candidate.startswith("-"):
            continue
        if is_sensitive(Path(candidate)):
            return (
                f"ERROR: {item!r} names a credential file, which cannot be read "
                f"through git any more than through read_file — a read means the "
                f"contents reach a model provider. Ask the user what is "
                f"configured there instead."
            )
    return ""


def _refuse_force_push(argv: list[str]) -> str:
    """"ERROR: ..." for a force push, else "".

    Scoped to ``push`` deliberately: ``git clean -f``, ``branch -f``,
    ``checkout -f`` and ``tag -f`` all exist, are local, and are ordinary gated
    writes rather than refusals.

    ``--force-with-lease`` and ``--force-if-includes`` are **allowed** (still
    gated). They are the safe form — they fail rather than clobber when the
    remote has moved — so refusing them would push the model toward plain
    ``--force``, which is the opposite of the intent. Note that a substring test
    for ``"--force"`` catches the lease form; that is the over-eager detector
    this project keeps writing, pre-loaded, which is why the match is on whole
    tokens.

    A known gap, stated rather than half-caught: ``git push origin +main`` is a
    force push written as a refspec. Catching it means parsing every non-option
    argument as a refspec without reimplementing ``git check-ref-format``, and a
    detector that cannot be stated precisely is worse than a documented gap. The
    gate still shows the whole argv and a human still says yes.
    """
    if not argv or argv[0] != "push":
        return ""

    for item in argv[1:]:
        long_form = item.split("=")[0]
        if long_form in ("--force-with-lease", "--force-if-includes"):
            continue
        if item == "--force" or (
            item.startswith("-")
            and not item.startswith("--")
            and "f" in item[1:]          # the cluster form: -f, -qf, -fu
        ):
            return (
                "ERROR: force-pushing is refused by this tool and will be "
                "refused every time — it can destroy commits that exist only on "
                "the remote, which nothing here can undo. Use "
                "`--force-with-lease` if the history genuinely needs replacing, "
                "or stop and ask the user to run it themselves."
            )
    return ""


def _refuse_foreign_repo(root: Path) -> str:
    """"ERROR: ..." if the repository is not at or below the project root.

    ``cwd=root`` is not the same as "the repository is the root": git walks
    *upward* looking for a ``.git``, so running in a subdirectory of a checkout —
    or in a plain folder that happens to sit inside one — operates on the parent
    repository. ``git log -p`` there would print files from outside the project
    root, which is exactly the confinement ``within`` exists to enforce.

    This matters more than it looks because ``chat.run_agent`` calls
    ``agent.run`` with no ``root=``, so the root defaults to the working
    directory of the ``mj`` process — arbitrary under the tray or the scheduled
    trigger.

    Not being in a repository at all is **not** refused: ``git init`` and
    ``git status`` both have useful things to say there, and git's own message is
    clearer than anything written here.

    Cached per root, because this runs *before every git call* and otherwise
    makes ``git status`` cost two processes. Where the repository is cannot
    change under a single agent run without someone moving a ``.git`` directory
    mid-task, and the short timeout is because ``rev-parse`` is a local lookup —
    the full 120s belongs to the command the user actually asked for.
    """
    resolved = Path(root).resolve()
    if resolved in _TOPLEVEL_CACHE:
        return _TOPLEVEL_CACHE[resolved]

    verdict = _check_toplevel(resolved)
    _TOPLEVEL_CACHE[resolved] = verdict
    return verdict


#: Memoised ``_refuse_foreign_repo`` answers, keyed by resolved root.
_TOPLEVEL_CACHE: dict[Path, str] = {}

#: Long enough for a local object lookup, short enough not to double the cost of
#: every git call when something is wrong.
_REV_PARSE_TIMEOUT = 15


def _check_toplevel(root: Path) -> str:
    try:
        found = _run(
            ["git", "rev-parse", "--show-toplevel"], root, _REV_PARSE_TIMEOUT
        )
    except (ExecutableMissing, subprocess.TimeoutExpired, OSError):
        # Let the real call report it, so the message is about the real command.
        return ""

    if found.returncode != 0:
        return ""   # not a repository; git will say so more clearly

    toplevel = Path((found.stdout or "").strip())
    if not toplevel.name or within(Path(root).resolve(), toplevel):
        return ""

    return (
        f"ERROR: the git repository here is {toplevel}, which is outside the "
        f"project directory ({Path(root).resolve()}). git operations on it would "
        f"reach files the project does not contain. Ask the user if this is what "
        f"they meant."
    )


def git(root: Path, args=None, **_ignored) -> str:
    """Run git in the project repository. See ``_git_needs_approval`` for gating."""
    # The same refusals the gate consulted, so the two cannot disagree about
    # what is refusable. See `_git_reject` for the leading-option rule and why
    # these run before anyone is asked for permission.
    refusal = _git_reject(args) or _refuse_foreign_repo(root)
    if refusal:
        return refusal

    argv = _argv(args, "git")

    try:
        result = _run(["git", *argv], root, COMMAND_TIMEOUT)
    except ExecutableMissing:
        return "ERROR: git is not on PATH. Ask the user to install it."
    except subprocess.TimeoutExpired:
        return f"ERROR: git exceeded {COMMAND_TIMEOUT}s and was stopped"
    except OSError as exc:
        return f"ERROR: could not run git: {exc}"

    formatted = _format_result(result)
    if was_truncated(formatted):
        # `_truncate`'s own advice — "a line range, a tighter pattern" — is
        # vocabulary from `read_file` and `grep`, and means nothing to a model
        # looking at a diff. 8,000 characters is roughly a hundred lines, so this
        # fires constantly on `diff` and `log -p`; naming the git-shaped way out
        # is the difference between adapting and guessing.
        formatted += (
            "\n(For git, narrow it with --stat, `-- <path>` to one file, "
            "or -n to fewer commits.)"
        )
    return formatted


def github(root: Path, args=None, **_ignored) -> str:
    """Work with GitHub through ``gh``. See ``_gh_needs_approval`` for gating."""
    refusal = _gh_reject(args)
    if refusal:
        return refusal

    argv = _argv(args, "gh")

    try:
        result = _run(["gh", *argv], root, NETWORK_TIMEOUT)
    except ExecutableMissing:
        # Deliberately distinct from "not logged in". One message for both sends
        # the model round in circles trying to fix the wrong thing — the lesson
        # `read_file`'s per-failure messages were written to record.
        return (
            "ERROR: the gh CLI is not on PATH. Ask the user to install it from "
            "cli.github.com — nothing here can reach GitHub without it."
        )
    except subprocess.TimeoutExpired:
        # The one error in this project that is **not** safe to retry. Every
        # other ERROR string means "that did not happen, try again"; a timed-out
        # `pr create` may well have succeeded, and a retry opens a second pull
        # request. Say so, because nothing else in the vocabulary does.
        return (
            f"ERROR: gh did not answer within {NETWORK_TIMEOUT}s, and the "
            f"outcome is UNKNOWN — if this was creating or commenting on "
            f"something, it may have succeeded. Do not retry it. Check with "
            f"`pr view` or `issue view`, or tell the user to look."
        )
    except OSError as exc:
        return f"ERROR: could not run gh: {exc}"

    formatted = _format_result(result)
    if result.returncode != 0 and "gh auth login" in formatted:
        formatted += (
            "\n(gh is installed but not authenticated — the user needs to run "
            "`gh auth login`. Nothing here can do that for them.)"
        )
    return formatted


#: Annotated because the values have different signatures, so an unannotated
#: dict infers a union a checker cannot call — `agent._run_one` does
#: `HANDLERS[call.name](project, **call.arguments)` and the arguments come from
#: a model, which is exactly why the `TypeError` around it exists.
HANDLERS: dict[str, Callable[..., str]] = {
    "read_file": read_file,
    "list_files": list_files,
    "grep": grep,
    "write_file": write_file,
    "edit_file": edit_file,
    "delete_file": delete_file,
    "run_command": run_command,
    "git": git,
    "github": github,
    "ask_user": ask_user,
    "progress": progress,
    "system_info": system_info,
}


def as_text(value) -> str:
    """A model-supplied argument as text, whatever the model actually sent.

    The schema says these are strings; a model may send a list of lines anyway.
    This runs in the confirmation prompt, *before* the tool handler gets a
    chance to refuse the call — so an unchecked ``.splitlines()`` here took down
    the whole run and discarded its trail, over a preview. Nothing in here can
    raise. The handler still refuses the call properly and tells the model what
    was wrong, which is the part that helps it recover.

    """
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(as_text(item) for item in value)
    return str(value)


#: Lines shown per side of an edit before eliding. Small enough to read at a
#: glance, which is the only way a confirmation prompt actually gets read.
EDIT_PREVIEW_LINES = 8


def _edit_preview(old: str, new: str) -> list[str]:
    """Render an edit as the part that actually changes.

    Showing the first N lines of each side is wrong when they share a prefix —
    an append produces two blocks that look identical, the change falls off the
    bottom, and you approve a no-op that isn't one. That happened: an edit
    adding a whole function previewed as three unchanged lines.

    So trim the common prefix and suffix first, spend the budget on the
    difference, and always say when something was elided. A gate that hides
    what it is gating is worse than no gate — it manufactures confidence.
    """
    before, after = old.splitlines(), new.splitlines()

    head = 0
    while head < len(before) and head < len(after) and before[head] == after[head]:
        head += 1

    tail = 0
    while (
        tail < len(before) - head
        and tail < len(after) - head
        and before[-1 - tail] == after[-1 - tail]
    ):
        tail += 1

    removed = before[head : len(before) - tail]
    added = after[head : len(after) - tail]

    lines: list[str] = []
    if head:
        lines.append(f"  {head} unchanged line(s)")
    for marker, block in (("-", removed), ("+", added)):
        for line in block[:EDIT_PREVIEW_LINES]:
            lines.append(f"{marker} {line}")
        if len(block) > EDIT_PREVIEW_LINES:
            lines.append(f"{marker} … {len(block) - EDIT_PREVIEW_LINES} more line(s)")
    if tail:
        lines.append(f"  {tail} unchanged line(s)")

    if not removed and not added:
        # Whitespace-only, or a genuine no-op. Either way, say so rather than
        # printing nothing and leaving the prompt looking like a bug.
        lines.append("  (no visible change — whitespace only)")
    return lines


# ---------------------------------------------------------------------------
# Previewing a call, for the confirmation gate
#
# Lives here rather than in ``cli`` because it is a property of the *call*, not
# of the terminal. It used to be a second ``name ==`` chain inside
# ``confirm_action``, which meant every new tool needed branches in two files
# and in two different modules — and the rule a preview exists to serve belongs
# next to the tools it describes: **a gate that hides what it is gating is worse
# than no gate, because it manufactures confidence.**
#
# ``cli`` still adds the indentation. Nothing here decides what a terminal looks
# like.
# ---------------------------------------------------------------------------

#: Lines of a file or a posted body to show before eliding. One number, where
#: there used to be two that disagreed for no recorded reason — ``write_file``
#: had an inline 12 and an edit had 8.
PREVIEW_LINES = 12


def _elide(lines: list[str], limit: int = PREVIEW_LINES, marker: str = "| ") -> list[str]:
    """At most ``limit`` lines, and always say when something was left out."""
    shown = [f"{marker}{line}" for line in lines[:limit]]
    if len(lines) > limit:
        shown.append(f"{marker}… {len(lines) - limit} more line(s)")
    return shown


def _preview_write(arguments: dict) -> list[str]:
    return _elide(as_text(arguments.get("content")).splitlines())


def _preview_edit(arguments: dict) -> list[str]:
    return _edit_preview(
        as_text(arguments.get("old")), as_text(arguments.get("new"))
    )


#: Flags whose value is prose a human needs to read before it is published.
_GH_BODY_FLAGS = ("--body", "-b", "--title", "-t", "--comment")


def _preview_github(arguments: dict) -> list[str]:
    """Show the text a gh call would publish, before it publishes it.

    The same rule ``write_file`` gets, for a sharper reason. A file you can fix;
    a comment posted under your name on somebody else's pull request you cannot
    un-post. Approving text you have not seen is not approval.
    """
    argv = _argv(arguments.get("args"), "gh")
    if isinstance(argv, str):
        return []

    lines: list[str] = []
    for index, item in enumerate(argv):
        flag, _, inline = item.partition("=")
        if flag not in _GH_BODY_FLAGS:
            continue
        value = inline or (argv[index + 1] if index + 1 < len(argv) else "")
        if not value:
            continue
        lines.append(f"{flag}:")
        lines.extend(_elide(value.splitlines()))
    return lines


#: name -> what else to show at the gate. Absent means the one-liner is enough.
_PREVIEWS: dict[str, Callable[[dict], list[str]]] = {
    "write_file": _preview_write,
    "edit_file": _preview_edit,
    "github": _preview_github,
}


def preview_call(name: str, arguments: dict) -> list[str]:
    """Extra lines for the confirmation prompt, beyond ``describe_call``.

    Never raises. This runs *before* the handler, on arguments a model supplied
    and nothing has validated — the hazard ``as_text`` was written for, where an
    unchecked ``.splitlines()`` could take down a run over a preview. A gate that
    crashes is worse than one that shows less.
    """
    builder = _PREVIEWS.get(name)
    if builder is None:
        return []
    try:
        return builder(arguments)
    except Exception:  # pragma: no cover - defensive, and deliberately broad
        return ["(could not preview these arguments)"]


def describe_call(name: str, arguments: dict) -> str:
    """One line for the confirmation prompt. What you are about to approve.

    Deliberately shows the *content* for a write and the whole command for a
    run — approving something you cannot see is not approval.
    """
    if name == "write_file":
        content = as_text(arguments.get("content"))
        return f"write {arguments.get('path')} ({len(content)} chars)"
    if name == "edit_file":
        old = as_text(arguments.get("old")).strip().splitlines()
        first = old[0][:60] if old else ""
        return f"edit {arguments.get('path')} — replace {first!r}…"
    if name == "delete_file":
        return f"delete {arguments.get('path')}"
    if name == "run_command":
        # The directory is part of what is being approved, so it is part of what
        # is shown. Only when there is one: "(in .)" on every ordinary command
        # would be noise, and the seed already names the project directory.
        where = as_text(arguments.get("directory")).strip()
        return f"run: {arguments.get('command')}" + (f"  (in {where})" if where else "")
    # The three read tools had no branch, so they fell through to the generic
    # repr at the bottom — which made `· read_file(path='…')` the most frequent
    # path-bearing line in the product and the least readable. They are never
    # gated, so this only ever reads as an announcement.
    if name == "read_file":
        # With the window, when there is one. Without it, two reads of one
        # file at different offsets render as the same line — which is how
        # six legitimate pages of a long file came to read as a loop, to me as
        # much as to the user.
        return f"read {arguments.get('path')}{_window_label(arguments)}"
    if name == "list_files":
        return f"list {arguments.get('directory') or '.'}"
    if name == "progress":
        # A branch rather than the generic repr at the bottom, for the reason
        # the three read tools got theirs: this line is about to be one of the
        # most frequent in the product, and `progress(step=2, state='done')` is
        # the least readable way to say it.
        state = as_text(arguments.get("state")).strip() or "done"
        return f"step {arguments.get('step')} {state}"
    if name == "grep":
        where = arguments.get("directory") or "."
        return f"grep {arguments.get('pattern')!r} in {where}"
    if name in ("git", "github"):
        # The normalised argv, so what is shown is what will run — a stripped
        # leading "git" or a coerced number must not make the two differ.
        program = "git" if name == "git" else "gh"
        argv = _argv(arguments.get("args"), program)
        if isinstance(argv, str):
            return f"{program} (bad arguments)"
        return f"run: {program} " + " ".join(
            _quote_for_display(item) for item in argv
        )
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in arguments.items())})"


def _quote_for_display(item: str) -> str:
    """Quote an argv element only when it would otherwise read as two.

    Display only — nothing here is handed to a shell, because these tools do not
    use one. A commit message has to look like one argument at the gate, or
    `commit -m Fix the parser` reads as four files.
    """
    return f'"{item}"' if (not item or " " in item or '"' in item) else item

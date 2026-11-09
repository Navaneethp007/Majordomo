"""Tests for the brain client. All HTTP mocked."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from unittest import mock

import httpx
import pytest

from majordomo import config as config_module, llm
from majordomo.llm import LLMError, MissingApiKey

BRAIN = config_module.build(config_module.DEFAULTS).brain

#: The retry tests care about one model in isolation. Turning the fallback
#: off is a supported configuration, so they exercise the real entry point
#: rather than a wrapper that existed only for them.
NO_FALLBACK = replace(BRAIN, fallback_model="")

#: A brain whose fallback inherits the primary's endpoint and key — one account,
#: which is what the cap-skipping rule is actually about.
#:
#: The shipped defaults put the fallback on NVIDIA's own endpoint, so "the cap
#: is shared, do not try the fallback" and "the fallback is on another account,
#: do try it" are now two different tests. This is the first of them.
SAME_ACCOUNT = replace(
    BRAIN, fallback_provider="", fallback_base_url="", fallback_api_key_env=""
)
MSG = [{"role": "user", "content": "hi"}]


def both_keys(monkeypatch):
    """Key both legs, for a test whose point is that the fallback leg *runs*.

    ``conftest.isolated_api_keys`` scrubs ``OPENROUTER_API_KEY`` **and**
    ``NVIDIA_API_KEY``, so under the shipped cross-provider defaults a fallback
    leg with no key counts as *not configured* and is never attempted. That is
    the right production behaviour and it silently empties any test that meant
    to exercise the second leg.

    **Deliberately different values.** ``config.same_account`` treats one shared
    secret at two hosts as one issuer — a proxy, not a second account — so two
    legs both holding ``"k"`` would be judged the same pool and the fallback
    skipped, which is the opposite of what these tests want.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "fallback-key")


def response(payload, status=200):
    r = mock.MagicMock()
    r.is_success = 200 <= status < 300
    r.status_code = status
    r.text = "body"
    r.json.return_value = payload
    return r


def test_missing_key_raises_and_names_the_env_var(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(MissingApiKey) as exc:
        llm.complete(MSG, BRAIN, "some/model")
    assert "OPENROUTER_API_KEY" in str(exc.value)


# ---------------------------------------------------------------------------
# Keyless endpoints
#
# `base_url` was always configurable, so the docs offered an Ollama config —
# but every request demanded a key first, so that config could never have run.
# An empty `api_key_env` is the spelling for "this endpoint wants no key".
# ---------------------------------------------------------------------------

KEYLESS = replace(BRAIN, api_key_env="", base_url="http://localhost:11434/v1")


def test_an_empty_key_env_sends_no_authorization_header(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    seen = {}

    def capture(url, headers=None, **kwargs):
        seen["url"] = url
        seen["headers"] = headers
        return response({"choices": [{"message": {"content": "local"}}]})

    monkeypatch.setattr(llm, "_post", capture)

    assert llm.complete(MSG, KEYLESS, "llama3.2") == "local"
    # Absent, not empty: a server that rejects `Bearer ` with nothing after it
    # is worse than one that never saw the header.
    assert "Authorization" not in seen["headers"]
    assert seen["url"].startswith("http://localhost:11434/v1")


def test_mj_config_reports_a_keyless_setup_as_needing_no_key(monkeypatch, capsys):
    """Not "NOT SET": there is no variable, and nothing is missing."""
    from majordomo import cli, paths
    import yaml

    paths.ensure_home()
    paths.default_config_path().write_text(
        yaml.safe_dump({"brain": {"api_key_env": "", "provider": "ollama"}}),
        encoding="utf-8",
    )

    cli.main(["config"])
    out = capsys.readouterr().out

    assert "none needed" in out
    # Scoped to the brain key, which is what this test is about. It used to
    # assert "NOT SET" appeared *nowhere* in the output, which was the same
    # claim only while `mj config` printed one section — the voice section
    # legitimately reports an unset NVIDIA_API_KEY as NOT SET. A global
    # negative over a report that grows sections is a test that keeps breaking
    # for reasons unrelated to its name.
    brain_lines = out.split("Speech:")[0]
    assert "NOT SET" not in brain_lines


def test_a_named_but_unset_variable_still_raises(monkeypatch):
    """Naming a variable is a promise that it holds something."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(MissingApiKey):
        llm.complete(MSG, BRAIN, "some/model")


# ---------------------------------------------------------------------------
# Naming the knob on a permanent failure
#
# The failure this project is most likely to hand someone is a shipped default
# going stale: the defaults are OpenRouter *free* ids, and free ids appear and
# vanish. That arrived as a wall of JSON naming a model id, with nothing to say
# the id is a config value, which role used it, or that `mj config` exists — so
# the most probable failure read like a bug in the tool.
# ---------------------------------------------------------------------------

def _responder(status, body, monkeypatch):
    def post(url, headers=None, **_kwargs):
        r = mock.MagicMock()
        r.is_success = 200 <= status < 300
        r.status_code = status
        r.text = body
        r.headers = {}
        import json

        r.json.return_value = json.loads(body)
        return r

    monkeypatch.setattr(llm, "_post", post)


def test_a_vanished_model_names_the_role_and_the_file(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    _responder(404, '{"error":{"message":"No endpoints found","code":404}}', monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, BRAIN, BRAIN.chat_model)

    text = str(exc.value)
    assert "brain.chat_model" in text
    assert "mj ask, mj chat" in text   # the role's purpose, not just its name
    assert "mj config" in text         # how to find the file and the other roles


def test_every_role_using_the_model_is_named(monkeypatch):
    """Pointing all six roles at one model is the normal local setup, and each
    one is a separate line to change."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    brain = replace(
        BRAIN, worker_model="one/model", chat_model="one/model", fallback_model=""
    )
    _responder(404, '{"error":{"message":"gone","code":404}}', monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, brain, "one/model")

    text = str(exc.value)
    assert "brain.worker_model" in text
    assert "brain.chat_model" in text


def test_a_transient_failure_gets_no_config_advice(monkeypatch):
    """A busy provider has nothing to do with your models, and telling someone to
    edit them because a pool was briefly full is worse than saying nothing."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    _responder(503, '{"error":{"message":"busy"}}', monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, NO_FALLBACK, "some/model")

    assert "mj config" not in str(exc.value)
    assert "brain." not in str(exc.value)


def test_a_transport_failure_gets_no_config_advice(monkeypatch):
    """No status at all — a DNS or TLS failure says nothing about configuration."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")

    def boom(*_args, **_kwargs):
        raise httpx.ConnectError("no route to host")

    monkeypatch.setattr(llm, "_post", boom)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, NO_FALLBACK, "some/model")

    assert "mj config" not in str(exc.value)


def test_a_rejected_key_points_at_the_env_var_not_the_models(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-wrong")
    _responder(401, '{"error":{"message":"No auth credentials","code":401}}', monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, NO_FALLBACK, "some/model")

    text = str(exc.value)
    assert "OPENROUTER_API_KEY" in text
    assert ".env" in text
    assert "brain.chat_model" not in text  # not a model problem


def test_a_401_on_a_keyless_config_does_not_name_a_blank_variable(monkeypatch):
    """A keyless 401 is a disagreement, not a missing key.

    The config says this endpoint wants no auth and the server says otherwise, so
    "check  in ~/.majordomo/.env" — with nothing where the variable should be —
    was both ungrammatical and the wrong advice. Reachable via LM Studio with auth
    turned on, or a hosted base_url left behind when api_key_env was blanked.
    """
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    brain = replace(BRAIN, api_key_env="", fallback_model="")
    _responder(401, '{"error":{"message":"No auth credentials","code":401}}', monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, brain, brain.chat_model)

    text = str(exc.value)
    assert "Check  in" not in text            # the blank
    assert "brain.api_key_env` is empty" in text
    assert "base_url" in text                  # the other thing it could be


def test_the_advice_names_no_config_path(monkeypatch):
    """`brain` does not carry where it was loaded from, so printing the default
    location told anyone using `--config other.yml` to edit the wrong file."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    _responder(404, '{"error":{"message":"gone","code":404}}', monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, replace(BRAIN, fallback_model=""), BRAIN.chat_model)

    text = str(exc.value)
    assert "config.yml" not in text
    assert "mj config" in text  # which does know, and prints it


def test_a_permanent_error_wearing_a_200_still_gets_advice(monkeypatch):
    """A failure in a 200's body is still that failure — it must classify by the
    envelope's own code, not the status it arrived wearing."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    _responder(200, '{"error":{"message":"No endpoints found","code":404}}', monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, replace(BRAIN, fallback_model=""), BRAIN.chat_model)

    assert "brain.chat_model" in str(exc.value)


def test_the_role_table_is_the_one_in_config():
    """Read backwards from `brain`, so there is no second copy to drift."""
    from majordomo.config import MODEL_ROLES

    fields = {field for _label, field, _purpose in MODEL_ROLES}
    assert fields <= set(BRAIN.__dataclass_fields__)

    # Every role pointing at an id is named, because every one is a line to
    # edit. Constructed rather than read off the shipped defaults: `fuser` and
    # `fallback` used to be the same id and this assertion rode on that
    # coincidence, so moving the fallback to NVIDIA's own spelling broke a test
    # about `_roles_using` for a reason that had nothing to do with it.
    shared = replace(BRAIN, fuser_model="vendor/both", fallback_model="vendor/both")
    assert [f for _l, f, _p in llm._roles_using(shared, "vendor/both")] == [
        "fuser_model",
        "fallback_model",
    ]
    assert llm._roles_using(BRAIN, "nothing/points/here") == []

    # An unset role must not match every model that happens to be "".
    blank = replace(BRAIN, agent_model="", fallback_model="")
    assert llm._roles_using(blank, "") == []


def test_a_daily_cap_on_the_fallback_keeps_its_own_sentence(monkeypatch):
    """It was wrapped in "X failed; fallback also failed", which buried the one
    message that says when it comes back."""
    both_keys(monkeypatch)
    calls = []

    def post(url, headers=None, json=None, **_kwargs):
        calls.append(json["model"])
        r = mock.MagicMock()
        r.headers = {}
        if len(calls) == 1:
            r.is_success = False
            r.status_code = 404
            r.text = '{"error":{"message":"gone","code":404}}'
            r.json.return_value = {"error": {"message": "gone", "code": 404}}
            return r
        r.is_success = False
        r.status_code = 429
        r.text = '{"error":{"message":"free-models-per-day limit reached"}}'
        r.json.return_value = {"error": {"message": "free-models-per-day"}}
        return r

    monkeypatch.setattr(llm, "_post", post)

    with pytest.raises(llm.QuotaExhausted):
        llm.complete(MSG, BRAIN, BRAIN.chat_model)


def test_a_keyless_config_ignores_a_key_that_happens_to_be_set(monkeypatch):
    """`api_key_env: ""` means no key, not "find one somewhere"."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    seen = {}

    def capture(url, headers=None, **kwargs):
        seen["headers"] = headers
        return response({"choices": [{"message": {"content": "local"}}]})

    monkeypatch.setattr(llm, "_post", capture)

    llm.complete(MSG, KEYLESS, "llama3.2")
    assert "Authorization" not in seen["headers"]


def test_happy_path_returns_content(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    payload = {"choices": [{"message": {"content": "the answer"}}]}
    with mock.patch("majordomo.llm._post", return_value=response(payload)):
        assert llm.complete(MSG, BRAIN, "m") == "the answer"


def test_null_content_becomes_empty_string(monkeypatch):
    """Free-tier models answer `content: null` on a filtered or empty
    completion. Returned verbatim it produced an AttributeError in callers that
    only guard against LLMError — normalising here covers all three at once."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    payload = {"choices": [{"message": {"content": None}}]}
    with mock.patch("majordomo.llm._post", return_value=response(payload)):
        assert llm.complete(MSG, BRAIN, "m") == ""


def test_non_string_content_becomes_empty_string(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    payload = {"choices": [{"message": {"content": [{"type": "text"}]}}]}
    with mock.patch("majordomo.llm._post", return_value=response(payload)):
        assert llm.complete(MSG, BRAIN, "m") == ""


def test_a_server_error_is_retried_then_raises(monkeypatch):
    """Asserts the count comes from MAX_ATTEMPTS rather than a literal.

    This used to pin `== 2`, from a policy that retried immediately. Against a
    provider that answers `retry-after: 5` that second attempt was guaranteed to
    fail, so the number was describing a bug rather than an intent.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    with mock.patch("majordomo.llm._post", return_value=response({}, 500)) as post:
        with pytest.raises(LLMError):
            llm.complete(MSG, NO_FALLBACK, "m")
    assert post.call_count == llm.MAX_ATTEMPTS


def test_unexpected_body_shape_is_llmerror(monkeypatch):
    """A proxy error envelope returned as HTTP 200 must degrade, not crash."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    with mock.patch("majordomo.llm._post", return_value=response({"error": "nope"})):
        with pytest.raises(LLMError):
            llm.complete(MSG, BRAIN, "m")


def test_network_failure_is_llmerror(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    with mock.patch("majordomo.llm._post", side_effect=httpx.ConnectError("down")):
        with pytest.raises(LLMError):
            llm.complete(MSG, BRAIN, "m")


def test_role_model_is_sent_not_a_config_field(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    payload = {"choices": [{"message": {"content": "x"}}]}
    with mock.patch("majordomo.llm._post", return_value=response(payload)) as post:
        llm.complete(MSG, BRAIN, "vendor/reducer-model")
    assert post.call_args.kwargs["json"]["model"] == "vendor/reducer-model"


# ---------------------------------------------------------------------------
# Retry policy
# ---------------------------------------------------------------------------

def failing(status, headers=None):
    r = mock.MagicMock()
    r.is_success = False
    r.status_code = status
    r.text = "body"
    r.headers = headers or {}
    return r


def ok():
    r = response({"choices": [{"message": {"content": "ok"}}]})
    r.headers = {}
    return r


def test_a_429_waits_for_retry_after_then_succeeds(monkeypatch):
    """The whole point. Retrying instantly against `retry-after: 5` is the
    same as not retrying — which is what every 429 did before."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    with mock.patch.object(
        llm, "_post", side_effect=[failing(429, {"retry-after": "5"}), ok()]
    ):
        assert llm.complete(MSG, BRAIN, "m") == "ok"

    assert slept == [5.0]


def test_a_non_numeric_retry_after_falls_back_to_backoff(monkeypatch):
    """`retry-after` may legally be an HTTP date; we do not parse those."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    with mock.patch.object(
        llm,
        "_post",
        side_effect=[failing(429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}), ok()],
    ):
        llm.complete(MSG, BRAIN, "m")

    assert slept == [1.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_permanent_failures_are_not_retried(monkeypatch, status):
    """A 403 means the model is gated to partner apps; a 404 means the id is
    wrong. Retrying only adds latency to a certain failure."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    post = mock.Mock(side_effect=[failing(status)] * 5)

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(LLMError) as exc:
            llm.complete(MSG, NO_FALLBACK, "m")

    assert post.call_count == 1
    assert slept == []
    assert str(status) in str(exc.value)


@pytest.mark.parametrize("status", [429, 500, 502, 503, 529])
def test_retryable_failures_use_every_attempt(monkeypatch, status):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    post = mock.Mock(side_effect=[failing(status)] * llm.MAX_ATTEMPTS)

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(LLMError):
            llm.complete(MSG, NO_FALLBACK, "m")

    assert post.call_count == llm.MAX_ATTEMPTS


def test_backoff_grows_and_never_exceeds_the_cap(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    with mock.patch.object(llm, "_post", side_effect=[failing(500)] * llm.MAX_ATTEMPTS):
        with pytest.raises(LLMError):
            llm.complete(MSG, NO_FALLBACK, "m")

    assert slept == sorted(slept)                       # monotonic
    assert all(s <= llm.MAX_BACKOFF_SECONDS for s in slept)
    assert len(slept) == llm.MAX_ATTEMPTS - 1           # no sleep after the last


def test_a_transport_error_is_retried_with_backoff(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    with mock.patch.object(
        llm, "_post", side_effect=[httpx.ConnectError("down"), ok()]
    ):
        assert llm.complete(MSG, BRAIN, "m") == "ok"

    assert slept == [1.0]


def test_success_on_the_first_try_never_sleeps(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    with mock.patch.object(llm, "_post", return_value=ok()):
        assert llm.complete(MSG, BRAIN, "m") == "ok"

    assert slept == []


# ---------------------------------------------------------------------------
# The fallback layer
# ---------------------------------------------------------------------------

def brain_with(primary_fallback: str):
    return config_module.build(
        config_module._deep_merge(
            config_module.DEFAULTS, {"brain": {"fallback_model": primary_fallback}}
        )
    ).brain


def test_a_busy_primary_falls_back_to_the_reachable_model(monkeypatch):
    """The two axes pull apart: the model that follows the fuse prompt best sits
    behind the busiest free pool. Measured — GLM 429'd through every attempt
    even honouring retry-after, while minimax answered."""
    both_keys(monkeypatch)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    brain = brain_with("vendor/reachable")

    post = mock.Mock(side_effect=[failing(429)] * llm.MAX_ATTEMPTS + [ok()])
    with mock.patch.object(llm, "_post", post):
        assert llm.complete(MSG, brain, "vendor/busy") == "ok"

    models = [c.kwargs["json"]["model"] for c in post.call_args_list]
    assert models[:llm.MAX_ATTEMPTS] == ["vendor/busy"] * llm.MAX_ATTEMPTS
    assert models[-1] == "vendor/reachable"


def test_a_permanent_failure_still_falls_back(monkeypatch):
    """A 403 is permanent for *that model* — inkling is gated to partner apps —
    but says nothing about the fallback."""
    both_keys(monkeypatch)
    brain = brain_with("vendor/reachable")

    post = mock.Mock(side_effect=[failing(403), ok()])
    with mock.patch.object(llm, "_post", post):
        assert llm.complete(MSG, brain, "vendor/gated") == "ok"

    assert post.call_count == 2          # no retry on the 403, straight to fallback


def test_both_failing_names_both_in_the_error(monkeypatch):
    both_keys(monkeypatch)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    brain = brain_with("vendor/reachable")

    with mock.patch.object(llm, "_post", return_value=failing(429)):
        with pytest.raises(LLMError) as exc:
            llm.complete(MSG, brain, "vendor/busy")

    assert "vendor/busy" in str(exc.value)
    assert "vendor/reachable" in str(exc.value)


def test_a_fallback_equal_to_the_primary_is_skipped(monkeypatch):
    """Otherwise the same busy pool is asked twice for no reason."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    brain = brain_with("vendor/same")

    post = mock.Mock(return_value=failing(429))
    with mock.patch.object(llm, "_post", post):
        with pytest.raises(LLMError):
            llm.complete(MSG, brain, "vendor/same")

    assert post.call_count == llm.MAX_ATTEMPTS


def test_an_empty_fallback_disables_the_layer(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    brain = brain_with("")

    post = mock.Mock(return_value=failing(429))
    with mock.patch.object(llm, "_post", post):
        with pytest.raises(LLMError):
            llm.complete(MSG, brain, "vendor/busy")

    assert post.call_count == llm.MAX_ATTEMPTS


def test_a_working_primary_never_touches_the_fallback(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    post = mock.Mock(return_value=ok())
    with mock.patch.object(llm, "_post", post):
        llm.complete(MSG, brain_with("vendor/reachable"), "vendor/primary")

    assert post.call_count == 1
    assert post.call_args.kwargs["json"]["model"] == "vendor/primary"


def test_a_missing_primary_key_never_reaches_the_network(monkeypatch):
    """The *primary's* key is resolved before any request, so an unset one costs
    nothing and stops everything.

    Renamed, because its old name — "not retried on the fallback" — rested on
    MissingApiKey being "identical for every model", which stopped being true
    the moment the fallback got its own key variable. The fallback's own unset
    key is a different situation entirely, and it has its own test below.
    """
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with mock.patch.object(llm, "_post") as post:
        with pytest.raises(MissingApiKey):
            llm.complete(MSG, brain_with("vendor/reachable"), "vendor/primary")
    assert not post.called


# ---------------------------------------------------------------------------
# The fallback as a second provider
#
# `brain` had one base_url and one api_key_env, so `fallback_model` was only a
# different id sent to the same endpoint on the same account — while the
# annotated config promised, twice, that a fallback should live on a different
# provider. When OpenRouter answered `400 Provider returned error`, the
# "fallback" failed in the same request to the same host.
# ---------------------------------------------------------------------------


def test_the_fallback_goes_to_its_own_endpoint_with_its_own_key(monkeypatch):
    """The whole feature, in one assertion about the second request."""
    both_keys(monkeypatch)
    seen = []

    def post(url, headers=None, json=None, **_kwargs):
        seen.append((url, headers.get("Authorization"), json["model"]))
        return failing(404) if len(seen) == 1 else ok()

    monkeypatch.setattr(llm, "_post", post)

    assert llm.complete(MSG, BRAIN, "vendor/primary") == "ok"

    first_url, first_auth, _ = seen[0]
    second_url, second_auth, second_model = seen[1]
    assert first_url.startswith("https://openrouter.ai/api/v1")
    assert first_auth == "Bearer primary-key"
    # NVIDIA's own endpoint, NVIDIA's own key, and the id without `:free` —
    # which is OpenRouter's listing convention, not part of the model's name.
    assert second_url == "https://integrate.api.nvidia.com/v1/chat/completions"
    assert second_auth == "Bearer fallback-key"
    assert second_model == "nvidia/nemotron-3-ultra-550b-a55b"


def test_an_unkeyed_fallback_is_not_configured_rather_than_a_crash(monkeypatch):
    """The day-one case: OpenRouter keyed, NVIDIA not.

    `MissingApiKey` is not an `LLMError`, so without the catch it escapes
    `_request` and *replaces* the primary's real failure — and `cli.cmd_brief`
    exits 1 on it. A transient 503 would become "Set the NVIDIA_API_KEY
    environment variable": a working command turned into a hard failure over a
    default the user never chose.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    post = mock.Mock(return_value=failing(404))

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.LLMError) as caught:
            llm.complete(MSG, BRAIN, "vendor/primary")

    text = str(caught.value)
    # Not a MissingApiKey, and the primary's own failure is still the headline —
    # one short line, with nothing about a variable the user never chose.
    assert not isinstance(caught.value, MissingApiKey)
    assert caught.value.headline == "HTTP 404"
    assert "NVIDIA" not in caught.value.headline
    # But the feature is discoverable rather than silent.
    assert "was not tried" in text
    assert "NVIDIA_API_KEY" in text
    # One attempt: a 404 is permanent, so it is not retried, and the leg that
    # could not run cost nothing.
    assert post.call_count == 1


def test_an_unkeyed_fallback_keeps_a_quota_error_a_quota_error(monkeypatch):
    """The class is load-bearing: rebuilt as a plain LLMError, a QuotaExhausted
    loses the one sentence that says when the allowance comes back."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    post = mock.Mock(return_value=limited(ACCOUNT_CAP, reset_in=6 * 3600))

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.QuotaExhausted) as caught:
            llm.complete(MSG, BRAIN, "m")

    assert "Out of free requests" in str(caught.value)
    assert "was not tried" in str(caught.value)


def test_a_cap_does_try_a_fallback_on_another_account(monkeypatch):
    """The behavioural heart of the change, and it had no test at all.

    Both cap types were raised straight past the fallback because "the cap is on
    the account, so the fallback is exactly as exhausted as the primary". Sound
    with one endpoint and one key; simply false with two accounts — and skipping
    throws away the working half of the arrangement the fallback exists for.
    """
    both_keys(monkeypatch)
    calls = []

    def post(url, headers=None, json=None, **_kwargs):
        calls.append(json["model"])
        if len(calls) == 1:
            return limited(ACCOUNT_CAP, reset_in=6 * 3600)
        return ok()

    monkeypatch.setattr(llm, "_post", post)

    # It succeeds, rather than reporting a cap it could route around.
    assert llm.complete(MSG, BRAIN, "m") == "ok"
    assert calls == ["m", "nvidia/nemotron-3-ultra-550b-a55b"]


def test_a_cap_still_skips_a_fallback_on_the_same_account(monkeypatch):
    """The other half, unchanged: one pool means trying it spends a request to
    learn what the primary already said."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    post = mock.Mock(return_value=limited(ACCOUNT_CAP, reset_in=6 * 3600))
    capped = replace(SAME_ACCOUNT, fallback_model="some/other-model:free")

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.QuotaExhausted):
            llm.complete(MSG, capped, "m")

    assert post.call_count == 1


def test_one_per_minute_wait_covers_both_legs(monkeypatch):
    """The defect the inversion would otherwise have introduced.

    The wait flag was a local inside `_request_one`, which was free while a cap
    could not cross to the fallback. Give the second leg its own allowance and
    one call can sleep twice `MAX_RATE_LIMIT_WAIT` — re-creating the measured
    failure where "one wait per attempt came to 52 seconds inside one agent
    step". `test_it_waits_at_most_once_per_call` uses NO_FALLBACK, so it stays
    green while this regresses.
    """
    both_keys(monkeypatch)
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    monkeypatch.setattr(llm, "_post", lambda *_a, **_k: per_minute())

    with pytest.raises(llm.RateLimited):
        llm.complete(MSG, BRAIN, "m")

    long_waits = [s for s in slept if s > 10]
    assert len(long_waits) == 1, f"slept {slept}"


def test_the_same_id_on_two_endpoints_is_a_real_fallback(monkeypatch):
    """The skip compared model ids, and the same id on two providers is two
    different routes — which was live: the shipped `fuser_model` and
    `fallback_model` were one OpenRouter id, so the role that writes the spoken
    briefing had no fallback at all.
    """
    both_keys(monkeypatch)
    shared = replace(BRAIN, fallback_model="vendor/same")
    calls = []

    def post(url, headers=None, json=None, **_kwargs):
        calls.append(url)
        return failing(404) if len(calls) == 1 else ok()

    monkeypatch.setattr(llm, "_post", post)

    assert llm.complete(MSG, shared, "vendor/same") == "ok"
    assert len(calls) == 2
    assert "openrouter" in calls[0] and "nvidia" in calls[1]


def test_the_same_id_on_one_endpoint_is_still_skipped(monkeypatch):
    """Otherwise the same busy pool is asked twice for no reason — the original
    reasoning, which was right and only tested the id."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    post = mock.Mock(return_value=failing(404))

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.LLMError):
            llm.complete(
                MSG, replace(SAME_ACCOUNT, fallback_model="vendor/same"), "vendor/same"
            )

    # One: the 404 is permanent so it is not retried, and the fallback is the
    # same id on the same endpoint so it is skipped. Were it attempted anyway
    # this would be two.
    assert post.call_count == 1


def test_the_shipped_fuser_now_has_a_fallback():
    """It did not, and nothing said so. The ids were equal and the skip compared
    ids, so the briefing's most important role was unprotected."""
    assert BRAIN.fuser_model.startswith("nvidia/nemotron-3-ultra")
    assert not config_module.same_account(
        config_module.primary_leg(BRAIN), config_module.fallback_leg(BRAIN)
    )


def test_a_fallback_401_names_the_fallbacks_own_variable(monkeypatch):
    """It used to say "Check OPENROUTER_API_KEY" however the fallback had been
    configured — the wrong setting, stated with total confidence, which is the
    failure the 400 branch's comment is about.

    The primary fails *retryably* (503) on purpose: that is what leaves the
    fallback's 401 as the only actionable status. A permanent primary failure is
    explained from the primary, which is the right order — the role's own model
    is the thing to fix first.
    """
    both_keys(monkeypatch)
    calls = []

    def post(url, headers=None, json=None, **_kwargs):
        calls.append(url)
        return failing(503) if len(calls) <= llm.MAX_ATTEMPTS else failing(401)

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    with pytest.raises(llm.LLMError) as caught:
        llm.complete(MSG, BRAIN, "vendor/primary")

    text = str(caught.value)
    assert "NVIDIA_API_KEY" in text
    assert "OPENROUTER_API_KEY" not in text


def test_the_failure_log_records_which_endpoint_answered(monkeypatch, tmp_path):
    """A model id alone stopped being enough: the same id reached two ways gives
    two different 404s."""
    both_keys(monkeypatch)
    target = tmp_path / "failures.jsonl"
    monkeypatch.setattr("majordomo.paths.failures_path", lambda: target)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    monkeypatch.setattr(llm, "_post", lambda *_a, **_k: failing(404))

    with pytest.raises(llm.LLMError):
        llm.complete(MSG, BRAIN, "vendor/primary")

    hosts = {
        json.loads(line)["base_url"]
        for line in target.read_text(encoding="utf-8").splitlines()
    }
    assert hosts == {
        "https://openrouter.ai/api/v1",
        "https://integrate.api.nvidia.com/v1",
    }


# ---------------------------------------------------------------------------
# The two kinds of 429
# ---------------------------------------------------------------------------




def response_of(status, body, headers=None):
    return httpx.Response(
        status_code=status, text=body, headers=headers or {},
        request=httpx.Request("POST", "https://example.test"),
    )


# ---------------------------------------------------------------------------
# The pooled client
# ---------------------------------------------------------------------------


def test_the_client_is_created_once_and_reused(monkeypatch):
    """httpx.post opens a fresh connection per call — a TCP handshake and a TLS
    negotiation each time, measured at ~167ms. Invisible for a briefing's four
    requests; the agent makes up to 24 in a row for one task."""
    monkeypatch.setattr(llm, "_client", None)
    made = []

    class FakeClient:
        def __init__(self, **kwargs):
            made.append(kwargs)

        def post(self, url, headers=None, json=None, timeout=None):
            return response({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(llm.httpx, "Client", FakeClient)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")

    for _ in range(5):
        llm.complete(MSG, NO_FALLBACK, "m")

    assert len(made) == 1


def test_the_post_seam_carries_the_configured_timeout(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    seen = {}

    def spy(url, headers, json, timeout):
        seen["timeout"] = timeout
        return response({"choices": [{"message": {"content": "ok"}}]})

    with mock.patch("majordomo.llm._post", spy):
        llm.complete(MSG, NO_FALLBACK, "m")

    assert seen["timeout"] == BRAIN.timeout


# ---------------------------------------------------------------------------
# A 200 that is really a failure
# ---------------------------------------------------------------------------


ENVELOPE = '{"error": {"message": "upstream provider returned nothing", "code": 502}}'
PERMANENT = '{"error": {"message": "no such model", "code": 404}}'


def test_an_error_envelope_names_the_error_not_the_exception(monkeypatch):
    """`str(KeyError('choices'))` is `"'choices'"` — the least informative
    possible account of a failure whose cause was sitting in the body."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")

    with mock.patch.object(llm, "_post", return_value=response_of(200, ENVELOPE)):
        with mock.patch.object(llm.time, "sleep", lambda *_: None):
            with pytest.raises(llm.LLMError) as exc_info:
                llm.complete(MSG, NO_FALLBACK, "m")

    message = str(exc_info.value)
    assert "upstream provider returned nothing" in message
    assert message != "'choices'"


def test_a_permanent_envelope_is_not_retried(monkeypatch):
    """A 200 carrying a 404 is a failure wearing a success code — classify it
    the way the status should have been."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    post = mock.Mock(return_value=response_of(200, PERMANENT))

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.LLMError, match="no such model"):
            llm.complete(MSG, NO_FALLBACK, "m")

    assert post.call_count == 1


def test_a_retryable_envelope_is_retried(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    post = mock.Mock(return_value=response_of(200, ENVELOPE))

    with mock.patch.object(llm, "_post", post):
        with mock.patch.object(llm.time, "sleep", lambda *_: None):
            with pytest.raises(llm.LLMError):
                llm.complete(MSG, NO_FALLBACK, "m")

    assert post.call_count == llm.MAX_ATTEMPTS


def test_a_body_of_the_wrong_shape_shows_the_body(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = '{"id": "x", "object": "chat.completion"}'

    with mock.patch.object(llm, "_post", return_value=response_of(200, body)):
        with mock.patch.object(llm.time, "sleep", lambda *_: None):
            with pytest.raises(llm.LLMError) as exc_info:
                llm.complete(MSG, NO_FALLBACK, "m")

    assert "chat.completion" in str(exc_info.value)


def test_an_ordinary_completion_is_unaffected(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    good = '{"choices": [{"message": {"content": "hello"}}]}'

    with mock.patch.object(llm, "_post", return_value=response_of(200, good)):
        assert llm.complete(MSG, NO_FALLBACK, "m") == "hello"


@pytest.mark.parametrize(
    "body,expected",
    [
        ({"error": {"message": "boom", "code": 502}}, ("boom", 502)),
        ({"error": "plain string"}, ("plain string", None)),
        ({"error": {"message": "no code"}}, ("no code", None)),
        ({"choices": []}, None),
        ("not a dict", None),
    ],
)
def test_the_envelope_reader_handles_what_providers_actually_send(body, expected):
    assert llm._error_envelope(body) == expected


# ---------------------------------------------------------------------------
# Codes that are not integers, and caps that are not 429s
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,expected",
    [
        (404, 404),
        ("404", 404),
        ("model_not_found", 404),
        ("invalid_api_key", 401),
        ("RATE_LIMIT_EXCEEDED", 429),
        ("something_nobody_has_seen", None),
        (None, None),
        ({"nested": 1}, None),
    ],
)
def test_error_codes_are_read_whatever_shape_they_arrive_in(code, expected):
    """OpenAI-compatible bodies commonly send string codes. Dropping them left
    `code` as None, which skipped the non-retryable break — so a bad key spent
    all six attempts proving it was still a bad key."""
    assert llm._as_status(code) == expected


def test_a_string_permanent_code_is_not_retried(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = '{"error": {"message": "no such model", "code": "model_not_found"}}'
    post = mock.Mock(return_value=response_of(200, body))

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.LLMError, match="no such model"):
            llm.complete(MSG, NO_FALLBACK, "m")

    assert post.call_count == 1


def test_an_unknown_string_code_is_retried(monkeypatch):
    """Wrong in this direction costs seconds; wrong the other way turns a
    transient failure into a permanent one."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = '{"error": {"message": "who knows", "code": "brand_new_thing"}}'
    post = mock.Mock(return_value=response_of(200, body))

    with mock.patch.object(llm, "_post", post):
        with mock.patch.object(llm.time, "sleep", lambda *_: None):
            with pytest.raises(llm.LLMError):
                llm.complete(MSG, NO_FALLBACK, "m")

    assert post.call_count == llm.MAX_ATTEMPTS




def test_an_ordinary_200_envelope_is_still_just_an_error(monkeypatch):
    """The cap check must not swallow every envelope."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = '{"error": {"message": "upstream died", "code": 502}}'

    with mock.patch.object(llm, "_post", return_value=response_of(200, body)):
        with mock.patch.object(llm.time, "sleep", lambda *_: None):
            with pytest.raises(llm.LLMError) as exc_info:
                llm.complete(MSG, NO_FALLBACK, "m")

    assert not isinstance(exc_info.value, llm.QuotaExhausted)
    assert "upstream died" in str(exc_info.value)


# ---------------------------------------------------------------------------
# An error key is not, by itself, an error
# ---------------------------------------------------------------------------


GOOD_CHOICES = [{"message": {"content": "a good answer"}}]


@pytest.mark.parametrize("error", [{}, "", 0, [], None])
def test_an_empty_error_key_is_not_an_error(error):
    """`{}`, `""` and `0` all became an "error" whose message was their repr."""
    assert llm._error_envelope({"choices": GOOD_CHOICES, "error": error}) is None
    assert llm._error_envelope({"error": error}) is None


def test_a_usable_completion_beats_an_error_key_beside_it():
    """Some providers send `error: {}` alongside real choices. Treating the
    key's presence as the signal discarded the answer, retried three times,
    burned the fallback and raised."""
    body = {"choices": GOOD_CHOICES, "error": {"message": "something odd"}}
    assert llm._error_envelope(body) is None


def test_the_completion_still_comes_back(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = '{"choices": [{"message": {"content": "hello"}}], "error": {}}'
    post = mock.Mock(return_value=response_of(200, body))

    with mock.patch.object(llm, "_post", post):
        assert llm.complete(MSG, NO_FALLBACK, "m") == "hello"

    assert post.call_count == 1          # no retry, no fallback


def test_a_real_envelope_with_no_choices_is_still_caught():
    body = {"error": {"message": "upstream died", "code": 502}}
    assert llm._error_envelope(body) == ("upstream died", 502)


def test_empty_choices_do_not_mask_a_real_error():
    """`choices: []` is not a usable completion."""
    body = {"choices": [], "error": {"message": "upstream died", "code": 502}}
    assert llm._error_envelope(body) == ("upstream died", 502)


# ---------------------------------------------------------------------------
# A quota is a reset you cannot wait out, whatever it is called
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Two questions about a 429, and they have different answers
# ---------------------------------------------------------------------------
#
#   will waiting help?      the reset distance — structural, survives a rename
#   will another model help? whose limit it is — only the provider's wording says
#
# Deciding both from the distance skipped a fallback that would have worked.
# Deciding both from the wording sent us back to six attempts on a spent quota.


def stamp_in(seconds: float) -> str:
    """A reset stamp that distance away, in milliseconds since the epoch.

    Relative on purpose. A hardcoded stamp made these tests pass until the date
    it named and quietly change meaning afterwards — which is exactly what
    happened to the first version of them.
    """
    return str(int((time.time() + seconds) * 1000))


def limited(message: str = "busy", reset_in: float | None = None, headers=None):
    body = '{"error":{"message":"%s"' % message
    if reset_in is not None:
        body += ',"metadata":{"headers":{"X-RateLimit-Reset":"%s"}}' % stamp_in(reset_in)
    body += "}}"
    return response_of(429, body, headers or {})


ACCOUNT_CAP = "Rate limit exceeded: free-models-per-day"


# --- will waiting help? ----------------------------------------------------


def test_a_reset_minutes_away_is_not_worth_waiting_for():
    assert llm._worth_waiting(limited(reset_in=6 * 3600)) is False


def test_a_reset_seconds_away_is():
    assert llm._worth_waiting(limited(reset_in=5)) is True


def test_a_stamp_already_in_the_past_means_the_limit_lifted():
    assert llm._worth_waiting(limited(reset_in=-3600)) is True


def test_silence_is_not_evidence_of_a_quota():
    """Refusing to retry on no information is the worse mistake."""
    assert llm._worth_waiting(response_of(429, '{"error":{"message":"busy"}}')) is True


def test_an_unparseable_stamp_is_treated_as_silence():
    body = '{"error":{"metadata":{"headers":{"X-RateLimit-Reset":"tomorrow"}}}}'
    assert llm._worth_waiting(response_of(429, body)) is True


def test_a_real_retry_after_header_beats_the_body():
    """A header is a protocol answer; the body is a provider's JSON."""
    response = limited(reset_in=6 * 3600, headers={"retry-after": "5"})
    assert llm._worth_waiting(response) is True


# ---------------------------------------------------------------------------
# The reset stamp, wherever it is and whatever unit it is in
#
# `_reset_seconds` read `retry-after` from the headers but searched only the
# *body* for `x-ratelimit-reset`. With the stamp in the headers — which is the
# conventional location, and what this module's own incident note quotes — it
# returned None and `_rate_limit_wait` fell back to 30 seconds while its
# docstring claimed to use "the stamp it stated".
# ---------------------------------------------------------------------------


def test_a_stamp_in_a_real_header_is_read():
    """OpenRouter puts it in the body, but the header is where the convention
    puts it — so any other provider's limit hit the default silently."""
    response = response_of(429, "{}", {"X-RateLimit-Reset": stamp_in(25)})

    seconds = llm._reset_seconds(response)

    assert seconds is not None and 20 < seconds <= 25


def test_the_wait_now_really_comes_from_a_header_stamp():
    """The reported symptom, as an assertion."""
    response = response_of(429, "{}", {"X-RateLimit-Reset": stamp_in(25)})

    assert llm._rate_limit_wait(response) != 30.0        # not the fallback
    assert 25 <= llm._rate_limit_wait(response) <= 27


@pytest.mark.parametrize(
    "shape, raw",
    [
        ("epoch milliseconds, as OpenRouter sends", lambda s: str(int((time.time() + s) * 1000))),
        ("epoch seconds, as GitHub sends", lambda s: str(int(time.time() + s))),
        ("a plain delta, as others send", lambda s: str(s)),
    ],
)
def test_every_unit_the_header_comes_in_is_understood(shape, raw):
    """`X-RateLimit-Reset` has no agreed unit, and guessing wrong is not a near
    miss: reading epoch *seconds* as milliseconds puts the reset in 1973, which
    clamps to 0.0 and waits not at all — worse than having no stamp."""
    response = response_of(429, "{}", {"X-RateLimit-Reset": raw(25)})

    seconds = llm._reset_seconds(response)

    assert seconds is not None, shape
    assert 20 < seconds <= 26, f"{shape}: got {seconds}"


def test_the_header_and_the_body_are_read_the_same_way():
    """One interpretation for both locations — two would eventually disagree
    about what a number means."""
    ms = stamp_in(25)
    from_header = llm._reset_seconds(response_of(429, "{}", {"X-RateLimit-Reset": ms}))
    from_body = llm._reset_seconds(
        response_of(429, '{"error":{"metadata":{"headers":{"X-RateLimit-Reset":"%s"}}}}' % ms)
    )

    assert from_header is not None and from_body is not None
    assert abs(from_header - from_body) < 1.0


def test_retry_after_still_beats_a_reset_header():
    """A protocol answer over a convention."""
    response = response_of(
        429, "{}", {"retry-after": "7", "X-RateLimit-Reset": stamp_in(600)}
    )

    assert llm._reset_seconds(response) == 7.0


def test_an_unreadable_header_falls_through_to_the_body():
    """A header that says nothing usable must not shadow a body that does."""
    response = response_of(
        429,
        '{"error":{"metadata":{"headers":{"X-RateLimit-Reset":"%s"}}}}' % stamp_in(25),
        {"X-RateLimit-Reset": "tomorrow"},
    )

    seconds = llm._reset_seconds(response)

    assert seconds is not None and 20 < seconds <= 25


def test_a_past_header_stamp_still_means_the_limit_lifted():
    assert llm._reset_seconds(
        response_of(429, "{}", {"X-RateLimit-Reset": stamp_in(-3600)})
    ) == 0.0


@pytest.mark.parametrize(
    "key", ["X-RateLimit-Reset", "x-ratelimit-reset", "X-Ratelimit-Reset"]
)
def test_the_stamp_is_read_whatever_its_casing(key):
    """The casing of a key inside a JSON body is the provider's whim."""
    body = '{"error":{"metadata":{"headers":{"%s":"%s"}}}}' % (key, stamp_in(6 * 3600))
    assert llm._worth_waiting(response_of(429, body)) is False


# --- will another model help? ----------------------------------------------


def test_an_account_wide_cap_is_named_and_dated():
    message = llm._daily_limit(limited(ACCOUNT_CAP, reset_in=6 * 3600))

    assert "Out of free requests" in message
    assert "clears at" in message


def test_a_rename_that_still_reads_as_daily_is_caught():
    """Several spellings exist for the one condition, so the list is broader
    than the two OpenRouter happens to use today."""
    assert llm._daily_limit(limited("you have hit your daily limit", reset_in=6 * 3600))


def test_one_models_pool_is_not_an_account_cap():
    """A model busy for ten minutes is a good reason to try the fallback."""
    assert llm._daily_limit(limited("provider busy", headers={"retry-after": "600"})) == ""


# ---------------------------------------------------------------------------
# The third flavour of 429: account-wide, and short
#
# The two axes above were "will waiting help?" (the reset distance) and "will
# another model help?" (whose limit it is). Every case fitted one corner until
# the per-minute free-tier limit, which answers **yes** to the first and **no**
# to the second — it clears in seconds, and the pool is the account's, so the
# fallback shares it exactly.
#
# Measured from a real 429 during an agent run on 2026-10-12. What it cost:
# `_worth_waiting` called the 25-second reset waitable, `_retry_after` never
# reads that stamp and caps at MAX_BACKOFF_SECONDS, so the call spent six
# requests and three seconds of sleep — and each of those six counted against
# the very allowance it was waiting out.
# ---------------------------------------------------------------------------

PER_MINUTE = "Rate limit exceeded: free-models-per-min. "


def per_minute(reset_in: float | None = 25.0):
    """The real 2026-10-12 body, including `limit_source`."""
    import json as _json

    metadata: dict = {"limit_source": "openrouter_free_tier_per_minute"}
    if reset_in is not None:
        metadata["headers"] = {
            "X-RateLimit-Limit": "20",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": stamp_in(reset_in),
        }
    return response_of(
        429,
        _json.dumps({"error": {"message": PER_MINUTE, "code": 429, "metadata": metadata}}),
    )


def test_a_per_minute_limit_is_recognised():
    assert llm._per_minute(per_minute()) is True


def test_a_daily_cap_is_not_a_per_minute_limit():
    """`per-day` does not substring-match `per-min`, and must not start to."""
    assert llm._per_minute(limited(ACCOUNT_CAP, reset_in=6 * 3600)) is False


def test_a_busy_pool_is_not_a_per_minute_limit():
    assert llm._per_minute(limited("provider busy", reset_in=5)) is False


def test_the_wait_comes_from_the_stated_reset_not_from_backoff():
    """`_retry_after` answers a different question — how long to *guess* when
    nothing said — and is capped at MAX_BACKOFF_SECONDS for that reason. Here
    the provider named the reset, so it is not a guess."""
    wait = llm._rate_limit_wait(per_minute(reset_in=25))

    assert 25 <= wait <= 27                      # the stamp, plus a second
    assert wait > llm.MAX_BACKOFF_SECONDS        # which backoff could never give


def test_the_wait_is_bounded_by_what_a_minute_is():
    """A per-minute window cannot be more than a minute away, so a stamp that
    says otherwise is not the limit we think it is."""
    assert llm._rate_limit_wait(per_minute(reset_in=9999)) == llm.MAX_RATE_LIMIT_WAIT


def test_a_per_minute_limit_with_no_stamp_still_waits():
    """Half a window is the least-wrong answer available."""
    assert llm._rate_limit_wait(per_minute(reset_in=None)) == 30.0


def test_it_waits_once_then_succeeds_when_the_window_rolls(monkeypatch):
    """The real case. One wait instead of four, and the task survives."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept: list[float] = []
    calls: list[str] = []
    with_fallback = replace(SAME_ACCOUNT, fallback_model="some/other-model:free")

    def post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        if len(calls) == 1:
            return per_minute()
        return response_of(
            200, '{"choices":[{"message":{"content":"done"},"finish_reason":"stop"}]}'
        )

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    assert llm.complete(MSG, with_fallback, "m") == "done"
    assert len(calls) == 2
    assert [round(s) for s in slept] == [26]


def test_it_never_tries_the_fallback(monkeypatch):
    """The pool is the account's, so a second model is exactly as limited and
    trying it spends a request to learn nothing. Same reasoning as a daily cap,
    different remedy."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    calls: list[str] = []
    with_fallback = replace(SAME_ACCOUNT, fallback_model="some/other-model:free")

    def post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        return per_minute()

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    with pytest.raises(llm.RateLimited):
        llm.complete(MSG, with_fallback, "m")

    assert set(calls) == {"m"}


def test_it_waits_at_most_once_per_call(monkeypatch):
    """The reset is authoritative: if waiting past it did not clear the limit,
    waiting again will not either. Measured against a stub that always refuses —
    one wait per *attempt* came to 52 seconds inside one agent step."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept: list[float] = []
    post = mock.Mock(return_value=per_minute())

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm.time, "sleep", slept.append)

    with pytest.raises(llm.RateLimited):
        llm.complete(MSG, NO_FALLBACK, "m")

    assert len(slept) == 1
    assert post.call_count == 2          # was MAX_ATTEMPTS * 2 = 6


def test_the_message_says_it_is_the_account_and_when_it_clears(monkeypatch):
    """The "when" is now a clock time rather than a distance — see
    `test_a_stored_limit_does_not_claim_to_be_perpetually_about_to_clear`."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm, "_post", mock.Mock(return_value=per_minute()))
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    with pytest.raises(llm.RateLimited) as caught:
        llm.complete(MSG, NO_FALLBACK, "m")

    said = str(caught.value)
    assert "per account, not per model" in said
    assert "clears at" in said
    assert "HTTP 429" not in said        # the friendlier error, as for a cap


def test_rate_limited_still_degrades_like_any_llm_error():
    assert issubclass(llm.RateLimited, llm.LLMError)


def test_a_per_minute_limit_wearing_a_200_is_caught_too(monkeypatch):
    """The cap can arrive either way — the same reason `_daily_limit` is
    checked in both branches."""
    import json as _json

    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = _json.dumps(
        {
            "error": {
                "message": PER_MINUTE,
                "code": 429,
                "metadata": {"limit_source": "openrouter_free_tier_per_minute"},
            }
        }
    )
    monkeypatch.setattr(
        llm, "_post", mock.Mock(return_value=response_of(200, body))
    )
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    with pytest.raises(llm.RateLimited):
        llm.complete(MSG, NO_FALLBACK, "m")


def test_a_near_reset_is_never_an_account_cap():
    assert llm._daily_limit(limited(ACCOUNT_CAP, reset_in=5)) == ""


# --- what each one does to the request ------------------------------------


def test_an_account_cap_costs_one_attempt_and_no_fallback(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    post = mock.Mock(return_value=limited(ACCOUNT_CAP, reset_in=6 * 3600))
    capped = replace(SAME_ACCOUNT, fallback_model="some/other-model:free")

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.QuotaExhausted) as exc_info:
            llm.complete(MSG, capped, "m")

    assert post.call_count == 1
    assert "Out of free requests" in str(exc_info.value)


def test_a_long_pool_limit_stops_retrying_but_still_falls_back(monkeypatch):
    """The case that split this in two: deciding from the reset distance alone
    skipped the fallback that would have worked."""
    both_keys(monkeypatch)
    post = mock.Mock(return_value=limited("provider busy", headers={"retry-after": "600"}))
    with_fallback = replace(SAME_ACCOUNT, fallback_model="some/other-model:free")

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.LLMError):
            llm.complete(MSG, with_fallback, "m")

    assert post.call_count == 2          # one each, neither retried


def test_a_busy_pool_still_retries_and_falls_back(monkeypatch):
    """The behaviour none of this may break."""
    both_keys(monkeypatch)
    post = mock.Mock(return_value=limited("busy", headers={"retry-after": "0"}))
    with_fallback = replace(SAME_ACCOUNT, fallback_model="some/other-model:free")

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.LLMError):
            llm.complete(MSG, with_fallback, "m")

    assert post.call_count == llm.MAX_ATTEMPTS * 2


def test_an_account_cap_wearing_a_200_is_caught_too(monkeypatch):
    """OpenRouter answers 200 with an error body when an upstream dies, and the
    cap can arrive that way."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = (
        '{"error":{"message":"%s","metadata":{"headers":{"X-RateLimit-Reset":"%s"}}}}'
        % (ACCOUNT_CAP, stamp_in(6 * 3600))
    )
    post = mock.Mock(return_value=response_of(200, body))

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.QuotaExhausted):
            llm.complete(MSG, replace(SAME_ACCOUNT, fallback_model="other:free"), "m")

    assert post.call_count == 1


def test_quota_exhausted_still_degrades_like_any_llm_error():
    """An LLMError subclass, so every existing caller keeps degrading rather
    than crashing on a new exception type."""
    assert issubclass(llm.QuotaExhausted, llm.LLMError)


def test_an_account_cap_with_no_reset_information_is_still_a_cap():
    """The regression: `_worth_waiting` returns True on missing information —
    right for retrying, wrong as a gate here. A body saying `free-models-per-day`
    is a daily cap whether or not anyone said when it lifts."""
    body = (
        '{"error":{"message":"Rate limit exceeded: free-models-per-day. '
        'Add 10 credits to unlock 1000 free model requests per day","code":429}}'
    )
    message = llm._daily_limit(response_of(429, body))

    assert "Out of free requests" in message
    assert "clears at" not in message          # nothing said when, so it does not claim


def test_a_daily_wording_on_something_clearing_in_seconds_is_not_a_cap():
    """A provider being loose with words, not a spent quota. Only a *known*
    short distance overrides the marker."""
    response = response_of(429, '{"error":{"message":"daily limit"}}', {"retry-after": "5"})
    assert llm._daily_limit(response) == ""


def test_the_cap_with_no_reset_costs_one_request(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = '{"error":{"message":"free-models-per-day","code":429}}'
    post = mock.Mock(return_value=response_of(429, body))
    capped = replace(SAME_ACCOUNT, fallback_model="other/model:free")

    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.QuotaExhausted):
            llm.complete(MSG, capped, "m")

    assert post.call_count == 1


# ---------------------------------------------------------------------------
# A failure reads as a sentence
#
# `_explain` declines to decorate anything in RETRYABLE_STATUS, and 429 is in
# that set — so a rate limit, the commonest free-tier failure, was the one case
# that got no formatting at all. That gate is right about *advice* and was being
# read as a rule about *formatting*.
# ---------------------------------------------------------------------------


def _resp(status, body="", headers=None):
    """A real httpx.Response — the only builder the body parsers can read."""
    import httpx

    return httpx.Response(status, text=body, headers=headers or {})


def _rate_limit_body(reset_in=None, provider=None, message="Rate limit exceeded"):
    import json
    import time

    error = {"message": message, "code": 429}
    metadata = {}
    if provider:
        metadata["provider_name"] = provider
    if reset_in is not None:
        metadata["headers"] = {"X-RateLimit-Reset": str(int((time.time() + reset_in) * 1000))}
    if metadata:
        error["metadata"] = metadata
    return json.dumps({"error": error})


def test_a_rate_limit_says_so_and_names_the_model():
    line = llm.describe_failure(_resp(429, _rate_limit_body()), "poolside/laguna:free")

    assert "rate limited" in line
    assert "poolside/laguna:free" in line


def test_it_reports_a_wait_the_user_could_not_otherwise_see():
    """The reset stamp is nested in `error.metadata.headers` and the message
    truncates the body at 300 chars — so this is new information, not a
    rewording. `_reset_seconds` was already parsing it and dropping it.

    The claim is that the stamp reaches the headline at all. It used to do so
    as a distance ("in about 47s"); it is a clock time now, because the same
    string ends up stored in a conversation and resent on every later turn,
    where a distance is not stale but false.
    """
    body = "x" * 400 + _rate_limit_body(reset_in=47)
    line = llm.describe_failure(_resp(429, body), "m")

    first = line.split("\n")[0]
    assert "clears at" in first, "the stamp reached the headline"
    assert "X-RateLimit-Reset" not in first, "and not as the raw header"
    # Past the 300-character truncation, so it could only have come from the
    # parse rather than from the body being echoed.
    assert "x" * 400 not in first


def test_it_names_the_upstream_that_was_busy():
    """"Rate limited" sounds like a limit on your account; usually it is one
    pool being busy, which is the difference between waiting and switching."""
    line = llm.describe_failure(_resp(429, _rate_limit_body(provider="Chutes")), "m")

    assert "Chutes" in line


def test_a_non_json_body_is_still_shown():
    """A reverse-proxy 429 answers with HTML. Nothing parses, so the body is
    the only diagnostic there is — the formatter may only ever add."""
    line = llm.describe_failure(
        _resp(429, "<html><head><title>429 Too Many Requests</title></head>"), "m"
    )

    assert "429 Too Many Requests" in line


def test_the_status_number_always_survives():
    """Five parametrized tests assert it against a body that is the literal
    string "body", so the prefix is the only place it appears."""
    for status in (400, 401, 403, 404, 422, 429, 503):
        assert str(status) in llm.describe_failure(_resp(status, "body"), "m")


def test_a_permanent_failure_gets_the_providers_own_sentence():
    """The asymmetry closed: the same failure arriving as a 200 with an error
    envelope already got a clean message, while arriving as a 404 did not."""
    import json

    body = json.dumps({"error": {"message": "No endpoints found for x/y."}})
    line = llm.describe_failure(_resp(404, body), "x/y")

    assert "No endpoints found for x/y." in line.split("\n")[0]


def test_an_empty_body_produces_one_clean_line():
    assert llm.describe_failure(_resp(500, ""), "m") == "HTTP 500"


# ---------------------------------------------------------------------------
# The headline is reachable, not just intended
#
# "The first line is self-contained" was true of the string and unavailable to
# every consumer of it: they had `str(exc)`. `brief --explain` worked around
# that by flattening the newline away; `agent.Outcome.stopped_because` did not
# work around it at all, and 300 characters of provider JSON became an
# assistant turn in a saved transcript.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# A severed reply must not read as a finished one
#
# Nothing read `finish_reason`, so a truncated answer arrived looking exactly
# like a complete one: stored, shown, and replayed to the model as though it had
# chosen to stop there. Found in a real transcript — a 12,450-character reply
# ending mid-comment at `const COOLDOWN_MS = 30000; //` — and reproduced against
# the live model at two budget levels.
# ---------------------------------------------------------------------------


def _scripted(monkeypatch, *pairs):
    """Reply with each ``(content, finish_reason)`` in turn, recording the asks.

    Returns the list of message lists `_request` was handed, so a test can
    assert on what the continuation actually sent rather than on its effect.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    sent: list[list[dict]] = []
    script = list(pairs)

    def request(messages, _brain, _model, _extra, _fallback=None):
        sent.append(list(messages))
        content, finish = script[min(len(sent) - 1, len(script) - 1)]
        return {"message": {"content": content}, "finish_reason": finish}

    monkeypatch.setattr(llm, "_request", request)
    return sent


def test_a_cut_off_reply_is_continued_and_joined(monkeypatch):
    """The `COOLDOWN_MS` case: announcing the cut is better than hiding it, and
    getting the rest is better than announcing it."""
    _scripted(
        monkeypatch,
        ("const COOLDOWN_MS = 30000; //", "length"),
        (" Windows above threshold.", "stop"),
    )

    completion = llm.complete_detailed(MSG, NO_FALLBACK, "m")

    # Joined with no separator: the cut is mid-token, so these are two halves
    # of one line rather than two lines.
    assert completion.text == "const COOLDOWN_MS = 30000; // Windows above threshold."
    assert completion.truncated is False      # it is whole now


def test_the_continuation_says_not_to_start_again(monkeypatch):
    """Without that instruction a model restarts the line or the paragraph, and
    the seam shows up twice in the joined text."""
    sent = _scripted(monkeypatch, ("half", "length"), ("the rest", "stop"))

    llm.complete_detailed(MSG, NO_FALLBACK, "m")

    second = sent[1]
    assert second[-2] == {"role": "assistant", "content": "half"}
    assert second[-1]["content"] == llm.CONTINUE_PROMPT
    assert "not repeat" in llm.CONTINUE_PROMPT


def test_continuation_is_bounded(monkeypatch):
    """The failure being recovered from is "the model kept going", so answering
    it with an unbounded loop would be answering it with more of the same."""
    sent = _scripted(monkeypatch, ("more", "length"))

    completion = llm.complete_detailed(MSG, NO_FALLBACK, "m")

    assert len(sent) == llm.MAX_CONTINUATIONS + 1
    # Still truncated after giving up, so the caller can still say so.
    assert completion.truncated is True
    assert completion.text == "more" * (llm.MAX_CONTINUATIONS + 1)


def test_an_empty_reply_is_not_continued(monkeypatch):
    """The important stop condition. When the budget went on reasoning rather
    than prose there is nothing to continue *from*, and asking again would
    spend the next budget the same way — that case is `brain.agent_reasoning`'s
    to fix, not this one's."""
    sent = _scripted(monkeypatch, ("", "length"))

    completion = llm.complete_detailed(MSG, NO_FALLBACK, "m")

    assert len(sent) == 1
    assert completion.text == ""
    assert completion.truncated is True


def test_a_finished_reply_asks_nothing_further(monkeypatch):
    sent = _scripted(monkeypatch, ("a whole answer", "stop"))

    llm.complete_detailed(MSG, NO_FALLBACK, "m")

    assert len(sent) == 1


def test_a_finished_completion_does_not(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    monkeypatch.setattr(
        llm,
        "_request",
        lambda *_a, **_kw: {
            "message": {"content": "a whole answer"},
            "finish_reason": "stop",
        },
    )

    assert llm.complete_detailed(MSG, NO_FALLBACK, "m").truncated is False


def test_only_length_counts_as_truncated():
    """`stop`, `tool_calls` and `content_filter` are also finish reasons, and
    only one of them means the text is incomplete."""
    for reason in ("stop", "tool_calls", "content_filter", ""):
        assert llm.Completion("x", reason).truncated is False
    assert llm.Completion("x", "length").truncated is True


def test_complete_is_the_wrapper_so_the_two_cannot_disagree(monkeypatch):
    """Two functions composing a completion would eventually differ about what
    one is — including about the `content: null` normalisation below."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    monkeypatch.setattr(
        llm,
        "_request",
        lambda *_a, **_kw: {"message": {"content": "same"}, "finish_reason": "length"},
    )

    assert llm.complete(MSG, NO_FALLBACK, "m") == (
        llm.complete_detailed(MSG, NO_FALLBACK, "m").text
    )


def test_a_null_content_is_still_normalised(monkeypatch):
    """Free-tier models return `content: null` on a filtered completion, and
    returning that verbatim pushed an AttributeError past every caller that
    guards only against LLMError. The normalisation moved into
    `complete_detailed`; it must not have been lost on the way."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    monkeypatch.setattr(
        llm, "_request", lambda *_a, **_kw: {"message": {"content": None}}
    )

    assert llm.complete_detailed(MSG, NO_FALLBACK, "m").text == ""
    assert llm.complete(MSG, NO_FALLBACK, "m") == ""


def test_a_tool_reply_carries_the_finish_reason_too(monkeypatch):
    """The agent path needs it as much as the chat path: this is how an empty
    summary is told apart from a summary that ran out of room to be written."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    monkeypatch.setattr(
        llm,
        "_request",
        lambda *_a, **_kw: {"message": {"content": ""}, "finish_reason": "length"},
    )

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.truncated is True
    assert reply.text == ""


def _tooled(monkeypatch, *responses):
    """Script `_request` with whole raw responses, for the agent path."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    sent: list[list[dict]] = []
    script = list(responses)

    def request(messages, _brain, _model, _extra, _fallback=None):
        sent.append(list(messages))
        return script[min(len(sent) - 1, len(script) - 1)]

    monkeypatch.setattr(llm, "_request", request)
    return sent


def _call(name="read_file"):
    return {
        "id": "c1",
        "type": "function",
        "function": {"name": name, "arguments": "{}"},
    }


def test_a_cut_off_summary_is_continued_too(monkeypatch):
    """The agent's half. A truncated summary is the same defect there: nine tool
    calls' worth of work and then half a sentence."""
    _tooled(
        monkeypatch,
        {"message": {"content": "I created src/ml/mod"}, "finish_reason": "length"},
        {"message": {"content": "el.ts and wired it up."}, "finish_reason": "stop"},
    )

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.text == "I created src/ml/model.ts and wired it up."
    assert reply.truncated is False


def test_a_reply_carrying_tool_calls_is_never_continued(monkeypatch):
    """The reason the agent's loop is separate rather than shared. A severed
    `tool_calls[].function.arguments` is a broken JSON blob, and stitching prose
    onto it would make a call that looks valid and is not — the agent already
    has a path for a malformed blob, which is to hand it back for correction.
    """
    sent = _tooled(
        monkeypatch,
        {
            "message": {"content": "Let me look", "tool_calls": [_call()]},
            "finish_reason": "length",
        },
    )

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert len(sent) == 1
    assert len(reply.tool_calls) == 1
    assert reply.text == "Let me look"


def test_a_continuation_answered_with_a_tool_call_keeps_both(monkeypatch):
    """The prose is narration and the call is work; the agent wants both, and
    the call is left for its next step."""
    _tooled(
        monkeypatch,
        {"message": {"content": "First I will"}, "finish_reason": "length"},
        {
            "message": {"content": " check the config.", "tool_calls": [_call()]},
            "finish_reason": "tool_calls",
        },
    )

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.text == "First I will check the config."
    assert len(reply.tool_calls) == 1


def test_an_empty_summary_is_not_continued_on_the_agent_path(monkeypatch):
    """Same stop condition as the chat path, and the same reason: nothing to
    continue from, and the next budget would go on reasoning too."""
    sent = _tooled(
        monkeypatch, {"message": {"content": ""}, "finish_reason": "length"}
    )

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert len(sent) == 1
    assert reply.text == ""
    assert reply.truncated is True


def test_the_agent_continuation_is_bounded_and_still_reports_truncation(monkeypatch):
    sent = _tooled(
        monkeypatch, {"message": {"content": "on and on"}, "finish_reason": "length"}
    )

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert len(sent) == llm.MAX_CONTINUATIONS + 1
    assert reply.truncated is True
    assert reply.text == "on and on" * (llm.MAX_CONTINUATIONS + 1)


# ---------------------------------------------------------------------------
# A conversation that poisoned itself
#
# Measured on 2026-10-23. The agent wrote a regex into a file, so the arguments
# string carried a raw backslash and was not valid JSON. `json.loads` failed,
# the handler correctly got `__malformed__`, and then `agent.run` appended
# `reply.raw` to `messages` with the broken string still in it. Every request
# after that carried it, and both providers validate the whole conversation:
#
#   Cohere: invalid tool call provided in messages[14].tool_calls[0]:
#           tool arguments must be a stringified JSON object
#   Nvidia: `messages[14].tool_calls[0].function.arguments` must be a valid
#           JSON object string: invalid escape at line 1 column 1708
#
# 400 is not retryable, so it broke to the fallback, which inherited the same
# history and failed identically — which is what "the fallback always fails"
# turned out to be.
# ---------------------------------------------------------------------------

#: The real shape: a raw backslash, as writing `/\d+/` into a file produces.
BAD_ARGUMENTS = '{"path": "src/x.ts", "content": "const re = /\\d+\\path/;"}'


def _tool_reply(arguments, **extra):
    return {
        "message": {
            "role": "assistant",
            "content": None,
            "reasoning": "thinking",
            "refusal": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "index": 0,
                    "function": {"name": "write_file", "arguments": arguments},
                }
            ],
            **extra,
        },
        "finish_reason": "tool_calls",
    }


def test_the_arguments_json_really_is_invalid():
    """The premise, asserted rather than assumed — if this ever starts parsing,
    every test below is testing nothing."""
    with pytest.raises(ValueError):
        json.loads(BAD_ARGUMENTS)


def test_an_unparseable_tool_call_is_made_sendable(monkeypatch):
    """The echoed message has to parse, or the conversation cannot continue."""
    monkeypatch.setattr(llm, "_request", lambda *_a, **_kw: _tool_reply(BAD_ARGUMENTS))

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    echoed = reply.raw["tool_calls"][0]["function"]["arguments"]
    assert json.loads(echoed) == {}


def test_the_handler_still_sees_what_the_model_actually_sent(monkeypatch):
    """Repairing the echo must not cost the correction. The model only learns
    what it did wrong because the tool result says so."""
    monkeypatch.setattr(llm, "_request", lambda *_a, **_kw: _tool_reply(BAD_ARGUMENTS))

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.tool_calls[0].arguments["__malformed__"] == BAD_ARGUMENTS


def test_everything_else_in_the_message_is_left_alone(monkeypatch):
    """`Reply.raw`'s whole point is that the next request echoes it back
    verbatim, because reconstructing it loses provider-specific fields. So this
    replaces one string and nothing else."""
    monkeypatch.setattr(
        llm,
        "_request",
        lambda *_a, **_kw: _tool_reply(BAD_ARGUMENTS, provider_extra="keep me"),
    )

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.raw["reasoning"] == "thinking"
    assert reply.raw["refusal"] is None
    assert reply.raw["provider_extra"] == "keep me"
    call = reply.raw["tool_calls"][0]
    assert call["id"] == "c1"            # the id pairs with the `tool` reply
    assert call["type"] == "function"
    assert call["index"] == 0
    assert call["function"]["name"] == "write_file"


def test_a_valid_tool_call_is_not_touched_at_all(monkeypatch):
    """Identity, not an equal copy — the common path must not pay for this."""
    good = _tool_reply('{"path": "a.ts", "content": "ok"}')
    monkeypatch.setattr(llm, "_request", lambda *_a, **_kw: good)

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.raw is good["message"]
    assert reply.tool_calls[0].arguments == {"path": "a.ts", "content": "ok"}


def test_only_the_broken_call_is_repaired(monkeypatch):
    """One bad call among several must not cost the others their arguments."""
    message = _tool_reply('{"path": "ok.ts", "content": "fine"}')
    message["message"]["tool_calls"].append(
        {
            "id": "c2",
            "type": "function",
            "index": 1,
            "function": {"name": "write_file", "arguments": BAD_ARGUMENTS},
        }
    )
    monkeypatch.setattr(llm, "_request", lambda *_a, **_kw: message)

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    kept, repaired = reply.raw["tool_calls"]
    assert json.loads(kept["function"]["arguments"]) == {"path": "ok.ts", "content": "fine"}
    assert repaired["function"]["arguments"] == "{}"
    assert repaired["id"] == "c2"


def test_arguments_that_parse_to_something_other_than_an_object(monkeypatch):
    """`json.loads('"hello"')` succeeds and is not a dict. The provider still
    wants an object string, so the echo is repaired the same way.

    **It gets its own sentinel**, and that is the point of this test now. It
    used to be `__malformed__`, shared with a genuine parse failure, so both
    were answered with "the arguments were not valid JSON" -- a claim about the
    payload that is false here, which the model therefore could not act on. See
    `_parse_tool_calls` for the forty steps that cost.
    """
    monkeypatch.setattr(llm, "_request", lambda *_a, **_kw: _tool_reply('"hello"'))

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.tool_calls[0].arguments == {"__not_object__": "hello"}
    # Still `broken`, so the echo is repaired: the unsendable arguments string
    # is the same string whichever fault produced it.
    assert json.loads(reply.raw["tool_calls"][0]["function"]["arguments"]) == {}


def test_a_genuine_parse_failure_keeps_the_other_sentinel(monkeypatch):
    """The guard for the pair. The two faults need two messages, so they need
    two sentinels, and a change that collapsed them again would be invisible
    without this."""
    monkeypatch.setattr(llm, "_request", lambda *_a, **_kw: _tool_reply('{"a": '))

    reply = llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert reply.tool_calls[0].arguments == {"__malformed__": '{"a": '}


# ---------------------------------------------------------------------------
# A 400 is about the request, not about the model
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# A failure that leaves a trace
#
# Nothing on the model path recorded anything. The 400 of 2026-10-23 killed an
# agent task and left nothing anywhere: the transcript had none, because a
# failed chat turn is rolled back and the stop message deliberately prints the
# provider's body without storing it. Diagnosing it took a pasted terminal and
# six live requests to reproduce.
# ---------------------------------------------------------------------------


def test_a_failure_is_recorded(tmp_path):
    log = tmp_path / "failures.jsonl"

    llm.record_failure(
        "a/b", 400, '{"error":{"message":"Provider returned error"}}',
        messages=[{"role": "user", "content": "hi"}], tools=True, path=log,
    )

    entry = json.loads(log.read_text(encoding="utf-8").strip())
    assert entry["model"] == "a/b"
    assert entry["status"] == 400
    assert "Provider returned error" in entry["body"]
    assert entry["tools"] is True
    assert entry["at"]


def test_the_shape_is_logged_and_the_content_is_not(tmp_path):
    """Enough to tell "the conversation was too big" from "the conversation was
    malformed", without putting the user's code and prompts in a second file."""
    log = tmp_path / "failures.jsonl"

    llm.record_failure(
        "a/b", 400, "{}",
        messages=[
            {"role": "user", "content": "my private source code"},
            {"role": "assistant", "content": "a secret plan"},
        ],
        path=log,
    )

    written = log.read_text(encoding="utf-8")
    assert "private source code" not in written
    assert "secret plan" not in written
    entry = json.loads(written.strip())
    assert entry["messages"] == 2
    assert entry["chars"] > 0


def test_one_failure_is_always_one_line(tmp_path):
    """A provider's body is multi-line JSON, and `json.dumps` escaping every
    newline is the property concurrent appends depend on — the same reason
    `state.append_event` gives."""
    log = tmp_path / "failures.jsonl"

    llm.record_failure("a/b", 400, 'line one\nline two\nline three', path=log)
    llm.record_failure("a/b", 500, "another\nbody", path=log)

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(json.loads(line) for line in lines)


def test_the_body_is_kept_well_past_the_300_the_message_carries(tmp_path):
    """The 2026-10-23 diagnosis needed the nested `raw` field, which sits past
    300 characters — the limit `describe_failure` puts on the *message*."""
    log = tmp_path / "failures.jsonl"

    llm.record_failure("a/b", 400, "x" * 5_000, path=log)

    kept = json.loads(log.read_text(encoding="utf-8").strip())["body"]
    assert len(kept) == llm.FAILURE_BODY_CHARS
    assert llm.FAILURE_BODY_CHARS > 300


def test_logging_never_raises(tmp_path):
    """Housekeeping must not be the reason a call fails — `state`'s rule."""
    llm.record_failure("a/b", 400, "{}", path=tmp_path / "no" / "such" / "dir" / "f.jsonl")


def test_the_log_is_trimmed_rather_than_growing_without_bound(tmp_path, monkeypatch):
    """Nothing else prunes it, and a provider having a bad hour writes a lot of
    bodies. Half rather than all, so a trim does not discard the context around
    the failure that prompted someone to look."""
    log = tmp_path / "failures.jsonl"
    monkeypatch.setattr(llm, "FAILURE_LOG_MAX_BYTES", 2_000)

    for n in range(60):
        llm.record_failure("a/b", 400, f"body {n} " + "x" * 200, path=log)

    lines = log.read_text(encoding="utf-8").splitlines()
    assert 0 < len(lines) < 60
    assert all(json.loads(line) for line in lines)      # still valid JSONL
    # The newest survived, which is the half that matters.
    assert "body 59" in lines[-1]


def test_a_real_http_failure_is_logged_through_the_request_layer(monkeypatch, tmp_path):
    """Recorded where every HTTP failure passes, rather than at each `raise` —
    there are five of those and they would drift."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    log = tmp_path / "failures.jsonl"
    monkeypatch.setattr("majordomo.paths.failures_path", lambda: log)
    _responder(404, '{"error":{"message":"No endpoints found"}}', monkeypatch)

    with pytest.raises(llm.LLMError):
        llm.complete(MSG, NO_FALLBACK, "a/b")

    entries = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert entries and entries[0]["status"] == 404
    assert "No endpoints found" in entries[0]["body"]


def test_a_400_does_not_blame_the_model(monkeypatch):
    """It said the id "was rejected and will keep being rejected ... usually a
    shipped default that has aged out", so the user went and checked whether the
    model was still free. It was. Confidently wrong advice is worse than none."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    _responder(400, '{"error":{"message":"Provider returned error"}}', monkeypatch)

    with pytest.raises(llm.LLMError) as caught:
        llm.complete(MSG, NO_FALLBACK, "a/b")

    said = str(caught.value)
    assert "rejected the request itself" in said
    assert "is reachable" in said
    assert "aged out" not in said
    assert "Set by:" not in said          # no role list; nothing to edit


def test_a_404_still_blames_the_model(monkeypatch):
    """The advice this project exists to give. A 404 really is a dead id."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    _responder(404, '{"error":{"message":"No endpoints found"}}', monkeypatch)

    with pytest.raises(llm.LLMError) as caught:
        llm.complete(MSG, NO_FALLBACK, BRAIN.chat_model)

    said = str(caught.value)
    assert "will keep being rejected" in said
    assert "mj config" in said


def test_the_agent_path_turns_reasoning_off(monkeypatch):
    """Measured, not preferred. At a 600-token budget this model spent 717
    tokens reasoning and wrote zero characters of answer — and both
    `reasoning: {effort: "low"}` and `reasoning: {max_tokens: 100}` were
    ignored, producing 764 and 698. Only disabling it worked.

    `enabled: false`, not `exclude: true`: exclude hides the text and still
    spends the tokens making it, which is the half that matters.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    seen: dict = {}

    def request(_messages, _brain, _model, extra, _fallback=None):
        seen.update(extra)
        return {"message": {"content": "ok"}, "finish_reason": "stop"}

    monkeypatch.setattr(llm, "_request", request)
    llm.complete_with_tools(MSG, NO_FALLBACK, "m", [])

    assert seen["reasoning"] == {"enabled": False}


def test_reasoning_can_be_put_back(monkeypatch):
    """There is a real argument for it — reasoning is plausibly what makes a
    model good at choosing tools — so it is one config line, not a rewrite."""
    from dataclasses import replace

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    seen: dict = {}

    def request(_messages, _brain, _model, extra, _fallback=None):
        seen.update(extra)
        return {"message": {"content": "ok"}, "finish_reason": "stop"}

    monkeypatch.setattr(llm, "_request", request)
    llm.complete_with_tools(
        MSG, replace(NO_FALLBACK, agent_reasoning=True), "m", []
    )

    assert "reasoning" not in seen


def test_the_reply_budget_comes_from_limits(monkeypatch):
    """Not a literal in the payload. The reply budget and the history budget
    share one context window, so `limits` owns the number and writes its
    reserves as arithmetic on it — two literals in two modules would hand out
    the same room twice the first time either moved."""
    from majordomo import limits

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    sent = {}

    def post(url, headers=None, json=None, timeout=None):
        sent.update(json or {})
        r = mock.MagicMock()
        r.is_success = True
        r.status_code = 200
        r.headers = {}
        r.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        return r

    monkeypatch.setattr(llm, "_post", post)
    llm.complete(MSG, NO_FALLBACK, "m")

    assert sent["max_tokens"] == limits.MAX_REPLY_TOKENS


def test_the_headline_is_exactly_what_the_full_message_starts_with():
    """One source of truth. Two functions composing the same sentence is how
    the headline and the message come to disagree about what failed — so
    `describe_failure` is built on `failure_headline` rather than beside it."""
    response = _resp(429, _rate_limit_body(reset_in=47, provider="Targon"))

    full = llm.describe_failure(response, "m")
    headline = llm.failure_headline(response, "m")

    assert full.split("\n")[0] == headline


def test_the_headline_leaves_the_provider_body_behind():
    body = json.dumps({"error": {"message": "No endpoints found for x/y.", "code": 404}})

    headline = llm.failure_headline(_resp(404, body), "x/y")

    assert "No endpoints found for x/y." in headline
    assert "{" not in headline            # none of the envelope came with it
    assert "\n" not in headline


def test_an_error_carries_its_headline_past_the_config_advice(monkeypatch):
    """`_explain` appends several lines of advice, so this is the precise site
    where the message stops being one line. The headline has to be carried
    across rather than recovered from the result."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    _responder(404, json.dumps({"error": {"message": "No endpoints for a/b."}}), monkeypatch)

    with pytest.raises(llm.LLMError) as caught:
        llm.complete(MSG, NO_FALLBACK, "a/b")

    assert "No endpoints for a/b." in caught.value.headline
    assert "\n" not in caught.value.headline
    assert "\n" in str(caught.value)                      # the advice is still there
    assert "mj config" in str(caught.value)


def test_a_provider_cannot_make_the_headline_arbitrarily_long():
    """The headline was unbounded, which quietly defeated the point of it.
    `error.message` is whatever the provider put there, and a 503 carrying 800
    characters of repeated prose produced a 1,753-character "one-line" summary
    that then went into a transcript."""
    import json as _json

    body = _json.dumps({"error": {"message": "Upstream is on fire. " * 40}})

    headline = llm.failure_headline(_resp(503, body), "m")

    assert len(headline) < 250
    assert "\n" not in headline
    assert headline.endswith("...")       # cut, and visibly so
    assert headline.isascii()             # not the ellipsis character


def test_a_short_provider_message_is_left_exactly_as_it_came():
    """The bound must not reword the common case."""
    import json as _json

    body = _json.dumps({"error": {"message": "No endpoints found for x/y."}})

    assert llm.failure_headline(_resp(404, body), "x/y").endswith(
        "No endpoints found for x/y."
    )


def test_both_models_failing_reports_both_headlines_and_neither_body(monkeypatch):
    """The worst case for message length in the package: two full failures,
    each with its own 300-character body and its own newlines, interpolated
    inside parentheses — and then `_explain` appends to that."""
    both_keys(monkeypatch)
    _responder(503, json.dumps({"error": {"message": "Upstream is on fire. " * 40}}), monkeypatch)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    with pytest.raises(llm.LLMError) as caught:
        llm.complete(MSG, replace(BRAIN, fallback_model="second/one"), "first/one")

    headline = caught.value.headline
    assert "first/one" in headline and "second/one" in headline
    assert "\n" not in headline
    assert len(headline) < 600


def test_a_headline_is_never_paired_with_a_later_attempts_failure(monkeypatch):
    """A 2xx with no "choices" carries a body, so it states its own headline.
    If that were a loop-local left standing, a timeout on the next attempt
    would be reported under the earlier attempt's headline.
    """
    import httpx

    attempts = []

    def post(url, headers=None, **_kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            r = mock.MagicMock()
            r.is_success = True
            r.status_code = 200
            r.text = '{"unexpected": "shape"}'
            r.json.return_value = {"unexpected": "shape"}
            r.headers = {}
            return r
        raise httpx.ConnectError("connection reset")

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-x")
    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    with pytest.raises(llm.LLMError) as caught:
        llm.complete(MSG, NO_FALLBACK, "a/b")

    assert "connection reset" in caught.value.headline
    assert "choices" not in caught.value.headline


def test_a_one_line_failure_is_its_own_headline():
    """The default is not a loophole: a transport error and a quota sentence
    are already one line, and for those the two really are the same string."""
    error = llm.LLMError("the key in OPENROUTER_API_KEY is not set")

    assert error.headline == "the key in OPENROUTER_API_KEY is not set"


def test_headline_of_works_for_an_exception_that_has_no_headline():
    """`MissingApiKey` and a bare transport error are one line and are their
    own headline. Callers ask rather than knowing which types have the field."""
    assert llm.headline_of(llm.MissingApiKey("no key")) == "no key"
    assert llm.headline_of(ValueError("something else")) == "something else"


def test_the_headline_is_ascii_and_one_line():
    """It reaches the screen three ways: through `render.render`, which consumes
    backticks and `**`; into `brief --explain`'s fixed-width column, where a
    newline destroys the alignment; and through `safe_print` to a console that
    may be cp437."""
    line = llm.describe_failure(_resp(429, _rate_limit_body(reset_in=47, provider="Targon")), "m")
    headline = line.split("\n")[0]

    assert headline.isascii()
    assert "`" not in headline
    assert "**" not in headline


def test_a_transient_failure_still_gets_no_config_advice(monkeypatch):
    """The constraint that shaped the wording. Advice firing on every blip
    trains you to ignore it — the free-tier conversation belongs on
    `QuotaExhausted`, where `_daily_limit` already has it."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    _responder(429, _rate_limit_body(), monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, NO_FALLBACK, "some/model")

    assert "mj config" not in str(exc.value)
    assert "brain." not in str(exc.value)
    assert "rate limited" in str(exc.value)


def test_a_limit_that_will_not_clear_soon_says_when_it_will(monkeypatch):
    """`_worth_waiting`'s branch computed the distance, decided retrying was
    pointless, and discarded it — so the one case where we knew exactly what to
    say said nothing."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    _responder(429, _rate_limit_body(reset_in=600), monkeypatch)

    with pytest.raises(LLMError) as exc:
        llm.complete(MSG, NO_FALLBACK, "some/model")

    assert slept == []                       # it did not wait pointlessly
    # Said as an instant rather than as "600s": ten minutes away is exactly the
    # case where a distance goes stale, and this string can outlive the wait by
    # hours inside a stored conversation.
    assert "clears at" in str(exc.value)


def test_an_account_wide_cap_is_still_the_friendlier_error(monkeypatch):
    """`QuotaExhausted` is raised with no status, so a formatter dispatching on
    status would mistake the one already-friendly error for a transport
    failure."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    body = (
        '{"error":{"message":"Rate limit exceeded: free-models-per-day. '
        'Add 10 credits to unlock 1000 free model requests per day","code":429}}'
    )
    _responder(429, body, monkeypatch)

    with pytest.raises(llm.QuotaExhausted) as exc:
        llm.complete(MSG, NO_FALLBACK, "some/model")

    assert "Out of free requests" in str(exc.value)
    assert "HTTP 429" not in str(exc.value)


@pytest.mark.parametrize(
    "body",
    [
        b'["Internal Server Error"]',
        b'"Service Unavailable"',
        b"123",
        b"true",
        b'{"error": ["not", "a", "dict"]}',
        b'{"error": {"message": {"nested": "object"}}}',
    ],
)
def test_a_failure_body_of_any_json_shape_does_not_raise(body):
    """`describe_failure` only ever *adds* to a message that already exists, so
    every unexpected shape has the same correct answer: say nothing extra.

    The first version wrote `(response.json() or {}).get("error")`, which guards
    only a falsy body — a JSON array or bare string raised `AttributeError` out
    of the retry loop, past `agent.run` (catches `LLMError`) and
    `chat.run_agent` (catches `MissingApiKey`), to a bare traceback and a dead
    REPL. A strict regression: the string it replaced could not raise at all.
    """
    import httpx

    line = llm.describe_failure(httpx.Response(500, content=body), "some/model")

    assert "HTTP 500" in line
    assert body.decode()[:40] in line        # the raw body still comes through


def test_a_lone_surrogate_in_a_reply_cannot_poison_the_conversation():
    """`json.loads` turns a `\ud83d` escape into a real lone surrogate, so a
    reply can carry one with no console anywhere near it. Nothing downstream
    can encode one: the request body raises, and `session.save` raises too
    because it writes with `ensure_ascii=False`. One broken escape would make
    the conversation unsendable *and* unsaveable from then on."""
    broken = json.loads('"\ud83d"')
    assert 0xD800 <= ord(broken) <= 0xDFFF

    text = llm.as_text(broken)

    # Both the things that used to raise.
    text.encode("utf-8")
    json.dumps({"content": text}, ensure_ascii=False).encode("utf-8")


def test_as_text_still_answers_the_null_content_rule():
    """The rule it absorbed: free-tier models return `content: null` on a
    filtered completion, and returning that verbatim pushed an AttributeError
    up through callers that only guard against LLMError."""
    assert llm.as_text(None) == ""
    assert llm.as_text(0) == ""
    assert llm.as_text({"text": "no"}) == ""


def test_text_that_is_already_sendable_is_handed_back_unchanged():
    """A real emoji is four well-formed bytes and must survive untouched --
    this replaces broken halves, not anything a model legitimately wrote."""
    for text in ("plain", "🔒 locked", "café", ""):
        assert llm.as_text(text) == text


def _reply_with_arguments(blob):
    """One tool call carrying this arguments string, through `_sendable`."""
    message = {
        "role": "assistant",
        "content": "writing it now",
        "tool_calls": [
            {
                "id": "1",
                "type": "function",
                "function": {"name": "write_file", "arguments": blob},
            }
        ],
    }
    broken = set()
    try:
        json.loads(blob)
    except ValueError:
        broken.add(0)
    return message, llm._sendable(message, broken)


def test_a_lone_surrogate_in_tool_arguments_is_scrubbed_before_it_is_echoed():
    """It is *valid JSON*, so `json.loads` succeeds, nothing is marked broken,
    and until this the blob was echoed back untouched. httpx builds the body
    with ``ensure_ascii=False``, so the request could not be built at all — and
    that poisons every later request in the run, primary and fallback alike,
    which is the shape `_sendable` was written for. `as_text` guards
    ``Reply.text``; `agent.run` appends ``reply.raw``."""
    blob = json.loads('"{\\"content\\": \\"\\ud83d\\"}"')
    assert "\ud83d" in blob, "the fixture must carry a real half"

    message, sent = _reply_with_arguments(blob)

    # The thing that used to raise, done the way httpx 0.28.1 does it.
    body = sent["tool_calls"][0]["function"]["arguments"]
    json.dumps({"messages": [sent]}, ensure_ascii=False).encode("utf-8")
    # Still parseable, which is the other requirement on the echo.
    assert json.loads(body) == {"content": "?"}


def test_a_surrogate_in_the_echoed_content_is_scrubbed_too():
    """`as_text` cleans the text the program reads. This cleans the dict the
    provider is sent, and they are different objects."""
    message = {"role": "assistant", "content": "done \ud83d"}

    sent = llm._sendable(message, set())

    assert sent["content"] == "done ?"
    json.dumps({"messages": [sent]}, ensure_ascii=False).encode("utf-8")


def test_a_null_content_is_echoed_back_as_null():
    """`as_text` answers "" for it, deliberately. The echo is meant to be
    verbatim, and a provider that sent null is entitled to get it back — which
    is why the scrub here is guarded by `isinstance` rather than reusing
    `as_text`'s own answer for a non-string."""
    message = {"role": "assistant", "content": None, "tool_calls": []}

    assert llm._sendable(message, set())["content"] is None


def test_a_message_with_nothing_wrong_is_handed_back_as_itself():
    """Not a copy. ``Reply.raw``'s whole contract is that the next request
    echoes it verbatim, so the common case must not go near a rebuild."""
    message, sent = _reply_with_arguments('{"path": "a.txt"}')

    assert sent is message


def test_an_unparseable_blob_is_still_replaced_wholesale():
    """The original fault, unchanged by the one beside it: the arguments are
    already captured as ``__malformed__`` for the handler, so the echo only has
    to parse."""
    message, sent = _reply_with_arguments(r'{"re": "/\d+\path/"}')

    assert sent["tool_calls"][0]["function"]["arguments"] == "{}"


# ---------------------------------------------------------------------------
# The agent's own fallback
#
# One `fallback_model` had to stand in for five roles. `worker`, `fuser`,
# `reducer` and `chat` need a model that writes prose; the agent needs one that
# calls tools against a 6,209-character schema, up to `agent_max_steps` times.
# A single field could only ever satisfy one of those.
# ---------------------------------------------------------------------------


from majordomo import tools as tools_module

#: The one schema  sends. Ours, so a test cannot pass against a
#: shape the agent never uses.
READ_FILE = [
    schema
    for schema in tools_module.schemas()
    if schema["function"]["name"] == "read_file"
]


def brains(**brain):
    """A built config's brain, so the cross-provider defaults are in force."""
    return config_module.build(
        config_module._deep_merge(config_module.DEFAULTS, {"brain": brain})
    ).brain


def a_tool_call(name="read_file", arguments='{"path": "README.md"}'):
    r = response(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": name, "arguments": arguments},
                            }
                        ],
                    }
                }
            ]
        }
    )
    r.headers = {}
    return r


def test_the_agent_falls_back_to_its_own_model(monkeypatch):
    """The whole feature in one assertion. Before this the agent's second
    choice was whatever the briefing writer's second choice was."""
    both_keys(monkeypatch)
    brain = brains(
        agent_model="vendor/agent",
        agent_fallback_model="vendor/agent-second",
        fallback_model="vendor/prose-second",
    )

    post = mock.Mock(side_effect=[failing(404), a_tool_call()])
    with mock.patch.object(llm, "_post", post):
        reply = llm.complete_with_tools(MSG, brain, "vendor/agent", READ_FILE)

    assert [call.kwargs["json"]["model"] for call in post.call_args_list] == [
        "vendor/agent",
        "vendor/agent-second",
    ]
    assert reply.tool_calls and reply.tool_calls[0].name == "read_file"


def test_the_other_roles_keep_the_shared_fallback(monkeypatch):
    """The half of the change that must *not* happen. `complete` serves four
    roles and none of them should start using a model chosen for tool calling
    and latency."""
    both_keys(monkeypatch)
    brain = brains(
        agent_fallback_model="vendor/agent-second", fallback_model="vendor/prose-second"
    )

    post = mock.Mock(side_effect=[failing(404), ok()])
    with mock.patch.object(llm, "_post", post):
        assert llm.complete(MSG, brain, "vendor/fuser") == "ok"

    assert post.call_args_list[-1].kwargs["json"]["model"] == "vendor/prose-second"


def test_an_unset_agent_fallback_inherits_the_shared_one(monkeypatch):
    """Empty means inherit, not disabled — the same spelling the three
    `fallback_*` endpoint fields use, and the reason `agent_fallback` exists
    rather than an `or` at each use site."""
    both_keys(monkeypatch)
    brain = brains(agent_fallback_model="", fallback_model="vendor/prose-second")

    post = mock.Mock(side_effect=[failing(404), a_tool_call()])
    with mock.patch.object(llm, "_post", post):
        llm.complete_with_tools(MSG, brain, "vendor/agent", READ_FILE)

    assert post.call_args_list[-1].kwargs["json"]["model"] == "vendor/prose-second"


def test_blanking_both_disables_the_layer_for_the_agent(monkeypatch):
    both_keys(monkeypatch)
    brain = brains(agent_fallback_model="", fallback_model="")

    post = mock.Mock(side_effect=[failing(503)] * llm.MAX_ATTEMPTS)
    with mock.patch.object(llm, "_post", post):
        with pytest.raises(llm.LLMError):
            llm.complete_with_tools(MSG, brain, "vendor/agent", READ_FILE)

    assert {call.kwargs["json"]["model"] for call in post.call_args_list} == {
        "vendor/agent"
    }


def test_a_continuation_falls_back_to_the_same_model_as_the_first_call(monkeypatch):
    """`_finished_reply` re-enters `_request` for the rest of a severed reply.
    Without the fallback threaded through it too, a cut-off agent turn would
    continue on the *prose* fallback — a different model finishing another
    model's sentence."""
    both_keys(monkeypatch)
    brain = brains(
        agent_fallback_model="vendor/agent-second", fallback_model="vendor/prose-second"
    )

    def truncated(text):
        r = response(
            {"choices": [{"message": {"content": text}, "finish_reason": "length"}]}
        )
        r.headers = {}
        return r

    # First call truncates; the continuation's primary fails, so the
    # continuation is the request that has to choose a fallback.
    post = mock.Mock(side_effect=[truncated("half "), failing(404), ok()])
    with mock.patch.object(llm, "_post", post):
        llm.complete_with_tools(MSG, brain, "vendor/agent", READ_FILE)

    assert post.call_args_list[-1].kwargs["json"]["model"] == "vendor/agent-second"


def test_the_agent_fallback_goes_to_the_shared_fallback_leg(monkeypatch):
    """It is a model id, not an endpoint. A fourth `*_base_url` would be a third
    credential to keep and nothing measured asks for one."""
    both_keys(monkeypatch)
    brain = brains(agent_fallback_model="vendor/agent-second")
    seen = []

    def post(url, headers=None, json=None, **_kwargs):
        seen.append((url, headers.get("Authorization")))
        return failing(404) if len(seen) == 1 else a_tool_call()

    monkeypatch.setattr(llm, "_post", post)
    llm.complete_with_tools(MSG, brain, "vendor/agent", READ_FILE)

    assert seen[1] == (
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "Bearer fallback-key",
    )


# ---------------------------------------------------------------------------
# verify_model
#
# A registry says what a provider publishes, which is not what an account can
# call. Measured on the shipped NVIDIA leg: a listed model answering
# `404 Not found for account`, two not on the chat route at all, and one
# answering `400 "auto" tool choice requires --enable-auto-tool-choice`.
# ---------------------------------------------------------------------------


def a_leg(brain):
    return config_module.fallback_leg(brain)


def test_a_model_that_calls_the_tool_passes(monkeypatch):
    both_keys(monkeypatch)

    with mock.patch.object(llm, "_post", return_value=a_tool_call()):
        assert llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/good", True) == ""


def test_prose_is_a_failure_when_the_role_needs_tools(monkeypatch):
    """The case no status code catches, and the reason the task names a file
    instead of asking a question. A model with no tool support does not error @
    it answers. So "it replied" is not the test."""
    both_keys(monkeypatch)

    with mock.patch.object(llm, "_post", return_value=ok()):
        reason = llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/talker", True)

    assert "prose" in reason
    assert "'ok'" in reason, "the reply is the evidence, so it is quoted"


def test_prose_is_fine_when_the_role_does_not_need_tools(monkeypatch):
    both_keys(monkeypatch)

    with mock.patch.object(llm, "_post", return_value=ok()):
        assert llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/talker", False) == ""


def test_a_provider_refusal_is_reported_in_its_own_words(monkeypatch):
    """`meta/llama-guard-4-12b`, measured: a 400 whose body names the server
    flag that is not set. That sentence is the whole value of having asked, so
    it has to reach the terminal.

    The first version of this test asserted `"400" in reason` and passed
    against `headline_of`, which returns `HTTP 400` and nothing else —
    `failure_headline` enriches 429 and no other status, so the actionable half
    was being dropped. A test that passes on the defect it is named for is
    worse than no test, so it now asserts the words.
    """
    both_keys(monkeypatch)
    refusal = failing(400)
    refusal.text = '{"message": "tool choice requires --enable-auto-tool-choice"}'

    with mock.patch.object(llm, "_post", return_value=refusal):
        reason = llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/guard", True)

    assert "400" in reason
    assert "--enable-auto-tool-choice" in reason, "the actionable half"


def test_a_model_the_account_cannot_reach_is_reported(monkeypatch):
    """`google/gemma-2b` is in NVIDIA's listing and answers `404 Not found for
    account`. A listing is a set of candidates, not a set of answers."""
    both_keys(monkeypatch)

    with mock.patch.object(llm, "_post", return_value=failing(404)):
        assert "404" in llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/listed", True)


def test_verification_is_one_line_so_it_can_sit_beside_a_list(monkeypatch):
    """It is printed under the picker's options, so a provider's wall of JSON
    would push the list off the screen. `headline_of` is what prevents it."""
    both_keys(monkeypatch)
    verbose = failing(500)
    verbose.text = "x" * 4000 + "\n" * 20

    with mock.patch.object(llm, "_post", return_value=verbose):
        reason = llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/loud", True)

    assert "\n" not in reason
    assert len(reason) < 300


def test_an_unkeyed_leg_says_so_rather_than_failing_oddly(monkeypatch):
    """Nothing is spent: the key is resolved before any request."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "primary-key")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    post = mock.Mock()

    with mock.patch.object(llm, "_post", post):
        reason = llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/any", True)

    assert "NVIDIA_API_KEY" in reason
    assert post.call_count == 0


def test_verification_does_not_borrow_the_fallback(monkeypatch):
    """It asks whether *this id on this endpoint* works. Falling back would
    answer about a different model and report it as a pass for this one."""
    both_keys(monkeypatch)
    post = mock.Mock(side_effect=[failing(404)] * 6)

    with mock.patch.object(llm, "_post", post):
        assert llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/dead", True) != ""

    assert {call.kwargs["json"]["model"] for call in post.call_args_list} == {
        "vendor/dead"
    }


def test_verification_sends_a_real_schema_not_a_toy_one(monkeypatch):
    """A made-up one-parameter tool would pass models that cannot handle the
    schema the agent actually sends."""
    both_keys(monkeypatch)
    seen = {}

    def post(url, headers=None, json=None, **_kwargs):
        seen.update(json)
        return a_tool_call()

    monkeypatch.setattr(llm, "_post", post)
    llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/good", True)

    names = [tool["function"]["name"] for tool in seen["tools"]]
    assert names == ["read_file"]
    assert seen["tools"] == READ_FILE, "ours, not a copy written for the check"


def test_verification_is_capped_well_below_the_completion_timeout(monkeypatch):
    """`brain.timeout` is 120s, which is right for a completion somebody is
    waiting on the result of and wrong for a check standing between a keystroke
    and a config write."""
    both_keys(monkeypatch)
    seen = {}

    def post(url, headers=None, json=None, timeout=None, **_kwargs):
        seen["timeout"] = timeout
        return a_tool_call()

    monkeypatch.setattr(llm, "_post", post)
    llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/good", True)

    assert seen["timeout"] == llm.VERIFY_TIMEOUT < BRAIN.timeout


# ---------------------------------------------------------------------------
# A transport failure leaves a trace, and costs one timeout rather than three
#
# Measured cost of not doing this: a hand-off died on "The read operation timed
# out" and `failures.jsonl` had no record of it, because `record_failure` only
# ever ran inside `if not response.is_success` and a transport failure never
# gets a response to be unsuccessful. Afterwards there was no way to tell
# whether the fallback had answered or stalled.
# ---------------------------------------------------------------------------


def test_a_transport_failure_is_recorded(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    log = tmp_path / "failures.jsonl"
    monkeypatch.setattr("majordomo.paths.failures_path", lambda: log)

    with mock.patch.object(llm, "_post", side_effect=httpx.ConnectError("refused")):
        with pytest.raises(llm.LLMError):
            llm.complete(MSG, NO_FALLBACK, "vendor/unreachable")

    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert records, "a failure that leaves no trace cannot be diagnosed afterwards"
    assert records[0]["status"] is None, "it never got as far as a status"
    assert "ConnectError" in records[0]["body"]
    assert records[0]["base_url"] == "https://openrouter.ai/api/v1"


def test_a_read_timeout_costs_one_attempt_and_still_falls_back(monkeypatch):
    """The connection was accepted and the server then stalled for the whole of
    `brain.timeout`. Asking the same stalled endpoint twice more spends two more
    timeouts — 120 seconds each, six minutes for one blip — to learn nothing.
    The other leg is a different provider and is the thing worth trying."""
    both_keys(monkeypatch)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    calls = []

    def post(url, headers=None, json=None, **_kwargs):
        calls.append(json["model"])
        if json["model"] == "vendor/stalled":
            raise httpx.ReadTimeout("The read operation timed out")
        return ok()

    monkeypatch.setattr(llm, "_post", post)
    assert llm.complete(MSG, BRAIN, "vendor/stalled") == "ok"

    assert calls.count("vendor/stalled") == 1, "one timeout, not three"
    assert calls[-1] == "nvidia/nemotron-3-ultra-550b-a55b"


def test_a_connect_timeout_keeps_its_retry(monkeypatch):
    """Nothing was accepted, the failure is cheap, and a dropped SYN is the
    case a second attempt genuinely fixes."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    post = mock.Mock(side_effect=[httpx.ConnectTimeout("no SYN"), ok()])

    with mock.patch.object(llm, "_post", post):
        assert llm.complete(MSG, NO_FALLBACK, "vendor/flaky") == "ok"

    assert post.call_count == 2


def test_a_log_that_cannot_be_written_does_not_fail_the_call(monkeypatch, tmp_path):
    """`record_failure` never raises, for the reason its docstring gives: a log
    is housekeeping, and housekeeping must not be why a call fails."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        "majordomo.paths.failures_path", lambda: tmp_path / "nope" / "x" / "f.jsonl"
    )

    def explode(*_a, **_k):
        raise OSError("read-only")

    monkeypatch.setattr("majordomo.jsonlog.append", explode, raising=False)

    post = mock.Mock(side_effect=[httpx.ConnectTimeout("x"), ok()])
    with mock.patch.object(llm, "_post", post):
        assert llm.complete(MSG, NO_FALLBACK, "vendor/flaky") == "ok"


# ---------------------------------------------------------------------------
# One readable line out of a provider's failure
#
# The first version printed the raw body. Running the picker against NVIDIA
# showed what that costs: three rejected picks printed 540 characters of JSON,
# most of it a function UUID and an account id, to say three times that a model
# was not found.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body, wanted",
    [
        (
            '{"status":404,"title":"Not Found","detail":"Function \'abc\': '
            'Not found for account \'XYZ\'"}',
            "Not found for account",
        ),
        (
            '{"object":"error","message":"tool choice requires '
            '--enable-auto-tool-choice","type":"BadRequestError"}',
            "--enable-auto-tool-choice",
        ),
        ('{"error":{"message":"upstream is away","code":503}}', "upstream is away"),
        ("404 page not found", "404 page not found"),
    ],
    ids=["nvidia routing 404", "nvidia model 400", "openrouter envelope", "plain prose"],
)
def test_the_provider_sentence_is_the_half_a_human_can_act_on(body, wanted):
    """Every shape measured against the two real providers. `detail`, `message`,
    a nested `error.message`, and a body that is not JSON at all — which is why
    the fallback is the flattened text rather than an apology."""
    reason = llm._provider_sentence(f"HTTP 404 the provider said: {body}")

    assert wanted in reason
    assert "{" not in reason, "the JSON is the part nobody can act on"


def test_the_provider_sentence_fits_under_a_terminal_width():
    """`keys.choose` truncates its labels at the terminal width, and this prints
    directly beneath them."""
    reason = llm._provider_sentence(
        'HTTP 500 the provider said: {"message": "' + "x" * 4000 + '"}'
    )

    assert len(reason) <= 120
    assert reason.endswith(chr(0x2026)), "visibly cut, not quietly"


def test_a_body_with_nothing_readable_keeps_what_there_is():
    """A provider that sends only machine fields. Saying `HTTP 400` is thin and
    inventing a sentence would be worse."""
    reason = llm._provider_sentence('HTTP 400 the provider said: {"code": 7, "ok": false}')

    assert "400" in reason


def test_an_empty_error_key_does_not_become_the_sentence():
    """`_error_envelope` records the same trap one function over: providers send
    `error: {}` beside real content, and an empty dict is falsy."""
    assert "{" not in llm._provider_sentence(
        'HTTP 400 the provider said: {"error": {}, "detail": "the real one"}'
    )
    assert "the real one" in llm._provider_sentence(
        'HTTP 400 the provider said: {"error": {}, "detail": "the real one"}'
    )


def test_a_model_too_slow_to_verify_is_told_it_was_too_slow(monkeypatch):
    """Latency is the one thing a single request cannot really measure, and the
    one thing the cap can still rule out.

    Measured: `minimaxai/minimax-m3.1-flash` answers this request in 103-114
    seconds across eight tries, so it fails here at 30 — which is the model the
    shipped default was chosen over. "The read operation timed out" describes a
    socket; "too slow" describes the decision, and the agent pays this once a
    step.
    """
    both_keys(monkeypatch)
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)

    with mock.patch.object(
        llm, "_post", side_effect=httpx.ReadTimeout("The read operation timed out")
    ):
        reason = llm.verify_model(BRAIN, a_leg(BRAIN), "vendor/slow", True)

    assert "30s" in reason
    assert "too slow" in reason
    assert "read operation" not in reason, "the decision, not the socket"


# ---------------------------------------------------------------------------
# A sentence that will be read again later
#
# These strings become `exc.headline`, then `agent.run`'s `stopped_because`,
# then permanent conversation content that every later turn resends. The model
# has no clock: `Session.messages` sends role and content only and drops
# `Turn.at`. So a distance is stale at the next turn and false twelve turns on.
# ---------------------------------------------------------------------------


def test_a_stored_limit_does_not_claim_to_be_perpetually_about_to_clear():
    """Measured on a real conversation: a *quota* report six hours old was
    restated as current, and the model declined a hand-off over it. The
    per-minute sentence was the worse case of the same shape — "in about 25s"
    is not stale when replayed, it is false."""
    said = llm._per_minute_sentence(25)

    assert "clears at" in said
    assert "in about" not in said
    # A clock time, with seconds, because `%H:%M` cannot express a one-minute
    # window and that is the whole range this limit lives in.
    clock = said.split("clears at ")[1].rstrip(".")
    hours, minutes, seconds = clock.split(":")
    assert all(part.isdigit() for part in (hours, minutes, seconds)), clock
    assert len(minutes) == len(seconds) == 2, clock


def test_both_per_minute_sites_say_the_same_thing(monkeypatch):
    """There were two raise sites holding byte-identical strings, which is how
    a wording change reaches one of them. The cap can arrive wearing a 429 or
    wearing a 200, and the sentence must not depend on which."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda _s: None)
    said = []

    import json as _json

    carried = _json.dumps(
        {
            "error": {
                "message": PER_MINUTE,
                "code": 429,
                "metadata": {"limit_source": "openrouter_free_tier_per_minute"},
            }
        }
    )
    for answer in (per_minute(), response_of(200, carried)):
        monkeypatch.setattr(llm, "_post", mock.Mock(return_value=answer))
        with pytest.raises(llm.RateLimited) as caught:
            llm.complete(MSG, NO_FALLBACK, "m")
        said.append(str(caught.value))

    # Both name a clock time; the times themselves may differ by a second.
    assert all("clears at" in one for one in said)
    assert len({one.split("clears at")[0] for one in said}) == 1


def test_a_429_headline_names_an_instant_too(monkeypatch):
    """The headline travels the same road: `failure_headline` -> `LLMError` ->
    `stopped_because` -> the transcript."""
    headline = llm.failure_headline(per_minute(), "vendor/busy")

    assert "clears at" in headline
    assert "in about" not in headline
    assert "\n" not in headline, "a headline is one line"


def test_a_long_429_distance_is_dated_and_a_short_one_is_not():
    """The first version of the absolute-time change rendered *any* distance a
    provider sent as a bare clock time, including a daily cap's twenty hours.
    "clears at 05:30" is the user's own stale sentence with the one part that
    made it checkable removed — and `failure_headline` is the one site that
    cannot know the distance in advance, which is why it is the one site that
    asks.
    """
    soon = llm.failure_headline(per_minute(), "vendor/busy")
    far = llm.failure_headline(limited(ACCOUNT_CAP, reset_in=20 * 3600), "m")

    # After "clears at", because "rate limited on vendor/busy" is also an " on "
    # and the first version of this test matched that instead.
    assert soon.split("clears at ")[1].count(":") == 2, soon
    assert " on " not in soon.split("clears at ")[1], (
        "a one-minute window needs seconds, not a date"
    )
    assert " on " in far.split("clears at ")[1], (
        "twenty hours away, so which day is the whole question"
    )


def test_the_stamp_arithmetic_lives_in_one_place():
    """Three call sites spelled out `now(utc) + timedelta` and `.astimezone()`,
    in two formats. The formats are a real decision — a per-minute window
    cannot be said in `%H:%M` and a daily cap cannot be read without a date —
    so they stay at the call sites and only the arithmetic moved."""
    import inspect

    source = inspect.getsource(llm)
    assert source.count("timedelta(seconds=seconds)") == 1, (
        "the arithmetic is duplicated again"
    )
    assert "_clock_time(seconds" in source


def test_a_limit_that_says_it_has_already_cleared_still_says_that():
    """Zero seconds is not an instant worth printing — the provider is saying
    the window has rolled, and a clock time would read as a wait."""
    headline = llm.failure_headline(per_minute(reset_in=0), "vendor/busy")

    assert "already cleared" in headline


# ---------------------------------------------------------------------------
# A server that rejects the `tools` payload
#
# Chat sends `chat_schemas()` on every turn now, and nothing retried without
# them: both legs spent, the turn answered nothing, and every message failed
# where before only `mj do` did. The sentence is `verify_model`'s own measured
# one -- a self-hosted vLLM started without --enable-auto-tool-choice.
# ---------------------------------------------------------------------------


def _refuses_tools(monkeypatch):
    """A transport that 400s any request carrying tools, and records each one."""
    sent = []

    def post(url, headers, json, timeout):
        sent.append("tools" in json)
        if "tools" in json:
            r = failing(400)
            r.text = '{"message": "tool choice requires --enable-auto-tool-choice"}'
            return r
        return ok()

    monkeypatch.setattr(llm, "_post", post)
    return sent


def test_a_server_that_rejects_tools_is_asked_again_without_them(monkeypatch):
    both_keys(monkeypatch)
    sent = _refuses_tools(monkeypatch)

    answer = llm.complete_detailed(MSG, BRAIN, BRAIN.chat_model, tools=[{"x": 1}])

    assert answer.text == "ok", "the turn has to be answered, not lost"
    # Both legs are tried with the tools first -- a 400 is not retryable, so it
    # breaks to the fallback -- and only then are the tools dropped. The drop is
    # the last request, once.
    assert sent == [True, True, False]


def test_the_tools_are_dropped_once_and_no_leg_is_paid_twice(monkeypatch):
    """`not extra` is the guard: the retry has no tools, so a second 400 on the
    retry cannot start a third attempt. Without it a server that 400s
    everything would spend both legs again on every continuation."""
    both_keys(monkeypatch)
    sent = []

    def post(url, headers, json, timeout):
        sent.append("tools" in json)
        r = failing(400)
        r.text = "{}"
        return r

    monkeypatch.setattr(llm, "_post", post)

    with pytest.raises(LLMError):
        llm.complete_detailed(MSG, BRAIN, BRAIN.chat_model, tools=[{"x": 1}])

    assert sent == [True, True, False, False]


def test_a_401_is_not_a_tools_problem_and_is_not_retried(monkeypatch):
    """Narrow on purpose. 400 means "the request was malformed as sent", which
    is a claim about the payload; every other failure is about the account, the
    quota or the wire, and dropping the tools would only hide it."""
    both_keys(monkeypatch)
    sent = []

    def post(url, headers, json, timeout):
        sent.append("tools" in json)
        return failing(401)

    monkeypatch.setattr(llm, "_post", post)

    with pytest.raises(LLMError):
        llm.complete_detailed(MSG, BRAIN, BRAIN.chat_model, tools=[{"x": 1}])

    assert all(sent), "nothing should have been sent without the tools"

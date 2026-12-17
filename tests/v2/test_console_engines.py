"""Decision Console: pick the engine by clicking, and keep a Jev key beside the Gemini key.

Varun's rule LD-19: every human choice is made in the UI, never by editing JSON
or passing CLI flags. The engine choice is offered on first run, defaults to
Gemini Decision 2, and the Laya escalation target is the user's choice.
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "plugins" / "qualixar-jev-decision-layer" / "runtime"
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from jev_auto.v2.user_policy import load_user_policy  # noqa: E402
from src.adl.api.decision_console import DecisionConsole  # noqa: E402

CSRF = "test-csrf"


class _Store:
    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def get(self, name: str) -> str | None:
        return self.items.get(name)

    def put(self, name: str, value: str) -> None:
        self.items[name] = value

    def delete(self, name: str) -> None:
        self.items.pop(name, None)


def _console(tmp_path: Path, store: _Store | None = None) -> DecisionConsole:
    return DecisionConsole(state_base=tmp_path, credential_store=store or _Store())


def _text(body: bytes) -> str:
    return body.decode("utf-8")


def test_policy_page_names_all_three_engines(tmp_path: Path) -> None:
    _, body = _console(tmp_path).handle_get("/v2/policy", CSRF)
    page = _text(body)
    for label in ("Gemini Decision 2", "Jev", "Laya"):
        assert label in page
    assert "name='default_engine'" in page
    assert "name='cascade_escalation_engine'" in page


def test_gemini_is_preselected_as_the_default_engine(tmp_path: Path) -> None:
    _, body = _console(tmp_path).handle_get("/v2/policy", CSRF)
    assert "value='gemini-decision-2' checked" in _text(body)


def test_saving_the_engine_choice(tmp_path: Path) -> None:
    console = _console(tmp_path)
    console.handle_post("/v2/policy", {
        "enabled": ["yes"], "providers": ["gemini-decision-2", "typesafe", "laya-mlx"],
        "default_engine": ["typesafe"], "cascade_escalation_engine": ["gemini-decision-2"],
        "media_egress": ["ask"],
    }, CSRF)
    pol = load_user_policy(tmp_path)
    assert pol["default_engine"] == "typesafe"
    assert pol["cascade_escalation_engine"] == "gemini-decision-2"
    assert "typesafe" in pol["cloud_providers_enabled"]


def test_choosing_a_default_engine_also_enables_it(tmp_path: Path) -> None:
    _console(tmp_path).handle_post("/v2/policy", {
        "enabled": ["yes"], "providers": ["gemini-decision-2"], "default_engine": ["typesafe"], "media_egress": ["ask"],
    }, CSRF)
    assert "typesafe" in load_user_policy(tmp_path)["cloud_providers_enabled"]


def test_an_unknown_engine_is_refused_and_nothing_is_saved(tmp_path: Path) -> None:
    status, body = _console(tmp_path).handle_post("/v2/policy", {
        "enabled": ["yes"], "providers": ["gemini-decision-2"], "default_engine": ["openrouter"], "media_egress": ["ask"],
    }, CSRF)
    assert status == 400
    assert "USER_POLICY_INVALID" in _text(body)
    assert load_user_policy(tmp_path) is None


def test_an_unknown_key_engine_is_refused(tmp_path: Path) -> None:
    store = _Store()
    status, _ = _console(tmp_path, store).handle_post(
        "/v2/keys", {"op": ["save"], "engine": ["openrouter"], "api_key": ["x" * 20]}, CSRF)
    assert status == 400 and store.items == {}


def test_overview_asks_for_the_engine_until_one_is_saved(tmp_path: Path) -> None:
    console = _console(tmp_path)
    _, before = console.handle_get("/v2", CSRF)
    assert "Choose your decision engine" in _text(before)
    console.handle_post("/v2/policy", {
        "enabled": ["yes"], "providers": ["gemini-decision-2"], "default_engine": ["gemini-decision-2"], "media_egress": ["ask"],
    }, CSRF)
    _, after = console.handle_get("/v2", CSRF)
    assert "Choose your decision engine" not in _text(after)


def test_jev_key_is_stored_and_removed_without_echo(tmp_path: Path) -> None:
    store = _Store()
    console = _console(tmp_path, store)
    secret = "ts_live_" + "z" * 32
    _, body = console.handle_post("/v2/keys", {"op": ["save"], "engine": ["typesafe"], "api_key": [secret]}, CSRF)
    assert store.items["typesafe"] == secret
    assert secret not in _text(body)
    assert "gemini-decision-2" not in store.items
    console.handle_post("/v2/keys", {"op": ["delete"], "engine": ["typesafe"]}, CSRF)
    assert "typesafe" not in store.items


def test_keys_page_shows_both_key_slots(tmp_path: Path) -> None:
    _, body = _console(tmp_path).handle_get("/v2/keys", CSRF)
    page = _text(body)
    assert "Gemini Decision 2" in page and "Jev" in page
    assert "value='typesafe'" in page


def test_gemini_key_form_still_works_without_an_engine_field(tmp_path: Path) -> None:
    store = _Store()
    _console(tmp_path, store).handle_post("/v2/keys", {"op": ["save"], "api_key": ["AIza" + "x" * 30]}, CSRF)
    assert "gemini-decision-2" in store.items

"""Contract tests for the pure helpers in server.py (run: npm run test:tools)."""

import json
import sys

import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import server  # noqa: E402


@pytest.fixture(autouse=True)
def _no_real_paid_coder(monkeypatch):
    """Never reach the user's real coder_paid settings, key or ledger: tests that want paid set their own fake."""
    monkeypatch.setattr(server, "_paid_coder", lambda: (None, object()))
    monkeypatch.setattr(server, "_paid_reviewer", lambda: (None, object()))


# --- _settings ---------------------------------------------------------------

def test_settings_defaults_without_file_or_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_NUM_CTX", raising=False)
    s = server._settings(tmp_path / "missing.json")
    assert s == {"model": "qwen3.8:27b", "num_ctx": 262144, "fallback_model": ""}   # 122b is opt-in (W07a)


def test_settings_env_overrides_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL", "env-model")
    monkeypatch.setenv("LOCAL_NUM_CTX", "65536")
    monkeypatch.setenv("LOCAL_FALLBACK_MODEL", "env-big")
    assert server._settings(tmp_path / "missing.json") == {
        "model": "env-model", "num_ctx": 65536, "fallback_model": "env-big"
    }


def test_settings_file_wins_and_missing_keys_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_NUM_CTX", "65536")
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    f = tmp_path / "local-llm.json"
    monkeypatch.delenv("LOCAL_FALLBACK_MODEL", raising=False)
    f.write_text(json.dumps({"model": "qwen3.5:122b-a10b", "fallback_model": ""}))
    assert server._settings(f) == {"model": "qwen3.5:122b-a10b", "num_ctx": 65536, "fallback_model": ""}


def test_settings_num_ctx_is_int_and_bad_json_ignored(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_NUM_CTX", raising=False)
    f = tmp_path / "local-llm.json"
    f.write_text(json.dumps({"num_ctx": "131072"}))
    assert server._settings(f)["num_ctx"] == 131072
    f.write_text("{not json")
    assert server._settings(f)["model"] == "qwen3.8:27b"
    assert server._settings(f)["num_ctx"] == 262144


def test_old_constants_removed():
    assert not hasattr(server, "MODEL")
    assert not hasattr(server, "NUM_CTX")


# --- escalation --------------------------------------------------------------

def test_escalation_prompt_contains_parts_in_order():
    p = server._escalation_prompt("SPEC TEXT", ["src/a.ts", "src/a.test.ts"], "ERR TEXT")
    parts = [
        "A local model could not make these checks pass. Fix the root cause with the smallest change.",
        "Edit only these files: src/a.ts, src/a.test.ts",
        "Do not weaken or delete tests. If a test contradicts the spec, fix the test and say so.",
        "If a test expects something an existing shared component or helper does not do (a different label, name or "
        "signature), the test is likely wrong: report it in your summary instead of rewriting working code to fit it.",
        "<spec>\nSPEC TEXT\n</spec>",
        "<failures>\nERR TEXT\n</failures>",
        "Finish with 1-3 lines: root cause, what you changed.",
    ]
    idx = [p.index(x) for x in parts]
    assert idx == sorted(idx)


def test_escalation_prompt_keeps_last_8000_chars_of_errors():
    errors = "A" * 5000 + "B" * 8000
    p = server._escalation_prompt("t", ["x.ts"], errors)
    assert "<failures>\n" + "B" * 8000 + "\n</failures>" in p
    assert "A" not in p.split("<failures>")[1]


def test_escalation_cmd_shape():
    cmd = server._escalation_cmd("PROMPT", ["src/a.ts", "src/b.ts"], ["npm run -s lint", "uv run pytest -q", "npm run -s lint"])
    assert cmd == [
        "claude", "-p", "PROMPT",
        "--model", server.ESCALATE_MODEL,
        "--output-format", "json",
        "--max-budget-usd", str(server.ESCALATE_BUDGET_USD),
        "--permission-mode", "default",
        "--allowedTools", "Read", "Grep", "Glob",
        "Bash(npm run -s lint)", "Bash(npm run -s lint *)", "Bash(uv run pytest -q)", "Bash(uv run pytest -q *)",
        "Edit(./src/a.ts)", "Edit(./src/b.ts)",
    ]


def test_escalation_prompt_names_the_configured_check_commands():
    p = server._escalation_prompt("T", ["a.py"], "E", ["uv run pytest -q", "ruff check ."])
    assert "Run the failing checks (uv run pytest -q / ruff check .) to confirm." in p


def test_parse_claude_json_success():
    out = json.dumps({"is_error": False, "result": "fixed import", "total_cost_usd": 0.12, "num_turns": 4})
    assert server._parse_claude_json(out) == {"ok": True, "summary": "fixed import", "cost_usd": 0.12, "turns": 4}


def test_parse_claude_json_error_flag_and_truncation():
    out = json.dumps({"is_error": True, "result": "x" * 1000})
    r = server._parse_claude_json(out)
    assert r["ok"] is False
    assert r["summary"] == "x" * 600
    assert r["cost_usd"] == 0.0 and r["turns"] == 0


def test_parse_claude_json_invalid():
    assert server._parse_claude_json("boom") == {"ok": False, "summary": "boom", "cost_usd": 0.0, "turns": 0}
    assert server._parse_claude_json("[1, 2]")["ok"] is False


def test_outside_changes():
    before = {"README.md"}
    after = {"README.md", "src/a.ts", "src/other.ts", "docs/x.md"}
    assert server._outside_changes(before, after, ["src/a.ts"]) == ["docs/x.md", "src/other.ts"]
    assert server._outside_changes(after, after, []) == []


def test_local_iterate_has_escalate_param():
    import inspect

    params = inspect.signature(server.local_iterate).parameters
    assert list(params)[-1] == "escalate"
    assert params["escalate"].default is True


# --- local_iterate escalation path (model, checks and claude are faked) ------

def _fake_loop(monkeypatch, check_results, esc_result):
    results = iter(check_results)
    calls = {"escalate": 0}
    monkeypatch.setattr(server, "ESCALATE", True)
    monkeypatch.setattr(server, "local_code", lambda *a, **k: "written: x\nnotes: n\nlog: l")
    monkeypatch.setattr(server, "_run_checks", lambda checks, tf: next(results))
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    monkeypatch.setattr(server, "_settings", lambda *a: {"model": "m", "num_ctx": 1, "fallback_model": ""})

    def fake_escalate(task, target_files, errors):
        calls["escalate"] += 1
        return esc_result

    monkeypatch.setattr(server, "_escalate", fake_escalate)
    return calls


ESC_OK = {"ok": True, "summary": "fixed it", "cost_usd": 0.25, "turns": 3, "outside": []}


def test_iterate_escalates_when_stuck_and_passes(monkeypatch):
    # write, round1 fail, round2 same fail -> STUCK -> escalate -> re-check passes
    calls = _fake_loop(monkeypatch, [(False, "Error: boom"), (False, "Error: boom"), (True, "")], ESC_OK)
    out = server.local_iterate("task", ["src/a.ts"], max_rounds=4, checks=["test"])
    assert calls["escalate"] == 1
    assert out.startswith("PASSED (escalated to Claude)")
    assert "escalation: model=" in out and "cost=$0.25 turns=3 summary: fixed it" in out
    assert "remaining:" not in out


def test_iterate_reports_failure_after_escalation(monkeypatch):
    esc = {**ESC_OK, "ok": False, "outside": ["src/other.ts"]}
    calls = _fake_loop(monkeypatch, [(False, "Error: boom"), (False, "Error: boom"), (False, "Error: still")], esc)
    out = server.local_iterate("task", ["src/a.ts"], max_rounds=4, checks=["test"])
    assert calls["escalate"] == 1
    assert out.startswith("STILL FAILING after escalation to Claude")
    assert "WARNING edited outside target_files: src/other.ts" in out
    assert "remaining:\nError: still" in out


def test_iterate_no_escalation_when_passing_or_disabled(monkeypatch):
    calls = _fake_loop(monkeypatch, [(True, "")], ESC_OK)
    assert server.local_iterate("task", ["src/a.ts"], checks=["test"]).startswith("PASSED\n")
    assert calls["escalate"] == 0
    calls = _fake_loop(monkeypatch, [(False, "Error: boom"), (False, "Error: boom")], ESC_OK)
    out = server.local_iterate("task", ["src/a.ts"], checks=["test"], escalate=False)
    assert out.startswith("STUCK") and calls["escalate"] == 0


# --- PR 24 wiring: conventions, code map, shrink guard, anchors ----------------

AGENTS_MD = "# Rules\n\n## Workflow\n- Claude only.\n\n## Local model pitfalls\n- Import everything.\n"


def _project_repo(tmp_path, monkeypatch, config: dict | None = None):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    files = {
        "AGENTS.md": AGENTS_MD,
        "src/game/rng.ts": "// Seeded RNG.\nexport function makeRng() {}\n",
        "tools/x.py": "print(1)\n",
    }
    if config is not None:
        files[".claude/local-llm.json"] = json.dumps(config)
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)


def test_code_prompt_sends_trimmed_conventions_then_codemap_then_task(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch)
    p = server._code_prompt("THE TASK", ["src/game/rng.ts"], [])
    assert "<codemap>\nsrc/game/rng.ts — Seeded RNG. · makeRng\n" in p
    assert "## Local model pitfalls" in p and "## Workflow" not in p
    assert p.index("<conventions>") < p.index("<codemap>") < p.index("<task>\nTHE TASK")


def test_code_prompt_for_targets_outside_conventions_for_has_codemap_but_no_conventions(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch)
    p = server._code_prompt("T", ["tools/x.py"], [])
    assert p.startswith("<codemap>\nsrc/")
    assert "## Local model pitfalls" not in p


def test_code_prompt_uses_configured_conventions_file_and_extensions(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch, {"conventions": "docs/RULES.md", "conventions_for": [".py"], "conventions_skip": []})
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/RULES.md").write_text("## Python\n- Type hints.\n")
    p = server._code_prompt("T", ["tools/x.py"], [])
    assert p.startswith("<conventions>\n## Python\n- Type hints.\n")
    assert "## Local model pitfalls" not in p


def test_code_prompt_without_conventions_file(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch, {"conventions": ""})
    assert server._code_prompt("T", ["src/game/rng.ts"], []).startswith("<codemap>")


def test_code_system_names_the_project_language():
    s = server.code_system({"language": "TypeScript (Vite monorepo)"})
    assert s.startswith("You are a senior software engineer working in a TypeScript (Vite monorepo) repo.\n")
    assert "OUTPUT FORMAT (strict)" in s


def test_auto_context_resolves_configured_aliases(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch, {"aliases": {"@core/": "packages/sim-core/src/"}})
    (tmp_path / "packages/sim-core/src").mkdir(parents=True)
    (tmp_path / "packages/sim-core/src/tick.ts").write_text("export const t = 1;\n")
    (tmp_path / "packages/sim-core/src/index.ts").write_text("export * from './tick';\n")
    (tmp_path / "app.ts").write_text(
        "import { t } from '@core/tick';\nimport * as core from '@core';\nimport { r } from './src/game/rng';\n"
    )
    assert server._auto_context(["app.ts"], []) == ["packages/sim-core/src/tick.ts", "src/game/rng.ts"]


def test_auto_context_default_alias_is_at_slash_to_src(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch)
    (tmp_path / "src/app.ts").write_text("import { makeRng } from '@/game/rng';\n")
    assert server._auto_context(["src/app.ts"], []) == ["src/game/rng.ts"]


def test_run_checks_runs_configured_commands_in_root(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch, {
        "checks": {"ok": "true", "bad": "echo boom >&2; exit 3", "unit": "printf '%s\\n' args:"},
        "test_check": "unit",
    })
    assert server._run_checks(["ok"], []) == (True, "")
    ok, err = server._run_checks(["ok", "bad"], [])
    assert not ok and err == "### bad: echo boom >&2; exit 3\nboom"
    (tmp_path / "pwd.sh").write_text("pwd; exit 1\n")
    _project_repo(tmp_path, monkeypatch, {"checks": {"where": "sh pwd.sh"}})
    assert server._run_checks(["where"], []) == (False, f"### where: sh pwd.sh\n{tmp_path}")


def test_run_checks_lint_warnings_fail(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch, {"checks": {"lint": "echo '1 warning'"}})
    ok, err = server._run_checks(["lint"], [])
    assert not ok and "1 warning" in err


def test_run_checks_appends_test_filter_to_test_check(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch, {"checks": {"test": "echo got; false"}})
    ok, err = server._run_checks(["test"], ["a b.ts"])
    assert err == "### test: echo got; false 'a b.ts'\ngot"


def test_default_checks_come_from_project(tmp_path, monkeypatch):
    _project_repo(tmp_path, monkeypatch, {"default_checks": ["unit"]})
    assert server._default_checks() == ["unit"]


def test_settings_default_path_comes_from_project_settings_path(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setenv("LOCAL_LLM_SETTINGS", str(tmp_path / "machine.json"))
    monkeypatch.delenv("LOCAL_MODEL", raising=False)
    (tmp_path / "machine.json").write_text(json.dumps({"model": "from-machine"}))
    assert server._settings()["model"] == "from-machine"


def test_git_changed_runs_in_the_given_root(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "new.txt").write_text("x")
    assert server._git_changed(tmp_path) == {"new.txt"}


def _repo(tmp_path, monkeypatch, files: dict[str, str]):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)


BIG = "\n".join(f"line {i}" for i in range(40)) + "\n"


def test_apply_output_refuses_whole_file_write_that_loses_most_of_a_file(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"big.py": BIG})
    res = server._apply_output('<file path="big.py">\nline 0\nline 1\n</file>', ["big.py"], False)
    assert res["written"] == []
    assert res["refused"] == ["big.py: refused whole-file write (41 -> 3 lines); use <edit> blocks for changes to existing files"]
    assert (tmp_path / "big.py").read_text() == BIG


def test_apply_output_still_writes_new_and_growing_files(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"small.py": "a\n"})
    out = '<file path="new.py">\nx = 1\n</file>\n<file path="small.py">\na\nb\n</file>'
    res = server._apply_output(out, ["new.py", "small.py"], False)
    assert res["refused"] == []
    assert (tmp_path / "new.py").read_text() == "x = 1\n"
    assert (tmp_path / "small.py").read_text() == "a\nb\n"


def test_local_code_reports_refused_writes(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"big.py": BIG})
    reply = {"message": {"content": '<file path="big.py">\nx\n</file>\n<notes>\n- n\n</notes>'}}
    monkeypatch.setattr(server, "_chat", lambda *a, **k: reply)
    monkeypatch.setattr(server, "_log", lambda *a, **k: "log.md")
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    out = server.local_code("t", ["big.py"])
    assert "\nREFUSED: big.py: refused whole-file write (41 -> 2 lines)" in out


def test_local_iterate_has_anchors_param_before_escalate():
    import inspect

    params = list(inspect.signature(server.local_iterate).parameters)
    assert params[-3:] == ["anchors", "fallback", "escalate"]


def _fake_writes(monkeypatch, reports_and_writes, check_ok=True):
    """local_code fake: each call returns the next report and applies the next {path: text} write."""
    seq = iter(reports_and_writes)
    calls = {"code": 0, "escalate": 0}

    def fake_code(*a, **k):
        calls["code"] += 1
        report, writes = next(seq)
        for rel, text in writes.items():
            (server.ROOT / rel).write_text(text)
        return report

    monkeypatch.setattr(server, "ESCALATE", True)
    monkeypatch.setattr(server, "local_code", fake_code)
    monkeypatch.setattr(server, "_run_checks", lambda checks, tf: (check_ok, "" if check_ok else "Error: x"))
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    monkeypatch.setattr(server, "_settings", lambda *a: {"model": "m", "num_ctx": 1, "fallback_model": ""})

    def fake_escalate(*a, **k):
        calls["escalate"] += 1
        return {"ok": False, "summary": "s", "cost_usd": 0.0, "turns": 0, "outside": []}

    monkeypatch.setattr(server, "_escalate", fake_escalate)
    return calls


def test_iterate_fails_round_when_anchor_untouched_then_passes_once_edited(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"f.py": BIG})
    edited = BIG.replace("line 10\n", "line ten\n")
    calls = _fake_writes(monkeypatch, [("written: NONE\nnotes: n", {}), ("edited: f.py (1 edit)\nnotes: n", {"f.py": edited})])
    out = server.local_iterate("t", ["f.py"], checks=["test"], anchors=["f.py: line 10"])
    assert out.startswith("PASSED\n")
    assert calls["code"] == 2 and calls["escalate"] == 0
    assert "### tooling\nerror: f.py: not edited near anchor: line 10" in out


def test_iterate_fails_round_on_failed_edit_even_when_checks_pass(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"f.py": BIG})
    bad = "edited: NONE\nEDITS FAILED (search text not found once): f.py: search matched 0x, starts 'x'\nnotes: n"
    calls = _fake_writes(monkeypatch, [(bad, {}), ("edited: f.py (1 edit)\nnotes: n", {})])
    out = server.local_iterate("t", ["f.py"], checks=["test"])
    assert out.startswith("PASSED\n")
    assert calls["code"] == 2
    assert "error: EDITS FAILED (search text not found once): f.py" in out


def test_iterate_anchor_problems_reach_escalation(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"f.py": BIG})
    calls = _fake_writes(monkeypatch, [("written: NONE\nnotes: n", {})] * 3)
    out = server.local_iterate("t", ["f.py"], checks=["test"], anchors=["f.py: line 10"])
    assert out.startswith("STILL FAILING after escalation to Claude")
    assert calls["escalate"] == 1
    assert "remaining:\n### tooling\nerror: f.py: not edited near anchor: line 10" in out


# --- PR 25: malformed blocks, per-call model, fallback model ---------------------

def test_local_code_reports_malformed_blocks(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"a.ts": "x\n"})
    bad = '<edit path="a.ts">\n<search>\nx\n</search>\n<replace>\ny\n</search>\n</edit>\n<notes>\n- n\n</notes>'
    monkeypatch.setattr(server, "_chat", lambda *a, **k: {"message": {"content": bad}})
    monkeypatch.setattr(server, "_log", lambda *a, **k: "log.md")
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    out = server.local_code("t", ["a.ts"])
    assert "\nMALFORMED: 1 block(s) could not be read;" in out
    assert (tmp_path / "a.ts").read_text() == "x\n"


def test_chat_uses_model_override(monkeypatch):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": ""}}

    def fake_post(url, json, timeout):
        sent.update(json)
        return Resp()

    monkeypatch.setattr(server.httpx, "post", fake_post)
    monkeypatch.setattr(server, "_settings", lambda *a: {"model": "m", "num_ctx": 7, "fallback_model": ""})
    server._chat("sys", "user")
    assert sent["model"] == "m" and sent["options"]["num_ctx"] == 7
    server._chat("sys", "user", model="big")
    assert sent["model"] == "big"


def test_local_code_passes_model_to_chat_and_stats_show_it(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"a.ts": "x\n"})
    seen = {}

    def fake_chat(system, prompt, **k):
        seen.update(k)
        return {"model": k.get("model") or "m", "message": {"content": "<notes>\n- n\n</notes>"}}

    monkeypatch.setattr(server, "_chat", fake_chat)
    monkeypatch.setattr(server, "_log", lambda *a, **k: "log.md")
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    out = server.local_code("t", ["a.ts"], model="big")
    assert seen.get("model") == "big"
    assert out.startswith("model=big ")


def _fake_fallback(monkeypatch, check_results, fallback_model="big", fail_fallback=False):
    results = iter(check_results)
    calls = {"models": [], "escalate": 0}

    def fake_code(*a, **k):
        if fail_fallback and k.get("model"):
            raise server.httpx.HTTPError("model not found")
        calls["models"].append(k.get("model"))
        return "edited: a.ts (1 edit)\nnotes: n"

    monkeypatch.setattr(server, "ESCALATE", True)
    monkeypatch.setattr(server, "local_code", fake_code)
    monkeypatch.setattr(server, "_run_checks", lambda checks, tf: next(results))
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    monkeypatch.setattr(server, "_settings", lambda *a: {"model": "m", "num_ctx": 1, "fallback_model": fallback_model})

    def fake_escalate(*a, **k):
        calls["escalate"] += 1
        return {"ok": True, "summary": "s", "cost_usd": 0.1, "turns": 1, "outside": []}

    monkeypatch.setattr(server, "_escalate", fake_escalate)
    return calls


def test_iterate_hands_stuck_task_to_fallback_model_before_claude(monkeypatch):
    fail = (False, "Error: boom")
    # round 1 fail, round 2 same -> STUCK; fallback round 3 fail, fix with big, round 4 passes
    calls = _fake_fallback(monkeypatch, [fail, fail, fail, (True, "")])
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert out.startswith("PASSED (fallback model big)")
    assert calls["models"] == [None, None, "big"]
    assert calls["escalate"] == 0
    assert "fallback: STUCK (same failures two rounds in a row) with m; handing over to big" in out


def test_iterate_escalates_when_fallback_also_fails(monkeypatch):
    fail = (False, "Error: boom")
    calls = _fake_fallback(monkeypatch, [fail, fail, fail, fail, (True, "")])
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert calls["models"] == [None, None, "big"]
    assert calls["escalate"] == 1
    assert out.startswith("PASSED (escalated to Claude)")


def test_iterate_skips_fallback_when_off_same_or_disabled(monkeypatch):
    fail = (False, "Error: boom")
    for fb, flag in [("", True), ("m", True), ("big", False)]:
        calls = _fake_fallback(monkeypatch, [fail, fail, (True, "")], fallback_model=fb)
        out = server.local_iterate("task", ["a.ts"], checks=["test"], fallback=flag)
        assert calls["models"] == [None, None], fb
        assert calls["escalate"] == 1 and "fallback:" not in out


def test_iterate_fallback_error_is_logged_and_claude_still_runs(monkeypatch):
    fail = (False, "Error: boom")
    calls = _fake_fallback(monkeypatch, [fail, fail, fail, (True, "")], fail_fallback=True)
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert "fallback failed (big): model not found" in out
    assert calls["escalate"] == 1
    assert out.startswith("PASSED (escalated to Claude)")


def test_apply_output_refuses_edit_that_adds_stray_tags(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {"a.py": "x = 1\n"})
    out = '<edit path="a.py">\n<search>\nx = 1\n</search>\n<replace>\nx = 2\n</search>\n<replace>\nx = 3\n</replace>\n</edit>'
    res = server._apply_output(out, ["a.py"], False)
    assert res["edited"] == []
    assert res["refused"] == [
        "a.py: refused: the change adds output-format tag lines (</search>, <replace>); "
        "a block was probably not closed properly"
    ]
    assert (tmp_path / "a.py").read_text() == "x = 1\n"


def test_apply_output_refuses_file_write_with_stray_tags(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, {})
    res = server._apply_output('<file path="n.py">\nx = 1\n</edit>\ny = 2\n</file>', ["n.py"], False)
    assert res["written"] == [] and len(res["refused"]) == 1
    assert not (tmp_path / "n.py").exists()


def test_output_limit_defaults_to_32k():
    import os

    assert server.NUM_PREDICT == int(os.environ.get("LOCAL_NUM_PREDICT", "32768"))


def test_review_and_verify_use_the_configured_output_limit(tmp_path, monkeypatch):
    import subprocess

    _repo(tmp_path, monkeypatch, {"a.py": "x = 1\n"})
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"], cwd=tmp_path, check=True)
    (tmp_path / "a.py").write_text("x = 2\n")
    monkeypatch.setattr(server, "NUM_PREDICT", 40000)
    seen = []
    finding = {"file": "a.py", "line": 1, "evidence": "x = 2", "summary": "s", "failure_scenario": "f"}

    def fake_chat(system, prompt, **k):
        seen.append(k.get("num_predict"))
        if system == server.VERIFY_SYSTEM:
            return {"message": {"content": json.dumps({"valid": True, "reason": "r"})}}
        return {"message": {"content": json.dumps({"findings": [finding]})}}

    monkeypatch.setattr(server, "_chat", fake_chat)
    monkeypatch.setattr(server, "_log", lambda *a, **k: "log.md")
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    server.local_review(base="HEAD")
    assert seen == [40000, 40000]


# --- W07a: paid coding fallback (OpenRouter) between the local model and Claude -------------

from coder_paid import PaidConfig  # noqa: E402
from openrouter import ProviderError  # noqa: E402

PAID = PaidConfig(model="x/coder", prompt_per_m=1.0, completion_per_m=2.0, max_tokens=32768, timeout_s=600.0)


def _fake_paid(monkeypatch, check_results, cfg=PAID, eligible=(True, ""), fallback_model="", paid_error=None):
    results = iter(check_results)
    calls = {"models": [], "escalate": 0}

    def fake_code(*a, **k):
        model = k.get("model")
        if paid_error and model and model.startswith("openrouter:"):
            raise paid_error
        calls["models"].append(model)
        return "edited: a.ts (1 edit)\nnotes: n"

    monkeypatch.setattr(server, "ESCALATE", True)
    monkeypatch.setattr(server, "local_code", fake_code)
    monkeypatch.setattr(server, "_run_checks", lambda checks, tf: next(results))
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    monkeypatch.setattr(server, "_settings", lambda *a: {"model": "m", "num_ctx": 1, "fallback_model": fallback_model})
    monkeypatch.setattr(server, "_paid_coder", lambda: (cfg, object()))
    monkeypatch.setattr(server, "_paid_env", lambda: {"OPENROUTER_API_KEY": "k"})
    monkeypatch.setattr(server, "paid_eligible", lambda c, env, led, est: eligible)

    def fake_escalate(*a, **k):
        calls["escalate"] += 1
        return {"ok": True, "summary": "s", "cost_usd": 0.1, "turns": 1, "outside": []}

    monkeypatch.setattr(server, "_escalate", fake_escalate)
    return calls


FAIL = (False, "Error: boom")


def test_paid_fallback_runs_after_local_and_before_claude(monkeypatch):
    # write; r1 fail, r2 same -> STUCK; paid: check fails, fix with paid, check passes
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, (True, "")])
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert out.startswith("PASSED (paid model openrouter:x/coder)")
    assert calls["models"] == [None, None, "openrouter:x/coder"]
    assert calls["escalate"] == 0
    assert "paid fallback: STUCK (same failures two rounds in a row) with m; handing over to openrouter:x/coder" in out


def test_paid_fallback_gets_at_most_paid_rounds(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, (False, "Error: other"), (False, "Error: third"), (True, "")])
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert calls["models"].count("openrouter:x/coder") == server.PAID_ROUNDS == 2
    assert calls["escalate"] == 1 and out.startswith("PASSED (escalated to Claude)")


def test_122b_not_used_when_paid_ran_and_failed(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, (False, "Error: other"), (False, "Error: third"), (True, "")],
                       fallback_model="big")
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert "big" not in calls["models"]
    assert "local fallback skipped (big): only used when the paid budget is exhausted" in out
    assert calls["escalate"] == 1


def test_122b_used_when_paid_budget_is_exhausted(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, (True, "")], fallback_model="big",
                       eligible=(False, "budget: $0.01 left today, needs $0.20"))
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert calls["models"] == [None, None, "big"]
    assert out.startswith("PASSED (fallback model big)")


@pytest.mark.parametrize("kind,status", [("budget", None), ("credits", 402)])
def test_122b_used_when_openrouter_reports_no_money(monkeypatch, kind, status):
    # r1 fail, r2 same -> STUCK; paid round: check fails, the paid call raises; 122b round: check fails, fix, passes
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, FAIL, (True, "")], fallback_model="big",
                       paid_error=ProviderError(kind, "out of money", status))
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert "big" in calls["models"] and out.startswith("PASSED (fallback model big)")


def test_122b_not_used_on_other_paid_errors(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, (True, "")], fallback_model="big",
                       paid_error=ProviderError("rate-limit", "slow down", 429))
    server.local_iterate("task", ["a.ts"], checks=["test"])
    assert "big" not in calls["models"] and calls["escalate"] == 1


def test_122b_not_used_when_paid_skipped_for_missing_key(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, (True, "")], fallback_model="big", eligible=(False, "no OPENROUTER_API_KEY"))
    server.local_iterate("task", ["a.ts"], checks=["test"])
    assert "big" not in calls["models"]


def test_122b_as_before_when_no_paid_coder_configured(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, (True, "")], cfg=None, fallback_model="big")
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert calls["models"] == [None, None, "big"] and out.startswith("PASSED (fallback model big)")


def test_paid_not_configured_is_silent(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, (True, "")], cfg=None)
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert calls["models"] == [None, None] and "paid fallback" not in out
    assert calls["escalate"] == 1


def test_paid_not_eligible_is_logged_and_skipped(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, (True, "")], eligible=(False, "budget: $0.01 left today, needs $0.20"))
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert "paid fallback skipped (openrouter:x/coder): budget: $0.01 left today, needs $0.20" in out
    assert calls["models"] == [None, None] and calls["escalate"] == 1


def test_paid_provider_error_is_logged_and_claude_still_runs(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, FAIL, (True, "")], paid_error=ProviderError("rate-limit", "slow down", 429))
    out = server.local_iterate("task", ["a.ts"], checks=["test"])
    assert "paid fallback failed (openrouter:x/coder): rate-limit: slow down" in out
    assert calls["escalate"] == 1


def test_fallback_false_disables_paid_too(monkeypatch):
    calls = _fake_paid(monkeypatch, [FAIL, FAIL, (True, "")])
    server.local_iterate("task", ["a.ts"], checks=["test"], fallback=False)
    assert calls["models"] == [None, None]


def test_chat_routes_paid_models_to_openrouter(monkeypatch):
    seen = {}

    def fake_paid_chat(system, user, cfg, ledger, env, post, num_predict):
        seen.update(system=system, user=user, cfg=cfg, num_predict=num_predict, env=env)
        return {"model": "openrouter:x/coder", "message": {"content": "ok"}}

    monkeypatch.setattr(server, "_paid_coder", lambda: (PAID, object()))
    monkeypatch.setattr(server, "_paid_env", lambda: {"OPENROUTER_API_KEY": "k"})
    monkeypatch.setattr(server, "paid_chat", fake_paid_chat)
    monkeypatch.setattr(server.httpx, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no ollama")))
    data = server._chat("sys", "usr", model="openrouter:x/coder", num_predict=1234)
    assert data["message"]["content"] == "ok"
    assert (seen["system"], seen["user"], seen["cfg"], seen["num_predict"]) == ("sys", "usr", PAID, 1234)


def test_chat_paid_model_without_config_raises(monkeypatch):
    monkeypatch.setattr(server, "_paid_coder", lambda: (None, object()))
    try:
        server._chat("s", "u", model="openrouter:x/coder")
    except ProviderError as e:
        assert e.kind == "no-config"
    else:
        raise AssertionError("expected ProviderError")


def test_paid_env_reads_key_file_when_env_has_none(tmp_path, monkeypatch):
    f = tmp_path / "openrouter.env"
    f.write_text("# comment\nOPENROUTER_API_KEY=sk-or-file\n")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(server, "OPENROUTER_ENV_FILE", f)
    assert server._paid_env()["OPENROUTER_API_KEY"] == "sk-or-file"
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    assert server._paid_env()["OPENROUTER_API_KEY"] == "sk-or-env"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(server, "OPENROUTER_ENV_FILE", tmp_path / "missing.env")
    assert "OPENROUTER_API_KEY" not in server._paid_env()


def test_status_shows_paid_fallback(monkeypatch):
    class L:
        cap_usd = 5.0
        def spent_today(self): return 0.25
        def remaining(self): return 4.75
    monkeypatch.setattr(server, "_paid_coder", lambda: (PAID, L()))
    monkeypatch.setattr(server.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(server.httpx.HTTPError("down")))
    out = server.local_status()
    assert "paid fallback: openrouter:x/coder | today $0.25 spent, $4.75 left of $5.00" in out
    monkeypatch.setattr(server, "_paid_coder", lambda: (None, L()))
    assert "paid fallback: off" in server.local_status()


# --- W07b: paid review route ---------------------------------------------------------

from openrouter import ProviderError  # noqa: E402
from paid import PaidConfig  # noqa: E402

REVIEWER = PaidConfig(model="x/reviewer", prompt_per_m=1.0, completion_per_m=2.0, max_tokens=8192, timeout_s=300.0)
LOCAL_REPLY = {"model": "m", "message": {"content": '{"findings": []}'}}


def _review_route(monkeypatch, cfg=REVIEWER, eligible=(True, ""), paid=None):
    """Fake the reviewer config, eligibility, paid call and local chat; return the call record."""
    calls = {"local": [], "paid": []}
    monkeypatch.setattr(server, "_paid_reviewer", lambda: (cfg, "LEDGER"))
    monkeypatch.setattr(server, "_paid_env", lambda: {"OPENROUTER_API_KEY": "k"})
    monkeypatch.setattr(server, "paid_eligible", lambda c, env, ledger, est: eligible)

    def fake_paid(system, user, schema, c, ledger, env, post):
        calls["paid"].append((system, user, schema, c, ledger))
        if isinstance(paid, Exception):
            raise paid
        return paid or {"model": "openrouter:x/reviewer", "message": {"content": '{"findings": []}'}, "_cost_usd": 0.0042}

    def fake_local(system, user, **k):
        calls["local"].append((system, user, k))
        return LOCAL_REPLY

    monkeypatch.setattr(server, "paid_review_chat", fake_paid)
    monkeypatch.setattr(server, "_chat", fake_local)
    return calls


def test_review_chat_local_when_not_configured(monkeypatch):
    calls = _review_route(monkeypatch, cfg=None, eligible=(False, "not configured"))
    data, note = server._review_chat("S", "U", {"type": "object"}, 0.2)
    assert data is LOCAL_REPLY
    assert calls["paid"] == []
    assert calls["local"][0][:2] == ("S", "U")
    assert calls["local"][0][2]["fmt"] == {"type": "object"}
    assert calls["local"][0][2]["temperature"] == 0.2
    assert note == "local (paid review: not configured)"


def test_review_chat_uses_paid_when_eligible(monkeypatch):
    calls = _review_route(monkeypatch)
    data, note = server._review_chat("S", "U", {"type": "object"}, 0.2)
    assert data["model"] == "openrouter:x/reviewer"
    assert calls["local"] == []
    assert calls["paid"] == [("S", "U", {"type": "object"}, REVIEWER, "LEDGER")]
    assert note == "openrouter:x/reviewer ($0.0042)"


def test_review_chat_local_when_over_budget(monkeypatch):
    calls = _review_route(monkeypatch, eligible=(False, "budget: $0.00 left today, needs $0.02"))
    data, note = server._review_chat("S", "U", {}, 0.1)
    assert data is LOCAL_REPLY and calls["paid"] == []
    assert note == "local (paid review: budget: $0.00 left today, needs $0.02)"


def test_review_chat_falls_back_to_local_on_provider_error(monkeypatch):
    calls = _review_route(monkeypatch, paid=ProviderError("credits", "out of credits", 402))
    data, note = server._review_chat("S", "U", {}, 0.1)
    assert data is LOCAL_REPLY
    assert len(calls["paid"]) == 1 and len(calls["local"]) == 1
    assert note.startswith("local (paid review failed: ")


def test_local_review_reports_the_reviewer_and_verifies_through_the_same_route(tmp_path, monkeypatch):
    import subprocess

    _repo(tmp_path, monkeypatch, {"a.py": "x = 1\n"})
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "add", "."],
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "i"]):
        subprocess.run(cmd, cwd=tmp_path, check=True)
    (tmp_path / "a.py").write_text("x = 2\n")
    finding = {"file": "a.py", "line": 1, "evidence": "x = 2", "summary": "s", "failure_scenario": "f"}
    replies = iter([
        {"model": "openrouter:x/reviewer", "message": {"content": json.dumps({"findings": [finding]})}, "_cost_usd": 0.01},
        {"model": "openrouter:x/reviewer", "message": {"content": '{"valid": true, "reason": "r"}'}, "_cost_usd": 0.001},
    ])
    calls = _review_route(monkeypatch, paid=None)
    monkeypatch.setattr(server, "paid_review_chat", lambda *a: (calls["paid"].append(a), next(replies))[1])
    monkeypatch.setattr(server, "_log", lambda *a, **k: "log.md")
    monkeypatch.setattr(server, "_metric", lambda *a, **k: None)
    out = server.local_review()
    assert "reviewer: openrouter:x/reviewer ($0.0100)" in out
    assert len(calls["paid"]) == 2 and calls["local"] == []
    assert calls["paid"][1][0] == server.VERIFY_SYSTEM
    assert '"verifier": "r"' in out


def test_status_shows_paid_review(monkeypatch):
    monkeypatch.setattr(server.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(server.httpx.HTTPError("down")))
    monkeypatch.setattr(server, "_paid_reviewer", lambda: (REVIEWER, object()))
    assert "\npaid review: openrouter:x/reviewer\n" in server.local_status()
    monkeypatch.setattr(server, "_paid_reviewer", lambda: (None, object()))
    assert "\npaid review: off (no review_paid in settings)\n" in server.local_status()

"""Coverage for pinned dev capture and candidate evidence."""

import json
import shutil
from pathlib import Path

import pytest
from test_ppu_functional import ROOT, functional, metric
from test_ppu_functional_results import results
from test_ppu_quick import BASE_SHA, BRANCH, CONTROL_SHA, auth, context

DEV_REF = "refs/heads/dev"
CAPTURE = {
    "test_kind": "functional",
    "functional_mode": "regression",
    "functional_scope": "L0",
    "functional_dev_sha": BASE_SHA,
}


def capture_api(path):
    if path.startswith("collaborators/"):
        return {"permission": "write"}
    branches = {"git/ref/heads/main": CONTROL_SHA, "git/ref/heads/dev": BASE_SHA}
    return {"object": {"sha": branches[path]}}


def test_capture_is_bound_to_the_current_dev_snapshot_and_fresh_run(monkeypatch):
    decision = auth.authorize({}, CAPTURE, context(), capture_api)
    assert decision["target_sha"] == decision["golden_capture_dev_sha"] == BASE_SHA
    assert decision["control_sha"] == CONTROL_SHA
    assert decision["pr_number"] == 0
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    assert auth.execution_guard(decision, capture_api)
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    assert not auth.execution_guard(decision, capture_api)
    with pytest.raises(ValueError, match="current trusted main and dev"):
        auth.authorize({}, CAPTURE, {**context(), "run_attempt": "2"}, capture_api)
    with pytest.raises(ValueError, match="current trusted main and dev"):
        auth.authorize({}, {**CAPTURE, "functional_dev_sha": "d" * 40}, context(), capture_api)


@pytest.mark.parametrize(
    "changes",
    [
        {"test_kind": "unit"},
        {"pr_number": "7"},
        {"functional_mode": "assets"},
        {"functional_scope": "auto"},
        {"functional_repeat": 2},
        {"functional_dev_sha": "dev"},
    ],
)
def test_capture_rejects_other_admission_routes_and_partial_work(changes):
    with pytest.raises(ValueError):
        auth.authorize({}, {**CAPTURE, **changes}, context(), capture_api)
    with pytest.raises(ValueError, match="trusted main"):
        auth.authorize({}, CAPTURE, context(ref=DEV_REF), capture_api)
    assert BRANCH != DEV_REF


def test_capture_uses_main_selection_and_dev_config_without_dev_goldens(tmp_path):
    ordinary = functional.select_config({"functional_mode": "regression", "functional_scope": "L0"})
    expected = functional.catalogue(ROOT, ROOT, ordinary)["functional"]
    tokenizer_sources = Path("megatron/core/tokenizers")
    shutil.copytree(ROOT / tokenizer_sources, tmp_path / tokenizer_sources)
    for case in expected.values():
        for key in ("config_path", "training_script"):
            relative = Path(case[key])
            (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, tmp_path / relative)
    captures = functional.catalogue(tmp_path, ROOT, functional.select_config(CAPTURE))["functional"]
    assert [row["name"] for row in captures.values()] == [row["name"] for row in expected.values()]
    for row in captures.values():
        assert row["observation"] == "golden_capture"
        assert row["effective_train_iters"] == row["train_iters"]
        assert row["golden_sha256"] is None
        assert not (tmp_path / row["golden_path"]).exists()
    with pytest.raises(ValueError, match="baseline inventory is empty"):
        functional.catalogue(tmp_path, ROOT, ordinary)


@pytest.mark.parametrize("bad", ["nan", "legacy", "missing", "short"])
def test_capture_rejects_incomplete_or_non_finite_required_metrics(tmp_path, bad):
    path = tmp_path / "observation.json"
    values = {"lm loss": metric(precision="full"), "num-zeros": metric(precision="full")}
    if bad == "nan":
        values["lm loss"]["values"]["4"] = "nan"
    elif bad == "legacy":
        del values["num-zeros"]["value_precision"]
    elif bad == "missing":
        del values["num-zeros"]
    else:
        values["num-zeros"] = metric(end=3, precision="full")
    path.write_text(json.dumps(values))
    case = {"name": "gpt/example", "metrics": ["lm loss", "num-zeros"], "effective_train_iters": 4}
    with pytest.raises(ValueError, match="Incomplete or non-finite golden capture"):
        results.golden_candidate(path, case)


def test_candidate_artifact_keeps_full_precision_and_reports_missing_cases(tmp_path):
    def case(name, case_id):
        return {
            "name": name,
            "id": case_id,
            "golden_path": f"tests/functional_tests/test_cases/{name}/golden_values_dev_m890.json",
            "metrics": ["lm loss"],
            "effective_train_iters": 4,
        }

    captured, missing = case("gpt/ready", "functional-000"), case("gpt/missing", "functional-001")
    manifest = {
        "functional": {row["id"]: row for row in (captured, missing)},
        "identity": {"target_sha": BASE_SHA},
        "config": {"scope": "all"},
    }
    summary = {
        "success": False,
        "manifest_sha256": "d" * 64,
        "cases": [{"success": True, "attempts": [{"index": 1}]}, {"success": False}],
    }
    observed = tmp_path / captured["id"] / "attempt-1" / "repeat-1" / "observation.json"
    observed.parent.mkdir(parents=True)
    expected = metric(precision="full")
    expected["values"]["3"] = 1.0123456789
    observed.write_text(json.dumps({"lm loss": expected, "iteration-time": metric()}))
    results.write_golden_candidates(manifest, summary, tmp_path)
    output = tmp_path / "golden-candidates"
    saved = output / captured["golden_path"]
    assert json.loads(saved.read_text()) == {"lm loss": expected}
    assert not (output / missing["golden_path"]).exists()
    provenance = json.loads((output / "provenance.json").read_text())
    assert not provenance["complete"]
    assert provenance["identity"]["target_sha"] == BASE_SHA
    assert provenance["captured"] == [
        {
            "case": captured["name"],
            "path": captured["golden_path"],
            "sha256": functional.sha256(saved),
        }
    ]

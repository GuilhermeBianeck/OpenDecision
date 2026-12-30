"""CLI smoke checks and clean errors without model downloads."""

import json

import pytest

from opendecision.cli import build_parser, main


def test_models_and_doctor(capsys):
    from opendecision.registry import default_model

    pull_args = build_parser().parse_args(["pull"])
    assert pull_args.device == "auto"

    assert main(["models"]) == 0
    assert any(model["name"] == "base" for model in json.loads(capsys.readouterr().out))
    assert main(["doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["python"]
    assert isinstance(report["mps_available"], bool)
    assert isinstance(report["memory"], dict)
    assert set(report["memory"]) == {"device", "available_bytes", "total_bytes"}
    assert report["recommended_backend"] == default_model(report["recommended_device"])
    if report["mps_available"] and not report["cuda_available"]:
        assert report["recommended_device"] == "mps"
    assert main(["tasks"]) == 0
    task_rows = json.loads(capsys.readouterr().out)
    assert len(task_rows) == 9
    for row in task_rows:
        assert row["backend"] not in {"lfm25", "lfm25_26b"}
        assert row["portable"] not in {"lfm25", "lfm25_26b"}
        assert "lfm25" not in row["runners_up"]


@pytest.mark.parametrize("command", ["decide", "rank", "boolean"])
def test_local_demo_decision(command, capsys):
    args = [command, "--model", "demo", "--state", "billing support", "--question", "Which team?"]
    if command != "boolean":
        args.extend(["--choices", "billing", "technical"])
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert ("decision" in result) if command != "decide" else (result["choice"] == "billing")


def test_score_command(capsys):
    args = [
        "score",
        "--model",
        "demo",
        "--state",
        "billing outage for every customer",
        "--question",
        "How severe?",
        "--levels",
        "cosmetic",
        "degraded",
        "outage for customers",
    ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["legend"]["2"] == "outage for customers"
    assert result["level"] == 2
    assert main([*args[:-3], "only-one"]) == 1
    assert "levels" in capsys.readouterr().err


def test_boolean_unsupported_threshold_requires_statement_backend(capsys):
    args = ["boolean", "--model", "demo", "--state", "x", "--question", "claim"]
    assert main([*args, "--unsupported-threshold", "0.5"]) == 1
    assert "statement scoring" in capsys.readouterr().err
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["method"] == "binary_choice"


def test_private_state_file(tmp_path, capsys):
    path = tmp_path / "context.txt"
    path.write_text("billing issue", encoding="utf-8")
    assert (
        main(
            [
                "decide",
                "--model",
                "demo",
                "--state-file",
                str(path),
                "--question",
                "Team?",
                "--choices",
                "billing",
                "technical",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["choice"] == "billing"


def test_json_state_and_option_files(tmp_path, capsys):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"message": "billing question", "priority": 2}))
    choices = tmp_path / "choices.json"
    choices.write_text(
        json.dumps([{"label": "billing", "description": "invoices and payments"}, "technical"])
    )
    args = ["decide", "--model", "demo", "--state-json", str(state), "--question", "Team?"]
    assert main([*args, "--choices-json", str(choices)]) == 0
    assert json.loads(capsys.readouterr().out)["choice"] == "billing"
    state.write_text(json.dumps("just text"))
    assert main([*args, "--choices", "billing", "technical"]) == 1
    assert "--state-json" in capsys.readouterr().err
    state.write_text(json.dumps(["billing question", "priority two"]))
    choices.write_text(json.dumps({"label": "not a list"}))
    assert main([*args, "--choices-json", str(choices)]) == 1
    assert "--choices-json" in capsys.readouterr().err


def test_ask_command(tmp_path, capsys):
    questions = tmp_path / "questions.json"
    questions.write_text(
        json.dumps(
            {
                "team": {"type": "choice", "question": "Team?", "choices": ["billing", "other"]},
                "urgent": {"type": "boolean", "statement": "billing"},
            }
        )
    )
    args = ["ask", "--model", "demo", "--state", "billing issue", "--questions-json"]
    assert main([*args, str(questions)]) == 0
    answers = json.loads(capsys.readouterr().out)
    assert answers["team"]["choice"] == "billing"
    assert answers["urgent"]["type"] == "boolean"
    questions.write_text(json.dumps([]))
    assert main([*args, str(questions)]) == 1
    assert "--questions-json" in capsys.readouterr().err


def test_bad_model_clean_error(capsys):
    assert (
        main(
            [
                "decide",
                "--model",
                "missing",
                "--state",
                "",
                "--question",
                "?",
                "--choices",
                "a",
                "b",
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert not captured.out
    assert "Unknown model" in captured.err
    assert "Traceback" not in captured.err


def test_cli_invalid_choices(capsys):
    assert (
        main(["decide", "--model", "demo", "--state", "", "--question", "?", "--choices", "a", "a"])
        == 1
    )
    assert "unique" in capsys.readouterr().err


def test_local_server_default_and_explicit_network_warning(monkeypatch, capsys):
    pytest.importorskip("uvicorn")
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.append(kwargs))
    assert main(["serve", "--model", "demo"]) == 0
    assert calls[-1]["host"] == "127.0.0.1"
    assert calls[-1]["port"] == 8042
    assert not capsys.readouterr().err
    assert main(["serve", "--model", "demo", "--host", "0.0.0.0"]) == 0
    assert "unauthenticated" in capsys.readouterr().err


def test_invalid_server_port(capsys):
    pytest.importorskip("uvicorn")
    assert main(["serve", "--port", "0"]) == 1
    assert "--port" in capsys.readouterr().err


def test_calibration_split_is_fixed():
    parser = build_parser()
    args = parser.parse_args(["calibrate", "--dataset", "some.jsonl", "--output", "profile.json"])
    assert not hasattr(args, "split")


def test_calibration_uses_only_labeled_calibration_split(tmp_path, capsys):
    from opendecision.calibration import CalibrationProfile

    rows = []
    for index, (split, family) in enumerate(
        [
            ("train", "objective"),
            ("calibration", "objective"),
            ("calibration", "agent_control"),
            ("calibration", "ambiguous"),
            ("calibration", "subjective"),
            ("validation", "objective"),
            ("test", "objective"),
        ]
    ):
        rows.append(
            {
                "id": f"case-{index}",
                "group_id": f"group-{index}",
                "split": split,
                "family": family,
                "state": "billing",
                "question": "Team?",
                "choices": ["billing", "technical"],
                "target": "billing",
                "reference_policy": "billing first" if family == "subjective" else None,
            }
        )
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows))
    output = tmp_path / "profiles" / "demo.json"
    assert (
        main(["calibrate", "--model", "demo", "--dataset", str(dataset), "--output", str(output)])
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["examples"] == 2
    assert report["candidate_counts"] == {"2": 2}
    # Two rows are below min_rows_per_count, so only the pooled temperature is fitted.
    assert report["profile"]["temperatures"] is None
    assert report["validation"]["before"]["count"] == 1
    assert report["validation"]["after"]["accuracy"] == report["validation"]["before"]["accuracy"]
    profile = CalibrationProfile.load(output)
    assert profile.split == "calibration"
    assert profile.sample_count == 2
    assert profile.dataset_sha256
    assert profile.precision == "float64"


def test_calibration_without_validation_rows_reports_no_held_out_effect(tmp_path, capsys):
    rows = [
        {
            "id": f"case-{index}",
            "group_id": f"group-{index}",
            "split": "calibration",
            "family": "objective",
            "state": "billing",
            "question": "Team?",
            "choices": ["billing", "technical"],
            "target": "billing",
        }
        for index in range(3)
    ]
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows))
    output = tmp_path / "profile.json"
    assert (
        main(
            [
                "calibrate",
                "--model",
                "demo",
                "--dataset",
                str(dataset),
                "--output",
                str(output),
                "--no-validation",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["validation"] is None


def test_calibration_refuses_test_only_data(tmp_path, capsys):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "test",
                "group_id": "test",
                "split": "test",
                "family": "objective",
                "state": "billing",
                "question": "Team?",
                "choices": ["billing", "technical"],
                "target": "billing",
            }
        )
    )
    output = tmp_path / "never-created.json"
    assert (
        main(["calibrate", "--model", "demo", "--dataset", str(dataset), "--output", str(output)])
        == 1
    )
    assert "calibration split" in capsys.readouterr().err
    assert not output.exists()


def test_calibration_includes_boolean_verification_and_optional_train_never_test(tmp_path, capsys):
    rows = [
        {
            "id": "train-choice",
            "group_id": "g-train",
            "split": "train",
            "family": "objective",
            "kind": "choice",
            "state": "billing invoice",
            "question": "Team?",
            "choices": ["billing", "technical"],
            "target": "billing",
        },
        {
            "id": "cal-bool",
            "group_id": "g-cal",
            "split": "calibration",
            "family": "verification",
            "kind": "boolean",
            "state": "billing invoice",
            "question": "Is the statement supported?",
            "statement": "billing invoice",
            "choices": ["yes", "no"],
            "target": "yes",
        },
        {
            "id": "test-choice",
            "group_id": "g-test",
            "split": "test",
            "family": "objective",
            "kind": "choice",
            "state": "billing invoice",
            "question": "Team?",
            "choices": ["billing", "technical"],
            "target": "billing",
        },
    ]
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    out_default = tmp_path / "default.json"
    assert (
        main(
            [
                "calibrate",
                "--model",
                "demo",
                "--dataset",
                str(dataset),
                "--output",
                str(out_default),
                "--no-validation",
            ]
        )
        == 0
    )
    rep_default = json.loads(capsys.readouterr().out)
    assert rep_default["examples"] == 1
    assert rep_default["fitted_splits"] == ["calibration"]

    out_with_train = tmp_path / "with_train.json"
    assert (
        main(
            [
                "calibrate",
                "--model",
                "demo",
                "--include-train",
                "--dataset",
                str(dataset),
                "--output",
                str(out_with_train),
                "--no-validation",
            ]
        )
        == 0
    )
    rep_train = json.loads(capsys.readouterr().out)
    assert rep_train["examples"] == 2
    assert rep_train["fitted_splits"] == ["calibration", "train"]


def test_demo_benchmark_writes_report(tmp_path, capsys):
    output = tmp_path / "demo"
    assert (
        main(
            [
                "benchmark",
                "--model",
                "demo",
                "--dataset",
                "benchmarks/datasets/core.jsonl",
                "--output",
                str(output),
                "--limit",
                "3",
            ]
        )
        == 0
    )
    reports = json.loads(capsys.readouterr().out)
    assert reports["reports"][0]["model"] == "local:demo"
    assert output.with_suffix(".json").is_file()
    assert output.with_suffix(".md").is_file()


def _write_iid_dataset(path, *, n_cal=10, n_val=65, duplicate_base_id=False):
    rows = []
    for idx in range(n_cal):
        rows.append(
            {
                "id": f"cal-{idx}",
                "group_id": f"cal-group-{idx}",
                "split": "calibration",
                "family": "objective",
                "kind": "choice",
                "state": f"billing invoice refund request #{idx}",
                "question": "Which team owns this ticket?",
                "choices": ["billing", "technical"],
                "target": "billing",
            }
        )
    for idx in range(n_val):
        base_id = f"val-{idx // 2}" if duplicate_base_id else None
        variant = "uppercase" if (duplicate_base_id and idx % 2 == 1) else "base"
        rows.append(
            {
                "id": f"val-{idx}",
                "base_id": base_id,
                "variant": variant,
                "group_id": f"val-group-{idx}",
                "split": "validation",
                "family": "objective",
                "kind": "choice",
                "state": f"billing payment invoice question #{idx}",
                "question": "Which team owns this ticket?",
                "choices": ["billing", "technical"],
                "target": "billing",
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_cli_calibrate_target_risk_requires_iid_and_rejects_correlated_datasets(tmp_path, capsys):
    from opendecision.calibration import CalibrationError, CalibrationProfile
    from opendecision.cli import run

    iid_dataset = tmp_path / "custom_iid.jsonl"
    _write_iid_dataset(iid_dataset, n_cal=10, n_val=65)
    out_missing_iid = tmp_path / "missing_iid.json"

    # 1. --target-risk 0.05 without --iid raises CalibrationError (and exits 1 cleanly via main).
    with pytest.raises(CalibrationError, match="--iid"):
        run(
            build_parser().parse_args(
                [
                    "calibrate",
                    "--model",
                    "demo",
                    "--target-risk",
                    "0.05",
                    "--dataset",
                    str(iid_dataset),
                    "--output",
                    str(out_missing_iid),
                ]
            )
        )
    assert (
        main(
            [
                "calibrate",
                "--model",
                "demo",
                "--target-risk",
                "0.05",
                "--dataset",
                str(iid_dataset),
                "--output",
                str(out_missing_iid),
            ]
        )
        == 1
    )
    assert "--iid" in capsys.readouterr().err
    assert not out_missing_iid.exists()

    # 2. --target-risk 0.05 --iid on built-in correlated core.jsonl raises CalibrationError.
    out_core = tmp_path / "core_ltt.json"
    with pytest.raises(CalibrationError, match="core.jsonl"):
        run(
            build_parser().parse_args(
                [
                    "calibrate",
                    "--model",
                    "demo",
                    "--target-risk",
                    "0.05",
                    "--iid",
                    "--dataset",
                    "benchmarks/datasets/core.jsonl",
                    "--output",
                    str(out_core),
                ]
            )
        )
    assert not out_core.exists()

    # 3. --target-risk 0.05 --iid on custom dataset with perturbation variants / duplicate base_id raises CalibrationError.
    corr_dataset = tmp_path / "correlated_perturbations.jsonl"
    _write_iid_dataset(corr_dataset, n_cal=10, n_val=65, duplicate_base_id=True)
    with pytest.raises(CalibrationError, match="perturbation"):
        run(
            build_parser().parse_args(
                [
                    "calibrate",
                    "--model",
                    "demo",
                    "--target-risk",
                    "0.05",
                    "--iid",
                    "--dataset",
                    str(corr_dataset),
                    "--output",
                    str(tmp_path / "corr_out.json"),
                ]
            )
        )

    # 4. --target-risk 0.05 --iid with N=58 (< 59) zero-error validation rows raises CalibrationError.
    small_dataset = tmp_path / "small_58.jsonl"
    _write_iid_dataset(small_dataset, n_cal=10, n_val=58)
    with pytest.raises(CalibrationError, match="n_min=59"):
        run(
            build_parser().parse_args(
                [
                    "calibrate",
                    "--model",
                    "demo",
                    "--target-risk",
                    "0.05",
                    "--iid",
                    "--dataset",
                    str(small_dataset),
                    "--output",
                    str(tmp_path / "small_out.json"),
                ]
            )
        )

    # 5. --target-risk 0.05 --iid on custom_iid.jsonl with N=65 (>= 59) zero-error examples succeeds
    # for pooled family (delta=0.05); N=65 < 72 (n_min for delta/2=0.025) so per-K second family is skipped!
    out_certified = tmp_path / "certified_iid.json"
    assert (
        main(
            [
                "calibrate",
                "--model",
                "demo",
                "--target-risk",
                "0.05",
                "--delta",
                "0.05",
                "--iid",
                "--dataset",
                str(iid_dataset),
                "--output",
                str(out_certified),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["profile"]["ltt_certificate"]["certified"] is True
    profile = CalibrationProfile.load(out_certified)
    assert profile.ltt_certificate is not None
    assert profile.ltt_certificate["certified"] is True
    assert profile.ltt_certificate["primitive"] == "choice"
    assert profile.ltt_certificate["target_risk"] == pytest.approx(0.05)
    assert profile.ltt_certificate["delta"] == pytest.approx(0.05)
    assert profile.ltt_certificate["accepted_count"] == 65
    assert profile.ltt_certificate["error_count"] == 0
    assert profile.certified_cutoff() is not None
    assert profile.certified_cutoff(2) is None
    assert profile.empirical_cutoff(2) is not None
    assert profile.empirical_cutoff(2)["certified"] is False

    # 6. Multi-K validation dataset without --pooled allocates Bonferroni FWER family_delta = delta / (1 + |K|)!
    multi_k_rows = []
    for idx in range(10):
        multi_k_rows.append(
            {
                "id": f"cal-{idx}",
                "group_id": f"cal-g-{idx}",
                "split": "calibration",
                "family": "objective",
                "kind": "choice",
                "state": f"billing invoice #{idx}",
                "question": "Team?",
                "choices": ["billing", "technical"],
                "target": "billing",
            }
        )
    for k_idx, choices in enumerate((["billing", "technical"], ["billing", "tech", "ops", "hr"])):
        for j in range(85):
            uid = k_idx * 100 + j
            multi_k_rows.append(
                {
                    "id": f"val-{uid}",
                    "group_id": f"val-g-{uid}",
                    "split": "validation",
                    "family": "objective",
                    "kind": "choice",
                    "state": f"billing invoice payment #{uid}",
                    "question": "Team?",
                    "choices": choices,
                    "target": "billing",
                }
            )
    multi_k_dataset = tmp_path / "multi_k_iid.jsonl"
    multi_k_dataset.write_text("\n".join(json.dumps(r) for r in multi_k_rows), encoding="utf-8")
    out_multi_k = tmp_path / "certified_multi_k.json"
    assert (
        main(
            [
                "calibrate",
                "--model",
                "demo",
                "--target-risk",
                "0.05",
                "--delta",
                "0.05",
                "--iid",
                "--dataset",
                str(multi_k_dataset),
                "--output",
                str(out_multi_k),
            ]
        )
        == 0
    )
    capsys.readouterr()
    multi_prof = CalibrationProfile.load(out_multi_k)
    assert multi_prof.ltt_certificate is not None
    # 1 pooled family + 2 eligible K families (K=2, K=4) -> family_delta = 0.05 / 3
    assert multi_prof.ltt_certificate["delta"] == pytest.approx(0.05 / 3)
    c2 = multi_prof.certified_cutoff(2)
    c4 = multi_prof.certified_cutoff(4)
    assert c2 is not None and c2["delta"] == pytest.approx(0.05 / 3)
    assert c4 is not None and c4["delta"] == pytest.approx(0.05 / 3)


def test_package_versions_align(capsys: pytest.CaptureFixture[str]) -> None:
    import re
    from pathlib import Path

    import opendecision

    repo_root = Path(__file__).resolve().parents[1]
    pyproject_text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
    assert match is not None
    assert opendecision.__version__ == "0.3.0"
    assert match.group(1) == opendecision.__version__

    ts_pkg = json.loads((repo_root / "packages/typescript/package.json").read_text("utf-8"))
    ts_lock = json.loads((repo_root / "packages/typescript/package-lock.json").read_text("utf-8"))
    assert ts_pkg["version"] == opendecision.__version__
    assert ts_lock["version"] == opendecision.__version__
    assert ts_lock["packages"][""]["version"] == opendecision.__version__

    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"OpenDecision {opendecision.__version__}"

import subprocess
import sys

from langgap import cli
from langgap.paths import REPO_ROOT


def test_repo_root_has_pyproject():
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_every_group_lists_commands():
    for group in cli.GROUPS:
        if group == "core":
            continue
        assert cli._commands(group), group


def test_train_alias_points_to_classifier():
    assert cli.ALIASES["train"] == ("models", "classifier")
    assert "classifier" in cli._commands("models")


def test_cli_help_runs():
    out = subprocess.run([sys.executable, "-m", "langgap", "--help"], capture_output=True, text=True, check=True)
    assert "langgap <group> <command>" in out.stdout


def test_unknown_group_fails():
    out = subprocess.run([sys.executable, "-m", "langgap", "nope"], capture_output=True, text=True)
    assert out.returncode != 0


def test_help_of_command_without_parser_prints_description_and_does_not_run(capsys, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("command must not run on --help")

    monkeypatch.setattr(cli.runpy, "run_module", fail)
    assert not cli._has_parser("data", "build_cluster_experiments")
    cli.main(["data", "build_cluster_experiments", "--help"])
    assert "Build data, configs" in capsys.readouterr().out


def test_help_of_command_with_parser_is_passed_through(monkeypatch):
    seen = []
    monkeypatch.setattr(cli.runpy, "run_module", lambda *args, **kwargs: seen.append(args))
    monkeypatch.setenv("LANGGAP_NO_CHDIR", "1")
    assert cli._has_parser("models", "classifier")
    cli.main(["train", "--help"])
    assert seen

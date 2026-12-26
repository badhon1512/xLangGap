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

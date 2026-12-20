"""Tests for loading agent prompts from YAML."""

import pytest

from app.utils.agent_config import AgentConfig


def test_from_yaml_loads_and_strips_fields(tmp_path) -> None:
    path = tmp_path / "prompt.yaml"
    path.write_text("instructions: '  Be helpful.  '\ngreeting: '  Hi  '\n")

    cfg = AgentConfig.from_yaml(path)

    assert cfg.instructions == "Be helpful."
    assert cfg.greeting == "Hi"


def test_from_yaml_reports_validation_error_directly(tmp_path) -> None:
    """Schema errors are not wrapped into a generic 'Failed to load' error."""
    path = tmp_path / "prompt.yaml"
    path.write_text("greeting: Hi\n")

    with pytest.raises(ValueError) as excinfo:
        AgentConfig.from_yaml(path)

    assert str(excinfo.value) == "'instructions' field is required in YAML config"


def test_from_yaml_invalid_yaml_names_the_file(tmp_path) -> None:
    path = tmp_path / "prompt.yaml"
    path.write_text("instructions: [unterminated\n")

    with pytest.raises(ValueError, match="Invalid YAML file"):
        AgentConfig.from_yaml(path)


def test_from_yaml_missing_file_raises_file_not_found(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        AgentConfig.from_yaml(tmp_path / "missing.yaml")

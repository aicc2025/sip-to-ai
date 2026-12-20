"""Agent configuration loader from YAML files.

Supports loading large prompts and greetings that exceed environment variable limits.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
import yaml

logger = structlog.get_logger(__name__)


@dataclass
class AgentConfig:
    """Agent configuration loaded from YAML file.

    Fields:
        instructions: Agent system prompt/instructions (required)
        greeting: Optional welcome message spoken at call start
        metadata: Optional metadata for documentation purposes
    """

    instructions: str = "You are a helpful voice assistant."
    greeting: str | None = None
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> "AgentConfig":
        """Load agent configuration from YAML file.

        Args:
            file_path: Path to YAML configuration file

        Returns:
            AgentConfig instance

        Raises:
            FileNotFoundError: If YAML file doesn't exist
            ValueError: If YAML file is invalid
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Agent config file not found: {file_path}")

        logger.info("Loading agent config from YAML", file_path=str(file_path))

        try:
            with open(file_path, encoding="utf-8") as f:
                data = yaml.safe_load(f)

            if not isinstance(data, dict):
                raise ValueError("YAML file must contain a dictionary")

            # Extract fields
            instructions = data.get("instructions")
            greeting = data.get("greeting")
            metadata = data.get("metadata")

            # Validate instructions (required field)
            if not instructions:
                raise ValueError("'instructions' field is required in YAML config")
            if not isinstance(instructions, str):
                raise ValueError("'instructions' field must be a string")

            # Strip whitespace from multi-line strings
            instructions = instructions.strip()
            if greeting:
                greeting = greeting.strip()

            logger.info(
                "Agent config loaded successfully",
                instructions_length=len(instructions),
                has_greeting=greeting is not None,
                metadata=metadata,
            )

            return cls(instructions=instructions, greeting=greeting, metadata=metadata)

        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML file: {e}") from e
        except Exception as e:
            raise ValueError(f"Failed to load agent config: {e}") from e

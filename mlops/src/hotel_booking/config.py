"""Configuration file for the project."""

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Parameters(BaseModel):
    """Model training hyperparameters with validation."""

    learning_rate: float = Field(gt=0, le=0.2)
    n_estimators: int = Field(ge=10, le=10000)
    max_depth: int = Field(ge=1, le=50)


class ProjectConfig(BaseModel):
    """Project configuration parameters loaded from project_config.yml."""

    model_config = ConfigDict(protected_namespaces=())

    num_features: list[str]
    cat_features: list[str]
    target: str
    catalog: str
    schema: str
    parameters: Parameters
    usage_policy_id: str | None

    @classmethod
    def from_yaml(
        cls: "ProjectConfig", config_path: str, env: str = "dev"
    ) -> "ProjectConfig":
        """Load and parse configuration settings from a YAML file.

        :param config_path: Path to the YAML configuration file
        :param env: Environment name to load environment-specific settings
        :return: ProjectConfig instance initialized with parsed configuration
        """
        envs = ["prd", "acc", "dev", "free"]
        if env not in envs:
            raise ValueError(f"Invalid environment: {env}. Expected one of {envs}")

        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
        config_dict.update(config_dict[env])
        for k in envs:
            config_dict.pop(k, None)
        return cls(**config_dict)


class Tags(BaseModel):
    """Model for MLflow tags."""

    git_sha: str
    branch: str
    run_id: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        """Convert the Tags instance to a dictionary."""
        tags_dict = {}
        tags_dict["git_sha"] = self.git_sha
        tags_dict["branch"] = self.branch
        if self.run_id is not None:
            tags_dict["run_id"] = self.run_id
        return tags_dict

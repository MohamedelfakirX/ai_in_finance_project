
"""Project configuration"""

from pathlib import Path

import yaml

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

def read_config():
    """Read the project YAML configuration"""
    path = PROJECT_ROOT / "configs" / "project.yaml"
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)

def project_path(*parts):
    """Return a path inside the project"""
    path = PROJECT_ROOT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

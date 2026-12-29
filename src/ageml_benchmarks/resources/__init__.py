"""Paths to resources distributed with the benchmark package."""

from pathlib import Path

DIR_RESOURCES = Path(__file__).parent
FILE_BOOTSTRAP = DIR_RESOURCES / "bootstrap.json"
FILE_CAMPAIGN_CHECKLIST = DIR_RESOURCES / "campaign-checklist.md"
FILE_DATASETS = DIR_RESOURCES / "datasets.yaml"
FILE_PUBLISHED = DIR_RESOURCES / "published.yaml"
FILE_DIFFERENCES = DIR_RESOURCES / "differences.md"
FILE_PLAN_PROMPT = DIR_RESOURCES / "prompts" / "plan.txt"
DIR_CAMPAIGNS = DIR_RESOURCES / "campaigns"
DIR_SPECIFICATIONS = DIR_RESOURCES / "specifications"
DIR_HAMLET = DIR_RESOURCES / "hamlet"
DIR_MLZERO = DIR_RESOURCES / "mlzero"

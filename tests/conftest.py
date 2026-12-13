from datetime import date
from pathlib import Path

import pytest

from evidence_grounded_resume_generator.evaluation.matrix import build_scenario_context, load_scenario
from evidence_grounded_resume_generator.generation.strategies import triage_context
from evidence_grounded_resume_generator.models.metering import Meter
from evidence_grounded_resume_generator.models.simulated import SimulatedProvider

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
TODAY = date(2026, 12, 11)


def raw_context(name: str, **overrides):
    """The context before triage, as a strategy receives it."""
    scenario = load_scenario(SAMPLES / f"{name}.scenario.json")
    scenario.update(overrides)
    return build_scenario_context(SAMPLES / f"{name}.activity.json", scenario, TODAY)


def triaged(ctx):
    """The context after the simulated model's triage, as the validator and the prompts see it."""
    return triage_context(Meter(), SimulatedProvider(), ctx)


def context(name: str, **overrides):
    return triaged(raw_context(name, **overrides))


@pytest.fixture
def d1():
    return context("d1-clear-initiative")


@pytest.fixture
def d1_raw():
    return raw_context("d1-clear-initiative")

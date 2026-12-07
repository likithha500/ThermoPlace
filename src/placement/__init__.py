"""VM placement strategy package for ThermoPlace."""

from src.placement.base import BasePlacementStrategy
from src.placement.first_fit import FirstFitPlacement
from src.placement.random_feasible import RandomFeasiblePlacement

__all__ = ["BasePlacementStrategy", "FirstFitPlacement", "RandomFeasiblePlacement"]

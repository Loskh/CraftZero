from __future__ import annotations

from craftzero.search.config import SearchConfig
from craftzero.search.finish_solver import FinishSolver
from craftzero.search.mcts import SearchResult, StochasticMCTS
from craftzero.search.nodes import ChanceNode, DecisionNode

_LAZY_EXPORTS = {
    "MPCConfig": "craftzero.search.mpc",
    "MidstateContinuationOracle": "craftzero.search.mpc",
    "NeuralRaphaelEvaluator": "craftzero.search.low_gear",
    "O1OracleMetricsCache": "craftzero.search.low_gear",
}


def __getattr__(name: str):
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        import importlib

        return getattr(importlib.import_module(mod_name), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ChanceNode",
    "DecisionNode",
    "FinishSolver",
    "MPCConfig",
    "MidstateContinuationOracle",
    "NeuralRaphaelEvaluator",
    "O1OracleMetricsCache",
    "SearchConfig",
    "SearchResult",
    "StochasticMCTS",
]

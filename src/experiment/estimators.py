"""Every model as a scikit-learn classifier, so the pipeline can treat them alike."""

import csv
import functools
import importlib
import inspect
import io
import os
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC

from src.core.schema import DEFAULT_SEED, MODEL_VARIANTS, PREDICT_RECURSION_LIMIT

# algorithm -> (module, function, attribute holding the elite's node count)
_LIBRARY = {
    "gp": ("slim_gsgp.main_gp", "gp", "node_count"),
    "gsgp": ("slim_gsgp.main_gsgp", "gsgp", "nodes"),
    "slim": ("slim_gsgp.main_slim", "slim", "nodes_count"),
}
_OWN_PARAMS = ("algorithm", "random_state", "log_dir")
# Library arguments the wrapper sets itself; a spec must not set them.
_RESERVED_SETTINGS = frozenset(
    {"X_train", "y_train", "X_test", "y_test", "dataset_name", "seed", "log_level", "log_path", "verbose"}
)


@functools.lru_cache(maxsize=None)
def _library_function(algorithm: str):
    if algorithm not in _LIBRARY:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from {sorted(_LIBRARY)}.")
    module, function, _ = _LIBRARY[algorithm]
    return getattr(importlib.import_module(module), function)


def _library_defaults(algorithm: str) -> dict:
    parameters = inspect.signature(_library_function(algorithm)).parameters
    return {k: p.default for k, p in parameters.items() if k not in _RESERVED_SETTINGS}


def _check_settings(algorithm: str, settings) -> None:
    reserved = _RESERVED_SETTINGS & set(settings)
    if reserved:
        raise ValueError(
            f"Settings {sorted(reserved)} are set by the pipeline, not the model spec "
            "(the seed comes from random_state)."
        )
    # Checked here so a typo fails when the spec is built, not at the first fit hours later.
    unknown = set(settings) - set(_library_defaults(algorithm))
    if unknown:
        raise ValueError(f"slim_v2's {algorithm} has no setting(s) {sorted(unknown)}.")


class EvolutionaryClassifier(ClassifierMixin, BaseEstimator):
    """slim_v2's gp / gsgp / slim behind fit/predict.

    Any library argument (pop_size, ms_upper, p_inflate, ...) is an ordinary
    estimator parameter, so ``clone`` and ``GridSearchCV`` work on it. Labels are
    encoded and outputs decoded by slim_v2's strategy for the chosen
    ``fitness_function`` (for sigmoid_rmse: {0, 1} targets, raw output >= 0 -> 1).
    """

    def __init__(
        self,
        algorithm: str = "slim",
        random_state: int = DEFAULT_SEED,
        log_dir: Optional[Union[str, Path]] = None,
        **settings,
    ):
        _check_settings(algorithm, settings)
        self.algorithm = algorithm
        self.random_state = random_state
        self.log_dir = log_dir
        self.settings = dict(settings)

    # BaseEstimator only sees named __init__ arguments; library settings are
    # passed through **settings, so they are exposed here explicitly.
    def get_params(self, deep: bool = True) -> dict:
        return {**{p: getattr(self, p) for p in _OWN_PARAMS}, **self.settings}

    def set_params(self, **params):
        _check_settings(params.get("algorithm", self.algorithm), set(params) - set(_OWN_PARAMS))
        for key, value in params.items():
            if key in _OWN_PARAMS:
                setattr(self, key, value)
            else:
                self.settings[key] = value
        return self

    def resolved_params(self) -> dict:
        """Every setting the library will use, its own defaults included, for the run record."""
        return {**{p: getattr(self, p) for p in _OWN_PARAMS if p != "log_dir"},
                **_library_defaults(self.algorithm), **self.settings}

    def _strategy(self):
        from slim_gsgp.classification.strategies import get_strategy

        return get_strategy(self.settings["fitness_function"])

    def fit(self, X, y, X_monitor=None, y_monitor=None):
        """Fit on (X, y). If ``X_monitor``/``y_monitor`` are given, also record the elite
        at every generation in ``elite_history_`` (see ``_record_elite_history``)."""
        import torch

        fn = _library_function(self.algorithm)
        nodes_attr = _LIBRARY[self.algorithm][2]
        log_path = str(Path(self.log_dir) / f"{self.algorithm}.csv") if self.log_dir is not None else None
        # X_test=None keeps held-out children out of evolution entirely. The library
        # writes a settings CSV even with log_level=0, so log_path redirects it.
        library_args = dict(
            X_train=torch.tensor(np.asarray(X), dtype=torch.float32),
            y_train=self._strategy().encode(torch.tensor(np.asarray(y), dtype=torch.float32)),
            X_test=None,
            y_test=None,
            dataset_name=f"sld_{self.algorithm}",
            seed=int(self.random_state),
            log_level=0,
            log_path=log_path,
            verbose=0,
            **self.settings,
        )
        if X_monitor is None:
            self.elite_ = fn(**library_args)
        else:
            self._record_elite_history(fn, library_args, X_monitor, y_monitor)
        self.classes_ = np.array([0, 1])
        self.summary_ = dict(
            nodes=int(getattr(self.elite_, nodes_attr)),
            depth=int(self.elite_.depth),
            train_fitness=float(self.elite_.fitness),
        )
        return self

    def _record_elite_history(self, fn, library_args, X_monitor, y_monitor) -> None:
        """Run the library with per-generation logging on and keep this run's rows.

        The monitor set is only scored: selection uses training fitness, and the
        library reseeds at the start of every run and draws no random numbers when
        scoring, so the elite is the same as without monitoring (only slower).
        """
        import torch

        if self.log_dir is None:
            raise ValueError("Recording the elite history needs log_dir (the library writes it there).")
        log_path = library_args["log_path"]
        already = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        self.elite_ = fn(**{
            **library_args,
            "X_test": torch.tensor(np.asarray(X_monitor), dtype=torch.float32),
            "y_test": self._strategy().encode(torch.tensor(np.asarray(y_monitor), dtype=torch.float32)),
            "test_elite": True,
            "log_level": 1,
        })
        # The library appends header-less rows; this run's are the ones after `already`.
        with open(log_path, newline="") as f:
            f.seek(already)
            rows = list(csv.reader(io.StringIO(f.read())))
        # Read from the end: at log level 1 every algorithm ends its row with
        # generation, elite train fitness, generation time, population node total,
        # elite test fitness, elite nodes, log level.
        pop_size = self.resolved_params()["pop_size"]
        self.elite_history_ = pd.DataFrame(
            dict(
                generation=[int(r[-7]) for r in rows],
                train_fitness=[float(r[-6]) for r in rows],
                test_fitness=[float(r[-3]) for r in rows],
                elite_nodes=[int(float(r[-2])) for r in rows],
                mean_population_nodes=[float(r[-4]) / pop_size for r in rows],
                generation_seconds=[float(r[-5]) for r in rows],
            )
        )

    def _raw(self, X):
        import torch

        previous = sys.getrecursionlimit()
        sys.setrecursionlimit(max(previous, PREDICT_RECURSION_LIMIT))
        try:
            return self.elite_.predict(torch.tensor(np.asarray(X), dtype=torch.float32))
        finally:
            sys.setrecursionlimit(previous)

    def decision_function(self, X) -> np.ndarray:
        """The tree's raw output, before thresholding (as SVC's decision_function)."""
        return self._raw(X).detach().numpy().astype(float).ravel()

    def predict(self, X):
        import torch

        strategy = self._strategy()
        positive_code = strategy.encode(torch.tensor([0.0, 1.0]))[1]
        return (strategy.decode(self._raw(X)) == positive_code).to(torch.int64).numpy()


def build_estimator(name: str) -> BaseEstimator:
    """The only place that maps a model name to an estimator."""
    base = MODEL_VARIANTS.get(name, name)
    if base == "svm":
        return SVC()
    if base in _LIBRARY:
        return EvolutionaryClassifier(algorithm=base)
    raise ValueError(f"Unknown model '{name}'.")

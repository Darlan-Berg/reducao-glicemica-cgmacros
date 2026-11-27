from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass

DEFAULT_SEED = 42
DEFAULT_N_JOBS = 4
DEFAULT_LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int = DEFAULT_SEED
    n_jobs: int = DEFAULT_N_JOBS
    log_level: str = DEFAULT_LOG_LEVEL

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed deve ser não negativo")
        if self.n_jobs < 1:
            raise ValueError("n_jobs deve ser positivo")
        if not isinstance(self.log_level, str):
            raise TypeError("log_level deve ser string")
        object.__setattr__(self, "log_level", self.log_level.upper())

    @classmethod
    def from_env(cls) -> RuntimeConfig:
        return cls(
            seed=int(os.getenv("CGMACROS_SEED", DEFAULT_SEED)),
            n_jobs=int(os.getenv("CGMACROS_N_JOBS", DEFAULT_N_JOBS)),
            log_level=os.getenv("CGMACROS_LOG_LEVEL", DEFAULT_LOG_LEVEL).upper(),
        )


CONFIG = RuntimeConfig.from_env()
SEED = CONFIG.seed
N_JOBS = CONFIG.n_jobs


def configure_environment(config: RuntimeConfig = CONFIG) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(config.seed))
    os.environ.setdefault("OMP_NUM_THREADS", str(config.n_jobs))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def set_seed(seed: int = CONFIG.seed) -> None:
    random.seed(seed)
    import numpy as np

    np.random.seed(seed)


def setup_logging(config: RuntimeConfig = CONFIG) -> None:
    level = getattr(logging, config.log_level, logging.INFO)
    logging.basicConfig(level=level, format=LOG_FORMAT, force=True)


def configure_runtime(config: RuntimeConfig = CONFIG) -> None:
    configure_environment(config)
    set_seed(config.seed)
    setup_logging(config)

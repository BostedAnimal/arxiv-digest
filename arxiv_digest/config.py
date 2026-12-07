"""Central settings. Override the data folder with the DIGEST_DATA_DIR environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DIGEST_DATA_DIR", ROOT / "data")))

    # --- what to harvest ---
    categories: tuple[str, ...] = ("cs.LG", "stat.ML", "cs.AI", "cs.CL", "cs.CV")
    oai_sets: tuple[str, ...] = ("cs", "stat")
    oai_url: str = "https://oaipmh.arxiv.org/oai"
    api_url: str = "https://export.arxiv.org/api/query"
    request_delay_s: float = 3.0  # arXiv terms of use: at most 1 request per 3 s
    initial_harvest_days: int = 3  # first run: how far back to harvest (only the latest complete day is shown)
    new_paper_max_age_days: int = 7  # created at most this many days before its OAI datestamp

    # --- features ---
    embed_model: str = "BAAI/bge-small-en-v1.5"
    pca_dim: int = 64
    # Tuned with the simulated user on 10 real announcement days (see report/simulation.html):
    # un-whitened PCs + prior_var 0.05 gave late true P@10 0.62 vs 0.50 for whitened.
    pca_whiten: bool = False

    # --- digest composition ---
    day1_size: int = 50  # digest 1: uniformly random papers
    digest_size: int = 25
    n_explore: int = 4
    n_random: int = 2
    protected_top: int = 5  # ranks 1..k are always exploit items
    # thompson = the real system; greedy / random exist for the simulated-user comparison only
    policy: str = "thompson"

    # --- model (Bayesian linear regression, w ~ N(0, prior_var * I)) ---
    prior_var: float = 0.05
    noise_var: float = 1.0

    @property
    def db_path(self) -> Path:
        return self.data_dir / "digest.sqlite"

    @property
    def lock_path(self) -> Path:
        return self.data_dir / "digest.lock"

    @property
    def n_exploit(self) -> int:
        return self.digest_size - self.n_explore - self.n_random


def get_settings() -> Settings:
    return Settings()

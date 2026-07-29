"""Model/Q-table checkpoint persistence under ``models/``.

Tabular agents save a numpy ``.npz`` (Q-table + metadata). Neural-network
agents (DQN, PPO) save a PyTorch ``.pt`` state dict. Both paths are unique to
a run so multiple experiments never overwrite each other's checkpoints.
"""

from __future__ import annotations

import os

from config.defaults import MODELS_DIR


def checkpoint_path(run_id: str, filename: str) -> str:
    directory = os.path.join(MODELS_DIR, run_id)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


def has_checkpoint(run_id: str, filename: str) -> bool:
    return os.path.exists(checkpoint_path(run_id, filename))

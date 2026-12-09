"""
matching_eda: exploratory analysis of the PD case-control matching.

    from src.utils.matching_eda import run_matching_eda
    run_matching_eda(out_dir, paths={...})

Sections
  integrity            split leakage, subject reuse, matching ratio, agreement with the matching rules
  balance              covariates and age at each q, before vs after matching; timing vs diagnosis
  pd_development       age / timing of diagnosis, pre-diagnosis questionnaires, prodromal coverage,
                       PD subjects used as controls
  observation_pattern  rempli / grid / usable per q and modality, patterns, chunks, case vs control
"""

from . import config
from .loading import load
from .runner import run_matching_eda

__all__ = ["config", "load", "run_matching_eda"]

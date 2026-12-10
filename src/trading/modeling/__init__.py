"""Modeling: weekly feature panel, targets, and (later) cross-validation and models.

Pipeline: daily bars -> `panel.build_panel` (weekly, point-in-time tradable mask)
-> `features.compute_features` (registry functions + `transforms`) and
`targets.forward_returns` -> `dataset.build_dataset` (one long table, saved as
Parquet by `python -m trading.modeling.dataset`).
"""

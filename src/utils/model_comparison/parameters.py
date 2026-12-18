"""Summarize effective YAML settings for the runs represented in the report."""
import json

import pandas as pd


def _flatten(settings, prefix=""):
    result = {}
    for key, value in settings.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            result.update(_flatten(value, name + "."))
        else:
            result[name] = json.dumps(value, ensure_ascii=False, default=str)
    return result


def parameter_matrix(runs, board):
    """Keep only parameters varying between available YAML configurations."""
    if "settings" not in runs:
        return {}
    settings = runs.set_index("run").settings
    flat = {run: _flatten(settings[run]) for run in board.run if isinstance(settings[run], dict)}
    keys = sorted({key for row in flat.values() for key in row})
    varying = [key for key in keys if len({row.get(key) for row in flat.values()}) > 1]
    return {run: {k: row.get(k, "<unset>") for k in varying} for run, row in flat.items()}


def reference_run(board, selector):
    if not selector:
        return ""
    matches = board[(board.run == selector) | (board.config + ":" + board.config_key.astype(str) == selector)]
    if len(matches) != 1:
        choices = matches if len(matches) else board
        raise ValueError(f"Expected one reference for {selector!r}. Available run IDs: "
                         + ", ".join(choices.run))
    return matches.iloc[0].run


def differences(matrix, run, ref):
    if run not in matrix or ref not in matrix:
        return "YAML settings unavailable"
    return "; ".join(f"{key}: {matrix[ref][key]} → {value}"
                     for key, value in matrix[run].items() if value != matrix[ref][key])


def export_parameters(out, board, matrix):
    values = pd.DataFrame.from_dict(matrix, orient="index").reindex(board.run)
    values.index.name = "run"
    identity = board.set_index("run")[["config_group", "config", "config_key", "reference"]].copy()
    identity["yaml_available"] = identity.index.isin(matrix)
    identity.join(values.add_prefix("param.")).to_csv(out/"parameters_by_run.csv")
    summary = {}
    for group, rows in board.groupby("config_group"):
        data = values.loc[rows.run]
        summary[group] = {key: " | ".join(sorted(data[key].dropna().unique())) for key in values}
    pd.DataFrame(summary).rename_axis("parameter").to_csv(out/"parameters_by_group.csv")

# Cross-validation configs (`src/scripts/t_on_representations_cv.py`)

```
runs/<name>.yaml            every setting of a run: data, time windows, pattern sampler, feature selection, ...
                            `search_space_config: <name>` = the search space below
search_spaces/<name>.yaml   data / preprocessing / training / aggregation options to search,
                            plus `model_params: <name>` = the grid file below
model_params/<name>.yaml    model: <selected_model>   (checked against the run)
                            params: {param: [values]}  (or a list of such dicts)
```

`runs/reference_claude.yaml` and `search_spaces/reference_claude.yaml` list and explain every
setting, with its options and its default.

Pick a run with `--config <name>` (default `reference_claude`) and, to replace its search space,
`--search_space <name>`; paths to `.yaml` files also work. The options `--num_workers`, `--resume`,
`--debug` and `--explore_selection` replace the values of the run file. In a run file:

* a setting that is left out takes its default (`RUN_DEFAULTS` in `src/utils/rep_training/configs.py`,
  the values of `reference_claude.yaml`); write `null` to switch something off;
* unknown names and values stop the script before the data are loaded.

The run folder gets `run.yaml` (all the settings used, can be passed to `--config` again),
`search_space.yaml` and `model_params.yaml`. For `logreg`, imputation and scaling are
forced whatever the search space says. Feature selection is not searched: it is set
in `feature_selection` of the run file.

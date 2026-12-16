# Cross-validation configs (`src/scripts/t_on_representations_cv.py`)

```
search_spaces/<name>.yaml   data / preprocessing / training / aggregation options to search,
                            plus `model_params: <name>` = the grid file below
model_params/<name>.yaml    model: <selected_model>   (checked against the run)
                            params: {param: [values]}  (or a list of such dicts)
```

Pick one with `params["search_space_config"]` or `--search_space <name>` (a path to a
`.yaml` file also works). The files used are copied into the run folder
(`search_space.yaml`, `model_params.yaml`). For `logreg`, imputation and scaling are
forced whatever the search space says. Feature selection is not searched: it is set
in `params["feature_selection"]` of the script.

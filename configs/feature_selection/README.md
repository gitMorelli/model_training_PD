# Feature-selection options to compare (`--explore_selection`)

Each `.yaml` file is one option. Run

    python -u -m src.scripts.t_on_representations_cv --explore_selection [folder]

to prepare the data with the script's current parameters (no training) and count
what each option keeps. Results go to `<features folder>/feature_selection/v_N/`
(`summary.txt`, `summary.csv`, `details/<option>.csv`).

```yaml
description: short text for the summary        # optional
by_name:          # groups (generic | pd), families, include, exclude, keep_unmatched
  groups: [pd]
data_driven:      # drop_constant, max_corr (0..1), top_k (int, or fraction 0..1)
  drop_constant: true
  max_corr: 0.95
data:             # optional: matrix the data-driven steps look at
  row_level: modality     # modality (default) | questionnaire | subject
  combine: none           # concat | mod | mean for subject, concat | mean for questionnaire
```

The same `by_name` / `data_driven` blocks go into `params["feature_selection"]` of the
script to train with that option.

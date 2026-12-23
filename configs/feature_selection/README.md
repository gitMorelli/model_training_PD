# Feature-selection options to compare (`--explore_selection`)

Each `.yaml` file is one option. Run

    python -u -m src.scripts.t_on_representations_cv --explore_selection [folder]

to prepare the data with the settings of the run file (`--config`) (no training) and count
what each option keeps. Results go to `<features folder>/feature_selection/v_N/`
(`summary.txt`, `summary.csv`, `details/<option>.csv`).

```yaml
description: short text for the summary        # optional
by_name:          # groups (generic | pd), families, include, exclude, keep_unmatched
  groups: [pd]
  per_modality:   # optional extra rules for single modalities (names as in the data)
    number: {groups: [pd]}
data_driven:      # drop_constant, max_corr (0..1), top_k (int, or fraction 0..1)
  drop_constant: true
  max_corr: 0.95
  unit: property  # property | modality_property (a property can be kept for one
                  # modality and dropped for another; top_k then counts pairs)
data:             # optional: matrix the data-driven steps look at
  row_level: modality     # modality | questionnaire | subject
  combine: none           # concat | mod | mean for subject, concat | mean for questionnaire
```

Default matrix: `modality/none` for `unit: property`, `questionnaire/concat` for
`unit: modality_property` (it needs columns per modality; on a modality-level or
`mean` matrix it falls back to `property`, noted in the summary).

The report counts **units** (properties, or (modality, property) pairs), **properties**
and **features** (a feature, e.g. `pd_pdad`, has many properties).

The same `by_name` / `data_driven` blocks go into `feature_selection` of the
run file (`configs/cross_val/runs/`) to train with that option.

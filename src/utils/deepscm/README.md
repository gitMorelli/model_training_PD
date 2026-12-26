# Deep SCM of handwriting

Counterfactual images of a questionnaire under a change of disease status or stage: "what would this
woman's form have looked like without PD, or t years from a diagnosis?"

    age, wave, education/profession/laterality, writer style  ->  image
    disease stage D * h(tau)                                  ->  image      tau = years from diagnosis

One generated image is one questionnaire: k channels, one per view of `data_modality_name`
(by default a window each of X, digit and text).

## Run

```bash
sbatch bash/deepscm/train_deepscm.sh                             # new run -> <output_dir>/v_<n>/
sbatch bash/deepscm/train_deepscm.sh experiment.version=3        # continue v_3 (e.g. after a time-out)
sbatch bash/deepscm/run_counterfactuals.sh 3                     # soundness, effect by stage, examples
sbatch bash/deepscm/run_counterfactuals.sh 3 --ids A6K2W8Y9_0001 # figures of chosen subjects
```

Settings: `configs/deepscm/reference.yaml`. To redo a stage, delete its `.pt` file and those after it.

## Data

The images come from the loaders of `train_PD_model`, `PD_model_evaluation` and `seqxai`; `data.py` only
adds tau, age and covariates from the matched table (`SubjectTable`, `BatchAdapter`).

| Stage | Subjects | Pattern sampler |
|---|---|---|
| `warmup` (off by default) | unmatched women | none: nothing to match |
| `base` | training controls | controls on their own pattern |
| `predictor_*`, `disease` | case-control pairs, a new control each epoch | `paired_control` |
| validation, counterfactuals | all | own pattern, deterministic views |

Always left out: controls who later got PD (their tau counts from someone else's diagnosis), and q12-q13 of
women whose q12 was filled in by someone else (`rempli_seulq12 == 0`).

## Reading the results

1. `soundness_val.json`, `predictor_auc`: if the stage predictor cannot tell PD from controls, stop there.
2. `composition_l1` well below `blank_l1`. In the log, `kl` must not sit at 0 during `base`.
3. `cf_case_to_control_detected` close to `real_control_detected`, and `cf_control_to_case_detected` close
   to `real_case_detected`. Higher than that means an exaggerated disease.
4. `effect_by_stage.png`: the two counterfactual curves should follow the real one, and all should be near
   1 at -20 years. "Ink area" is only a summary; run `handwriting_features` on `--save_images` output for more.

Known bias, seen in `recovery_check`: more than 10 years before diagnosis the model still applies a 12-20%
ink loss where the true effect is nil. Do not read an early effect from the counterfactual curves unless the
real curve shows it too.

Limits: after diagnosis the effect is "PD as usually treated" (treatment is not observed); the size of a
counterfactual change is a property of the model class as well as of the data.

## Use from Python

```python
from src.utils.deepscm import load_run, time_shift
model, predictors, params, categories = load_run(".../PD/deepscm/v_3", "cuda")
healthy = model.counterfactual(batch, D_cf=torch.zeros_like(batch["D"]), tau_cf=batch["tau"])
later = time_shift(model, batch, years=5)      # age and tau move together
```

## Tests

```bash
python -m pytest -q src/utils/deepscm/tests/test_pipeline.py     # scripts and loaders on synthetic shards
python -m src.utils.deepscm.tests.recovery_check /tmp/check      # recovers a known disease effect
```

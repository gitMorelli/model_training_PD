"""How many subjects the pattern sampler removes, step by step, and the class counts before and after.

Written by train_PD_model to <checkpoint folder>/v_<version>/pattern_sampler_log.txt.
"""
import numpy as np
import pandas as pd


def loaded_subjects(sampler, train_df, split, exclusion_set):
    """Rows of train_df (one per subject) that the dataloader of this split yields."""
    df = train_df[train_df["split"] == split].drop_duplicates("unique_id")
    df = df[~df["unique_id"].isin(exclusion_set)]
    return df[np.array([sampler.usable(u, split) for u in df["unique_id"]], dtype=bool)]


def adjust_class_counts(counts, sampler, train_df, exclusion_set, class_col):
    """Class counts of the training set without the subjects the sampler never yields. The counts set the
    class weights and the length of the learning rate schedule."""
    df = train_df[train_df["split"] == "train"].drop_duplicates("unique_id")
    df = df[~df["unique_id"].isin(exclusion_set)]
    lost = df[~df["unique_id"].isin(loaded_subjects(sampler, train_df, "train", exclusion_set)["unique_id"])]
    lost = lost[class_col].value_counts()
    return [max(int(n) - int(lost.get(c, 0)), 0) for c, n in enumerate(counts)]


def sampler_report(sampler, train_df, exclusion_set, val_exclusion_set, class_col, splits=("train", "val"),
                   excluded_label="excluded by the class balancing") -> str:
    log = sampler.elimination
    split_of = train_df.drop_duplicates("unique_id").set_index("unique_id")["split"]
    excluded = {"train": exclusion_set, "val": val_exclusion_set}
    out = ["Subjects and steps left after each filter of the pattern sampler.",
           "A step is a questionnaire with at least one chunk; a subject is removed when no step is left."]

    for split in splits:
        ids = log.is_case.index[log.is_case.index.map(split_of) == split]
        rows, before = [], None
        for name, steps in log.stages:
            left = steps[steps.index.isin(ids)]
            is_case = log.is_case[left.index]
            now = (int(is_case.sum()), int((~is_case).sum()), int(left.sum()))
            rows.append((name, now, before))
            before = now
        final = loaded_subjects(sampler, train_df, split, excluded[split])["unique_id"]
        usable = [u for u in ids if sampler.usable(u, split)]
        for name, left in (("no step shared with the matched case (training only)", usable),
                           (excluded_label, [u for u in usable if u in set(final)])):
            if split == "val" and "training only" in name:
                continue
            is_case = log.is_case[left]
            now = (int(is_case.sum()), int((~is_case).sum()), None)
            rows.append((name, now, before))
            before = now
        table = pd.DataFrame([{
            "filter": name,
            "cases removed": "" if b is None else b[0] - n[0], "controls removed": "" if b is None else b[1] - n[1],
            "steps removed": "" if b is None or n[2] is None or b[2] is None else b[2] - n[2],
            "cases left": n[0], "controls left": n[1], "steps left": "" if n[2] is None else n[2],
        } for name, n, b in rows])
        out += ["", f"=== {split} ===", table.to_string(index=False)]

        first = train_df[train_df["split"] == split].drop_duplicates("unique_id")[class_col].value_counts()
        last = train_df[train_df["unique_id"].isin(set(final))].drop_duplicates("unique_id")[class_col].value_counts()
        out.append(f"Class counts ({class_col}):")
        for title, c in (("initial", first), ("final", last)):
            total = int(c.sum())
            out.append(f"  {title:8s}" + "  ".join(f"class {k}: {int(c.get(k, 0))} ({c.get(k, 0) / max(total, 1):.1%})"
                                                   for k in sorted(first.index)) + f"  total: {total}")
    return "\n".join(out) + "\n"

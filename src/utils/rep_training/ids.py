"""Identifier helpers.

A row id (``unique_id``, called ``subject_id`` in the long dataframe) has the
form ``XXX_YY`` where ``XXX`` is the person and ``YY`` the case/control group.
The same person can appear in several groups, so any split that must keep a
person on one side has to group on ``XXX``, not on the full id.
"""
from typing import Callable, Optional, Union

import numpy as np

PersonIdFn = Callable[[str], str]


def make_person_id_fn(sep: str = "_") -> PersonIdFn:
    """Return a function mapping ``"XXX_YY"`` -> ``"XXX"``.

    Splits on the *last* separator so a person id that itself contains the
    separator is kept whole.
    """
    def person_id(uid) -> str:
        s = str(uid)
        if sep not in s:
            raise ValueError(f"id {s!r} does not contain the separator {sep!r}; "
                             "expected the form <person>{sep}<group>")
        return s.rsplit(sep, 1)[0]
    return person_id


def person_ids(uids, person_id_fn: Optional[Union[PersonIdFn, str]] = None) -> np.ndarray:
    """Vectorised person id extraction.

    person_id_fn : callable, or a separator string, or None (separator "_").
    """
    if person_id_fn is None or isinstance(person_id_fn, str):
        person_id_fn = make_person_id_fn(person_id_fn or "_")
    return np.array([person_id_fn(u) for u in uids], dtype=object)

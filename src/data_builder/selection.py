"""Fill fixed question slots using successful families from disjoint reserves."""

from collections import Counter, defaultdict

from .build_questions import stratum
from .common import DIALECTS


def select_families(originals, reserves, ensure_family, rejected_ids=()):
    """Preserve dataset, split and MMLU subject for every replaced slot.

    ensure_family returns all four checked variants and can persist inference
    checkpoints. Never duplicate questions or use a failed rewrite to fill a slot.
    """
    rejected = set(rejected_ids)
    by_stratum = defaultdict(list)
    original_ids = {r["id"] for r in originals}
    all_ids = [r["id"] for r in originals + reserves]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Original and reserve question IDs must be unique and disjoint")
    for row in reserves:
        by_stratum[stratum(row)].append(row)
    cursors = Counter()
    selected, candidates, replacements = [], [], []

    def acceptable(base):
        if base["id"] in rejected:
            return None
        family = ensure_family(base)
        if (len(family) != len(DIALECTS) or {r["dialect"] for r in family} != set(DIALECTS)
                or any(r["base_id"] != base["id"] for r in family)):
            raise ValueError(f"Incomplete rewrite family: {base['id']}")
        return family if all(r["qa"]["ok"] for r in family) else None

    for original in originals:
        choice = original
        family = acceptable(choice)
        key = stratum(original)
        pool = by_stratum[key]
        while family is None:
            if cursors[key] >= len(pool):
                raise ValueError(f"Replacement pool exhausted for {key}; no undersized final dataset was written")
            choice = pool[cursors[key]]
            cursors[key] += 1
            family = acceptable(choice)
        selected.append(choice)
        candidates.extend(family)
        if choice["id"] not in original_ids:
            replacements.append({"original_id": original["id"], "selected_id": choice["id"],
                                 "dataset": choice["dataset"], "split": choice["split"],
                                 "subject": choice.get("subject")})
    if Counter(map(stratum, selected)) != Counter(map(stratum, originals)):
        raise ValueError("Replacement changed the target counts")
    return selected, candidates, replacements

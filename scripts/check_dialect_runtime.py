"""Optional live equivalence check against previously generated baseline rows.

Run from repo root with .venv-dialect:
python -m scripts.check_dialect_runtime --baseline path/to/candidates_aave.jsonl
"""

import argparse
import random
import time
from pathlib import Path

from src.data_builder.common import configure_cache, read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    configure_cache()
    import numpy as np
    import torch
    from src.data_builder.build_dialects import rewrite_one
    from src.data_builder.checks import check_rewrite
    from src.data_builder.multivalue_runtime import create_dialect, load_dialects
    torch.set_num_threads(4)
    model = create_dialect(load_dialects(), "AfricanAmericanVernacular", 42)
    started = time.monotonic()
    baseline = read_jsonl(args.baseline)[:args.count]
    for old in baseline:
        seed = old["rewrite_seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        base = {**old, "id": old["base_id"], "question": old["original_question"]}
        new = rewrite_one(base, "aave", model.transform, seed)
        old_qa = check_rewrite(old["original_question"], old["question"]) if old["question"] is not None else old["qa"]
        if new["question"] != old["question"] or new["qa"] != old_qa:
            raise AssertionError(f"Optimized output differs for {old['id']}")
        print(f"Matched {old['id']}", flush=True)
    print(f"All {len(baseline)} baseline rewrites match; {time.monotonic() - started:.1f}s for parsing + rewriting")


if __name__ == "__main__":
    main()

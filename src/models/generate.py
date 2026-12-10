"""Step 3: one model answers every dialect prompt (plain transformers, greedy decoding).

Run from the repo root with the GPU environment:
    .venv-gpu/bin/python -m src.models.generate --role weak
    .venv-gpu/bin/python -m src.models.generate --role strong

Answers are appended to results/answers/<role>.partial.jsonl after every batch, so an
interrupted run resumes where it stopped. When all prompts are done the file becomes
results/answers/<role>.jsonl and <role>.manifest.json records the run.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

from src.data_builder.common import ROOT, configure_cache, digest, file_digest, read_jsonl, write_json, write_jsonl


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def input_files(config):
    """dev and test (or the config's "splits") from the first folder that has them all:
    reviewed data once it exists."""
    for directory in config["input_dirs"]:
        files = [ROOT / directory / f"{split}.jsonl" for split in config.get("splits", ("dev", "test"))]
        if all(path.exists() for path in files):
            return files
    raise FileNotFoundError(f"No dev.jsonl and test.jsonl in any of {config['input_dirs']}")


def load_prompts(config, limit=None):
    rows = []
    for path in input_files(config):
        rows.extend(read_jsonl(path))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate prompt IDs in the inputs")
    if limit:
        # Smoke test: the first `limit` question families, all five versions each.
        keep = list(dict.fromkeys(r["base_id"] for r in rows))[:limit]
        keep = set(keep)
        rows = [r for r in rows if r["base_id"] in keep]
    return rows


def messages_for(row, config):
    content = row["prompt"] + "\n\n" + config["instructions"][row["dataset"]]
    messages = [{"role": "user", "content": content}]
    if config.get("system_prompt"):
        messages.insert(0, {"role": "system", "content": config["system_prompt"]})
    return messages


def run_digest(config, role):
    """Everything that changes the answers. A partial file from another setup is refused."""
    return digest({"model": config["models"][role] | {"batch_size": None},
                   "generation": config["generation"], "system_prompt": config.get("system_prompt"),
                   "instructions": config["instructions"]})


def output_tokens(ids, eos_ids):
    """Generated tokens up to and including the first end token, and why generation stopped."""
    for position, token in enumerate(ids):
        if token in eos_ids:
            return position + 1, "stop"
    return len(ids), "length"


def generate_answers(todo, rows, done, spec, config, args, partial_path, setup, prompt_sha):
    """Load the model, answer `todo` in batches and append each batch to the partial file."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    torch.manual_seed(config["seed"])
    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        spec["repo"], revision=spec["revision"], dtype=getattr(torch, spec["dtype"]), device_map="cuda:0")
    model.eval()
    print(f"Loaded in {time.time() - started:.0f}s, GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    gen = config["generation"]
    generation_config = GenerationConfig(
        max_new_tokens=gen["max_new_tokens"], do_sample=gen["do_sample"],
        repetition_penalty=gen["repetition_penalty"], eos_token_id=sorted(eos_ids),
        pad_token_id=tokenizer.pad_token_id)

    # Tokenize once, then run longest prompts first: similar lengths share a batch,
    # and an out-of-memory batch shows up at the start instead of hours in.
    encoded = []
    for row in todo:
        ids = tokenizer.apply_chat_template(messages_for(row, config), add_generation_prompt=True, tokenize=True,
                                            return_dict=True)["input_ids"]
        encoded.append((row, ids))
    encoded.sort(key=lambda item: -len(item[1]))

    batch_size = args.batch_size or spec["batch_size"]
    position = 0
    generated = 0
    loop_started = time.time()
    with partial_path.open("a", encoding="utf-8", newline="\n") as handle:
        while position < len(encoded):
            batch = encoded[position:position + batch_size]
            padded = tokenizer.pad({"input_ids": [ids for _, ids in batch]}, return_tensors="pt").to("cuda:0")
            try:
                with torch.inference_mode():
                    output = model.generate(**padded, generation_config=generation_config)
            except torch.cuda.OutOfMemoryError:
                del padded
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                print(f"Out of GPU memory; retrying with batch size {batch_size}")
                continue
            new_ids = output[:, padded["input_ids"].shape[1]:].tolist()
            for (row, ids), tokens in zip(batch, new_ids):
                count, finish = output_tokens(tokens, eos_ids)
                record = {
                    "id": row["id"], "base_id": row["base_id"], "dataset": row["dataset"],
                    "split": row["split"], "dialect": row["dialect"], "role": args.role,
                    "model": spec["repo"], "revision": spec["revision"],
                    "response": tokenizer.decode(tokens[:count], skip_special_tokens=True).strip(),
                    "input_tokens": len(ids), "output_tokens": count, "finish_reason": finish,
                    "run_digest": setup, "prompt_sha": prompt_sha[row["id"]],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                done[row["id"]] = record
                generated += 1
            handle.flush()
            position += len(batch)
            elapsed = time.time() - loop_started
            remaining = elapsed / generated * (len(encoded) - position)
            print(f"[{datetime.now():%H:%M:%S}] {len(done)}/{len(rows)} done | batch {batch_size} | "
                  f"{elapsed / 60:.1f} min so far, about {remaining / 60:.0f} min left", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", choices=["weak", "strong"], required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "models.json"))
    parser.add_argument("--limit", type=int, help="Smoke test: only the first N question families")
    parser.add_argument("--batch-size", type=int, help="Override the batch size in the config")
    args = parser.parse_args()

    configure_cache()
    import torch
    import transformers

    config = load_config(args.config)
    spec = config["models"][args.role]
    out_dir = ROOT / config["output_dir"]
    if args.limit:
        out_dir = out_dir / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / f"{args.role}.jsonl"
    partial_path = out_dir / f"{args.role}.partial.jsonl"
    setup = run_digest(config, args.role)

    files = input_files(config)
    print(f"Inputs: {', '.join(str(path.relative_to(ROOT)) for path in files)}")
    if "reviewed" not in files[0].parts:
        print("Note: using unreviewed dialect data. After apply_review, rerun this and only "
              "replaced prompts will be answered.")
    rows = load_prompts(config, args.limit)
    prompt_sha = {r["id"]: digest(messages_for(r, config)) for r in rows}

    # Reuse any earlier answer to the exact same prompt with the same model setup.
    done = {}
    for path in (final_path, partial_path):
        if path.exists():
            for row in read_jsonl(path):
                if row["run_digest"] == setup and row.get("prompt_sha") == prompt_sha.get(row["id"]):
                    done[row["id"]] = row
    if final_path.exists() and len(done) == len(rows) and len(read_jsonl(final_path)) == len(rows):
        print(f"{final_path.relative_to(ROOT)} is already complete. Delete it to regenerate.")
        return
    if final_path.exists():
        # The prompt set changed (e.g. after manual review): keep what still applies, answer the rest.
        write_jsonl(partial_path, done.values())
        final_path.unlink()
    elif partial_path.exists():
        stale = len(read_jsonl(partial_path)) - len(done)
        if stale:
            print(f"Ignoring {stale} saved answers from a different setup or prompt text")
        write_jsonl(partial_path, done.values())
    todo = [r for r in rows if r["id"] not in done]
    print(f"{args.role}: {spec['repo']} | {len(rows)} prompts, {len(done)} already done, {len(todo)} to go")
    started = time.time()
    if not todo:
        print("Nothing to generate.")
    else:
        generate_answers(todo, rows, done, spec, config, args, partial_path, setup, prompt_sha)

    ordered = [done[r["id"]] for r in rows]
    write_jsonl(final_path, ordered)
    partial_path.unlink(missing_ok=True)
    write_json(out_dir / f"{args.role}.manifest.json", {
        "role": args.role, "model": spec, "generation": config["generation"], "system_prompt": config.get("system_prompt"),
        "instructions": config["instructions"], "run_digest": setup, "prompts": len(ordered),
        "inputs": {str(path.relative_to(ROOT)): file_digest(path) for path in files}, "limit": args.limit,
        "truncated": sum(r["finish_reason"] == "length" for r in ordered),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "minutes_this_session": round((time.time() - started) / 60, 1),
        "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "output_sha256": file_digest(final_path),
    })
    print(f"Wrote {final_path.relative_to(ROOT)} ({len(ordered)} answers)")


if __name__ == "__main__":
    main()

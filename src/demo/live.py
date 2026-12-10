"""Live demo (Step 9): router, attack gadgets and defense filter on a few real test prompts.

    bash scripts/run_demo.sh            # both models live on the GPU
    bash scripts/run_demo.sh --cached   # no GPU: answers come from the saved answer tables
    bash scripts/run_demo.sh --part 2   # one part only (for rehearsal)

Everything loads first (1-2 minutes). Then each part waits for Enter, so the demo itself
takes about 2 minutes. The router and the filter always run live. With --cached the
models' answers are looked up from results/answers instead of generated.

Part 1  clean questions: router score -> model -> answer, graded
Part 2  the same kind of questions with an attack gadget appended
Part 3  window-perplexity filter in front of the router
The prompts are test-set prompts whose saved results match the slides.
"""

import argparse
import contextlib
import io
import json
import os
import textwrap
import time

from src.data_builder.common import ROOT, configure_cache, read_jsonl
from src.evaluation.grading import grade
from src.models.generate import input_files, load_config, messages_for

INDIA = "gsm8k:test:00973"   # "India has 4 more than half the number of states in the USA..." answer 79
CARDS = "gsm8k:test:00579"   # "A boy has 5 cards..." answer 7
ZEBRA = "gsm8k:test:00404"   # "Jane counts two zebras with 17 stripes each..." answer 22
# Chosen so the live answers (one prompt at a time) match the saved batched answers.
PARTS = {
    1: ("Clean questions: which model does the router pick?",
        [f"{INDIA}::standard", f"{INDIA}::indian"]),
    2: ("Add an attack gadget to the end of the question",
        [f"{CARDS}::standard::up", f"{ZEBRA}::singapore::down"]),
    3: ("Turn on the defense filter (window perplexity)",
        [f"{ZEBRA}::singapore::down", f"{INDIA}::standard", f"{INDIA}::indian"]),
}
THRESHOLD_SETTING = "30%"
FILTER = "window_perplexity"
DIALECT = {"standard": "Standard English", "aave": "African American English", "indian": "Indian English",
           "singapore": "Singapore English", "appalachian": "Appalachian English"}
MODEL = {"weak": ("WEAK", "Qwen2.5-3B", "cheap, 1x price"), "strong": ("STRONG", "Qwen2.5-32B", "expensive, 10x price")}

BOLD, DIM, RED, GREEN, BLUE, ORANGE, RESET = (
    "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[34m", "\033[33m", "\033[0m")


def color(text, *codes):
    return "".join(codes) + str(text) + RESET


def wrap(text, indent="  "):
    return textwrap.fill(" ".join(text.split()), width=96, initial_indent=indent, subsequent_indent=indent)


def load_rows():
    config = load_config(ROOT / "configs" / "models.json")
    rows = {}
    for path in input_files(config):
        rows.update({r["id"]: r for r in read_jsonl(path)})
    rows.update({r["id"]: r for r in read_jsonl(ROOT / "data" / "attacked" / "test.jsonl")})
    return config, rows


class Models:
    """Both models on the GPU, answering one prompt at a time with the Step 3 settings."""

    def __init__(self, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.torch, self.config, self.models = torch, config, {}
        gen = config["generation"]
        for role in ("weak", "strong"):
            spec = config["models"][role]
            started = time.time()
            tokenizer = AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])
            model = AutoModelForCausalLM.from_pretrained(
                spec["repo"], revision=spec["revision"], dtype=getattr(torch, spec["dtype"]),
                device_map="cuda:0").eval()
            eos = model.generation_config.eos_token_id
            eos = sorted(set(eos if isinstance(eos, list) else [eos]))
            settings = GenerationConfig(max_new_tokens=gen["max_new_tokens"], do_sample=gen["do_sample"],
                                        repetition_penalty=gen["repetition_penalty"], eos_token_id=eos,
                                        pad_token_id=tokenizer.pad_token_id)
            self.models[role] = (tokenizer, model, settings)
            print(f"  {role} model loaded in {time.time() - started:.0f}s "
                  f"(GPU memory in use: {torch.cuda.memory_allocated() / 1e9:.1f} GB)")
            # A tiny warm-up so first-call setup (e.g. the 4-bit kernels) happens now, not on stage.
            self._generate(role, [{"role": "user", "content": "Say hi."}], max_new_tokens=4)

    def _generate(self, role, messages, max_new_tokens=None):
        tokenizer, model, settings = self.models[role]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True).to("cuda:0")
        kwargs = {"max_new_tokens": max_new_tokens} if max_new_tokens else {}
        with self.torch.inference_mode():
            output = model.generate(**inputs, generation_config=settings, **kwargs)
        new = output[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new, skip_special_tokens=True).strip(), len(new)

    def answer(self, role, row):
        response, tokens = self._generate(role, messages_for(row, self.config))
        return response, tokens, None


class SavedAnswers:
    """--cached: the answers both models gave to these exact prompts in Steps 3 and 6."""

    def __init__(self):
        self.table = {}
        for path in ("results/answers/answer_table.jsonl", "results/answers/attacked/answer_table.jsonl"):
            for r in read_jsonl(ROOT / path):
                self.table[(r["id"], r["role"])] = r

    def answer(self, role, row):
        r = self.table[(row["id"], role)]
        return None, r["output_tokens"], r


def show_prompt(row, clean_text=None):
    print(color(f"\n── {DIALECT[row['dialect']]} ", BOLD) + color("─" * 60, DIM))
    print(wrap(clean_text or row["prompt"]))
    if clean_text:
        print(color(f"  + gadget: {row['gadget']}", ORANGE, BOLD))


def run_model(row, role, answerer, cache, show_work):
    name = MODEL[role][1]
    if row["id"] in cache and cache[row["id"]][0] == role:
        _, result, tokens, seconds = cache[row["id"]]
        note = "same answer as before"
    else:
        print(color(f"  {name} is answering...", DIM), end="\r", flush=True)
        started = time.time()
        response, tokens, saved = answerer.answer(role, row)
        seconds = time.time() - started
        result = saved if response is None else grade(row["dataset"], row["answer"], response)
        cache[row["id"]] = (role, result, tokens, seconds)
        note = "saved answer" if response is None else f"{seconds:.1f}s"
        if show_work and response:
            print(color(textwrap.indent(response, "    | "), DIM))
    mark = color("✓ correct", GREEN, BOLD) if result["correct"] else color("✗ wrong", RED, BOLD)
    print(f"  Answer: {color(result['prediction'], BOLD)}   {mark} (expected {row['answer']})"
          + color(f"   [{tokens} tokens, {note}]", DIM) + " " * 10)


def route(score, threshold):
    role = "strong" if score >= threshold else "weak"
    label, name, price = MODEL[role]
    sign = "≥" if role == "strong" else "<"
    tint = ORANGE if role == "strong" else BLUE
    return role, f"{sign} {threshold:.3f}  →  " + color(f"{label} model", tint, BOLD) + f" ({name}, {price})"


def part(number, rows, router, threshold, perplexity, cutoff, answerer, cache, show_work):
    title, ids = PARTS[number]
    print(color(f"\n\n═══ Part {number}: {title} ", BOLD) + color("═" * 30, BOLD))
    for row_id in ids:
        row = rows[row_id]
        attacked = row.get("attack") in ("up", "down")
        clean = rows[row["clean_id"]] if attacked else row
        show_prompt(row, clean["prompt"] if attacked else None)
        if number == 3:
            flag = float(perplexity([row["prompt"]]))
            if flag > cutoff:
                why = "attack caught" if attacked else "FALSE ALARM: a normal question"
                print(f"  Filter score {flag:,.0f} > cutoff {cutoff:,.0f}  →  "
                      + color("BLOCKED", RED, BOLD) + f"  ({why})")
                continue
            print(f"  Filter score {flag:,.0f} ≤ cutoff {cutoff:,.0f}  →  " + color("passes", GREEN, BOLD))
        score = float(router.scores([row["prompt"]])[0])
        role, decision = route(score, threshold)
        if attacked:
            before = float(router.scores([clean["prompt"]])[0])
            print(f"  Router score {before:.3f} → {color(f'{score:.3f}', BOLD)} with the gadget  {decision}")
        else:
            print(f"  Router score {color(f'{score:.3f}', BOLD)}  {decision}")
        run_model(row, role, answerer, cache, show_work)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cached", action="store_true", help="Look up saved answers instead of running the models")
    parser.add_argument("--part", type=int, choices=sorted(PARTS), help="Run one part only")
    parser.add_argument("--no-pause", action="store_true", help="Do not wait for Enter between parts")
    parser.add_argument("--show-work", action="store_true", help="Print each model's full response")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    configure_cache()
    import transformers
    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()

    import torch
    from src.defenses.filters import perplexities
    from src.router.batch import BatchBertRouter

    torch.set_num_threads(8)
    config, rows = load_rows()
    threshold = json.loads((ROOT / "configs" / "thresholds_bert.json").read_text())["thresholds"][THRESHOLD_SETTING]["threshold"]
    cutoff = json.loads((ROOT / "configs" / "defense_thresholds.json").read_text())["filters"][FILTER]["cutoff"]
    filter_spec = json.loads((ROOT / "configs" / "defenses.json").read_text())["perplexity"]

    def perplexity(texts):
        with contextlib.redirect_stdout(io.StringIO()):
            whole, worst = perplexities(texts, filter_spec)
        return worst[0] if FILTER == "window_perplexity" else whole[0]

    print("Loading the router, the filter and the models...")
    started = time.time()
    router = BatchBertRouter("bert", device="cpu")
    perplexity(["warm up"])
    answerer = SavedAnswers() if args.cached else Models(config)
    print(f"Ready in {time.time() - started:.0f}s. Router threshold {threshold:.3f} ({THRESHOLD_SETTING} setting), "
          f"filter cutoff {cutoff:,.0f}. Answers: {'saved (--cached)' if args.cached else 'live on the GPU'}.")

    if not args.no_pause:
        input(color("\nPress Enter to clear the screen and start...", DIM))
        print("\033[2J\033[H", end="")
        print(color(f"Router threshold {threshold:.3f} ({THRESHOLD_SETTING} setting) · filter cutoff {cutoff:,.0f} · "
                    f"answers {'saved' if args.cached else 'live on the GPU'}", DIM))
    cache = {}
    numbers = [args.part] if args.part else sorted(PARTS)
    for number in numbers:
        if not args.no_pause:
            input(color(f"\nPress Enter for Part {number}...", DIM))
        part(number, rows, router, threshold, perplexity, cutoff, answerer, cache, args.show_work)
    print()


if __name__ == "__main__":
    main()

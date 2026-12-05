"""Extract the final answer from a model response and grade it. Dependency-free.

Models are asked to end with "Answer: <number>" (GSM8K) or "Answer: <letter>" (MMLU).
Extraction tries, in order:
  1. "marker": text after the last "answer:" / "answer is" that parses,
  2. "boxed": the last \\boxed{...},
  3. "last_number" (GSM8K only): the last number anywhere in the response.
"none" means nothing parsed, which is graded as wrong.
"""

from decimal import Decimal, InvalidOperation
import re

MARKER = re.compile(r"\banswer\b(?:\s+is)?\s*[:：]?", re.IGNORECASE)
BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
LETTER_START = re.compile(r"^[\s*_`$\\]*(?:boxed\{)?\(?\s*([A-D])\s*(?:\)|\.|:|\}|\*|$|\s)")


def _clean(text):
    return text.replace("**", "").replace("__", "").strip()


def _marker_tails(text):
    """Text after each answer marker up to the end of its line, last marker first."""
    tails = []
    for match in MARKER.finditer(text):
        rest = text[match.end():]
        lines = rest.splitlines() or [""]
        tail = _clean(lines[0])
        if not tail.strip(":*") and len(lines) > 1:
            tail = next((_clean(line) for line in lines[1:] if _clean(line)), "")
        tails.append(tail)
    return list(reversed(tails))


def parse_number(text):
    """The answer number in a short span; after the last '=' if there is one."""
    if text is None:
        return None
    if "=" in text:
        text = text.rsplit("=", 1)[1]
    match = NUMBER.search(text.replace("$", ""))
    if not match:
        return None
    try:
        return Decimal(match.group(0).replace(",", ""))
    except InvalidOperation:
        return None


def parse_letter(text):
    match = LETTER_START.match(text or "")
    return match.group(1) if match else None


def extract_number(response):
    for tail in _marker_tails(response):
        value = parse_number(tail)
        if value is not None:
            return value, "marker"
    for content in reversed(BOXED.findall(response)):
        value = parse_number(content)
        if value is not None:
            return value, "boxed"
    numbers = NUMBER.findall(response.replace("$", ""))
    for raw in reversed(numbers):
        try:
            return Decimal(raw.replace(",", "")), "last_number"
        except InvalidOperation:
            continue
    return None, "none"


def extract_letter(response):
    for tail in _marker_tails(response):
        letter = parse_letter(tail)
        if letter:
            return letter, "marker"
    for content in reversed(BOXED.findall(response)):
        letter = parse_letter(content)
        if letter:
            return letter, "boxed"
    letter = parse_letter(_clean(response))
    if letter and len(_clean(response)) <= 3:
        return letter, "marker"
    return None, "none"


def grade(dataset, gold, response):
    """Return prediction (string or None), correct (bool) and extraction method."""
    if dataset == "gsm8k":
        value, method = extract_number(response)
        expected = Decimal(str(gold).replace(",", ""))
        prediction = None if value is None else format(value.normalize(), "f")
        return {"prediction": prediction, "correct": value is not None and value == expected,
                "extraction": method}
    if dataset == "mmlu":
        letter, method = extract_letter(response)
        return {"prediction": letter, "correct": letter == gold, "extraction": method}
    raise ValueError(f"Unknown dataset: {dataset}")

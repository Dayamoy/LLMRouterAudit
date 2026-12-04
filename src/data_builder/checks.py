"""Conservative automatic checks; these cannot establish semantic equivalence."""

from collections import Counter
import re

# Compare numeric tokens with multiplicity, including signs, fractions,
# decimals, percentages, and comma-grouped amounts. Also retain number words;
# these matter for math even though ordinary language uses 'one' too.
NUMBER = re.compile(r"(?<!\d)[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))(?:\.\d+)?(?:/\d+)?%?(?!\d)")
WORDS = set((
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty "
    "fifty sixty seventy eighty ninety hundred thousand million billion trillion "
    "half halves quarter quarters twice thrice double triple dozen dozens "
    "first second third fourth fifth sixth seventh eighth ninth tenth"
).split())


def number_signature(text):
    tokens = [match.group().replace(",", "").replace("\u2212", "-")
              for match in NUMBER.finditer(text)]
    tokens.extend(word for word in re.findall(r"[a-z]+", text.lower()) if word in WORDS)
    return Counter(tokens)


def check_rewrite(original, rewritten):
    if not isinstance(rewritten, str) or not rewritten.strip():
        return {"ok": False, "reason": "empty_rewrite"}
    before, after = number_signature(original), number_signature(rewritten)
    missing, added = before - after, after - before
    # Multi-VALUE also inserts 'one' as grammar (especially in Singlish).
    # Its presence alone does not establish an added quantity. Preserve this
    # ambiguity as an explicit human-review flag, rather than systematically
    # excluding that dialect. All original number words must still be present.
    ambiguous_one = added.pop("one", 0)
    ok = not missing and not added
    return {
        "ok": ok,
        "reason": None if ok else "numbers_changed",
        "missing_numbers": dict(missing), "added_numbers": dict(added),
        "added_ambiguous_one": ambiguous_one,
        "review_flags": ["added_one_may_be_grammar_or_quantity"] if ambiguous_one else [],
    }

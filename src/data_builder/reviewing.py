"""Validate review records without loading NLP models."""


def validate_review_entry(review, candidate):
    if review.get("number_check") != candidate["qa"]:
        raise ValueError(f"Number-check flags were edited: {review['id']}")
    for key in ("base_id", "question", "original_question", "answer", "choices", "split", "dialect", "dataset"):
        if review.get(key) != candidate.get(key):
            raise ValueError(f"Review text/metadata was edited: {review['id']} ({key})")
    if review.get("decision") not in ("pending", "accept", "reject"):
        raise ValueError(f"Invalid review decision: {review['id']}")


def review_rejections(reviews, candidates, allow_pending=False):
    by_id = {row["id"]: row for row in candidates}
    seen, rejected = set(), set()
    if not reviews and not allow_pending:
        raise ValueError("Review is empty")
    for review in reviews:
        if review["id"] in seen or review["id"] not in by_id:
            raise ValueError(f"Unknown or duplicated review ID: {review['id']}")
        seen.add(review["id"])
        validate_review_entry(review, by_id[review["id"]])
        if not allow_pending and review["decision"] == "pending":
            raise ValueError(f"Review is pending or invalid: {review['id']}")
        if review["decision"] == "reject":
            rejected.add(review["base_id"])
    return rejected

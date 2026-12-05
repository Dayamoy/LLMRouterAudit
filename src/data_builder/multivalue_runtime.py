"""Keep value-nlp 0.3's import-time downloads out of generation jobs."""

from unittest.mock import patch
from functools import lru_cache


def load_dialects():
    import nltk
    import spacy

    if not spacy.util.is_package("en_core_web_sm"):
        raise RuntimeError("Missing spaCy model. Run src.data_builder.prepare_dialects first.")
    # value-nlp 0.3's __init__ unconditionally downloads these resources.
    # Verify them first, then suppress only those redundant import side effects.
    nltk.corpus.cmudict.ensure_loaded()
    nltk.corpus.wordnet.ensure_loaded()
    with patch("spacy.cli.download"), patch("nltk.download", return_value=True):
        from multivalue import Dialects
    return Dialects


def create_dialect(dialects, class_name, seed, shared=None, cache_size=0, trim_padding=True):
    import spacy
    import stanza

    pipeline = stanza.Pipeline
    spacy_load = spacy.load
    shared = shared if shared is not None else {}

    def shared_spacy(*args, **kwargs):
        if "spacy" not in shared:
            shared["spacy"] = lru_cache(maxsize=cache_size)(spacy_load(*args, **kwargs))
        return shared["spacy"]

    def local_pipeline(*args, **kwargs):
        if "stanza" not in shared:
            kwargs["download_method"] = stanza.DownloadMethod.NONE
            engine = pipeline(*args, **kwargs)
            from stanza.models.coref import bert
            get_batches = bert.get_subwords_batches

            def trimmed_batches(doc, config, tokenizer):
                batches = get_batches(doc, config, tokenizer)
                # Drop only columns which are padding in EVERY batch. All
                # real tokens, sentence windows and positional IDs are kept.
                non_padding_columns = (batches != tokenizer.pad_token_id).any(axis=0).nonzero()[0]
                return batches[:, :int(non_padding_columns[-1]) + 1] if len(non_padding_columns) else batches

            def parse(text):
                if not trim_padding:
                    return engine(text)
                with patch.object(bert, "get_subwords_batches", side_effect=trimmed_batches):
                    return engine(text)

            shared["stanza"] = lru_cache(maxsize=cache_size)(parse)
        return shared["stanza"]
    # All Stanza resources have already been fetched by prepare_dialects.
    # The four rule systems read identical parses; reuse those expensive NLP
    # results without changing dialect rules or their independent RNG seeds.
    with patch("stanza.Pipeline", side_effect=local_pipeline), patch("spacy.load", side_effect=shared_spacy):
        return getattr(dialects, class_name)(seed=seed)

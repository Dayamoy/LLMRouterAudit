"""Download Multi-VALUE's language resources using .venv-dialect."""

import argparse
import os
import subprocess
import sys

from .common import configure_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    configure_cache()
    if sys.version_info[:2] != (3, 10):
        parser.error("Run with .venv-dialect (Python 3.10)")
    import nltk
    import spacy
    import stanza

    if not spacy.util.is_package("en_core_web_sm"):
        subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
    for resource in ("wordnet", "omw-1.4", "cmudict"):
        if not nltk.download(resource, download_dir=os.environ["NLTK_DATA"], raise_on_error=True):
            raise RuntimeError(f"Failed to download NLTK resource: {resource}")
    stanza.download("en", model_dir=os.environ["STANZA_RESOURCES_DIR"],
                    processors="tokenize,mwt,pos,lemma,depparse,coref")
    # Coreference may also download a transformer on first construction.
    from .multivalue_runtime import create_dialect, load_dialects
    model = create_dialect(load_dialects(), "IndianDialect", 42)
    print("Multi-VALUE smoke test:", model.transform("She has 16 eggs and sells 3 eggs."))
    print("Dialect resources are ready.")


if __name__ == "__main__":
    main()

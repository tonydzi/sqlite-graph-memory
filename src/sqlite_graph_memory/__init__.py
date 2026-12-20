"""Graph RAG on SQLite for AI agents — vectors for entry points, hand-written
``[[wikilinks]]`` as the graph, optional cross-encoder rerank.

The package ships four command-line entry points rather than a library API,
because that is how the pilot is actually used:

``sgm-index``
    Walk a folder of markdown notes, extract ``[[wikilinks]]``, embed the
    chunks and write the index: a NumPy ``.npy`` matrix, a pickle with the
    chunk metadata and a JSON manifest.
``sgm-ask``
    Answer a question over that index: vector search for entry points, one hop
    along the wikilink graph, dense order (rerank is opt-in with ``--rerank``).
``sgm-turnstate-hook`` / ``sgm-turnstate-show``
    Record and inspect per-session agent memory ("what happened last turn").

Importing the submodules directly is supported and stable — the tests do it —
but the heavy ML dependencies are loaded lazily inside the functions that need
them, so importing this package costs nothing beyond ``numpy``. Install the
``embeddings`` extra to get ``sentence-transformers`` and ``torch``; without it
the indexer and the reranker will tell you what is missing instead of failing
on an ``ImportError`` at startup.
"""

__version__ = "0.3.11"

__all__ = ["__version__"]

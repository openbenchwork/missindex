"""missindex: exhaustive partial-cache embedding merge ownership harness."""

from __future__ import annotations

__version__ = "0.1.0"

from .vectors import DOC_IDS, N_DOCS, document_vector_lists, document_vectors

__all__ = [
    "DOC_IDS",
    "N_DOCS",
    "__version__",
    "document_vector_lists",
    "document_vectors",
]

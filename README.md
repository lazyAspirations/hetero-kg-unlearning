"""
hetero-kg-unlearning
--------------------
Zero-dependency Python 3 prototype for:
1. Ingesting heterogeneous data (CSV, JSON, plain text)
2. Building a provenance-aware Knowledge Graph (multi-source triple lineage)
3. Hybrid retrieval (BM25 lexical ranking + 1-hop graph expansion)
4. Exact selective source-level unlearning (retaining facts backed by other sources)
5. Automated audit verifying zero leakage and equivalence to a clean rebuild

Usage:
    python hetero_kg_unlearning.py
"""

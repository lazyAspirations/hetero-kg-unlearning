# hetero-kg-unlearning

Zero-dependency Python 3 prototype for **heterogeneous data ingestion**, **provenance-aware Knowledge Graph indexing**, **hybrid retrieval**, and **exact selective source-level unlearning** with an automated equivalence audit.

## Features

1. **Heterogeneous ingestion** — loads structured CSV rows, semi-structured JSON records, and plain-text notes (with caller-supplied triples) into one unified store.
2. **Multi-source provenance tracking** — tracks every `(subject, predicate, object)` triple alongside the full set of `source_id`s supporting it (`triple_sources` and `source_triples`).
3. **Hybrid retrieval (`BM25` + 1-hop KG)** — ranks documents using BM25 lexical scoring (`k1=1.5, b=0.75`) and attaches 1-hop outgoing graph facts with provenance sources for entities mentioned in the query.
4. **Exact selective source-level unlearning** — `unlearn_source(source_id)` removes all documents and *exclusive* triples belonging to that source, retains *shared* triples still corroborated by other sources (stripping only the removed `source_id`), and decrements `df` / `total_tokens` cleanly.
5. **Automated verification audit** — checks for zero post-unlearning leakage from the removed source, verifies shared-fact retention, and asserts exact `snapshot_state()` parity (`triples`, `docs`, `df`, `total_tokens`) against a clean index rebuilt from scratch without that source.

## Requirements & Usage

- **Python 3.10+** (standard library only — zero external packages required)

```bash
git clone [https://github.com/lazyAspirations/hetero-kg-unlearning.git](https://github.com/lazyAspirations/hetero-kg-unlearning.git)
cd hetero-kg-unlearning
python hetero_kg_unlearning.py
```

## Architecture Overview

| Method | Role |
| :--- | :--- |
| `ingest_csv(csv_text, source_id)` | Parses `subject,predicate,object` CSV rows into triples and searchable documents. |
| `ingest_json(json_text, source_id)` | Parses entity/attribute JSON records into triples and searchable documents. |
| `ingest_text(note_text, source_id, triples)` | Stores plain-text notes alongside supplied `Triple` objects. |
| `query(question, top_k=3)` | Runs BM25 document ranking + case-insensitive 1-hop outgoing KG lookup. |
| `unlearn_source(source_id)` | Removes exclusive triples/documents, updates `df` & `total_tokens`, preserves corroborated facts. |
| `snapshot_state()` | Exports sorted state (`triples`, `docs`, `df`, `total_tokens`) for exact rebuild auditing. |

## Verified Terminal Output

Running `python hetero_kg_unlearning.py` produces:

```text
=== BEFORE UNLEARNING src_json ===
Query 'Confidential_Telemetry_99': {'hits': [{'doc_id': 'src_text:doc:1', 'source_id': 'src_text', 'format': 'text', 'score': 3.0453, 'text': 'Private_Vendor_X shared confidential telemetry log token ZQ7781 linked to Confidential_Telemetry_99 during a temporary pilot.'}, {'doc_id': 'src_json:rec:1', 'source_id': 'src_json', 'format': 'json', 'score': 2.6739, 'text': 'Private_Vendor_X provides dataset Confidential_Telemetry_99 retention policy delete_on_request'}], 'graph_facts': []}
Query 'Lyon_1 country': [{'subject': 'Lyon_1', 'predicate': 'collaborates_with', 'object': 'TU_Wien', 'sources': ['src_text']}, {'subject': 'Lyon_1', 'predicate': 'country', 'object': 'France', 'sources': ['src_csv', 'src_json']}, {'subject': 'Lyon_1', 'predicate': 'focus', 'object': 'Data_Engineering_and_AI', 'sources': ['src_json']}, {'subject': 'Lyon_1', 'predicate': 'hosts_track', 'object': 'Heterogeneous_Systems', 'sources': ['src_csv']}]

=== UNLEARNING REPORT ===
{
  "unlearned_source": "src_json",
  "removed_docs": 2,
  "removed_unique_triples": 3,
  "retained_shared_triples": 1
}

=== VERIFICATION AUDIT ===
Leakage from src_json in query hits : False (expected False)
Shared fact (Lyon_1, country, France) preserved via src_csv: True (expected True)
Exact state match vs clean rebuild  : True (expected True)
ALL CHECKS PASSED.
```

## Limitations & Next Steps

### Current Limitations
- **Source-level unlearning, not entity-level redaction:** Removing `src_json` deletes `src_json`'s own documents and exclusive triples while leaving *unremoved* sources untouched. Notice that `src_text:doc:1` still contains strings such as `"Confidential_Telemetry_99"` and `"Private_Vendor_X"` after unlearning `src_json` — this is expected for source-level unlearning and matches a clean rebuild that skips `src_json`, but it does **not** perform cross-document entity or PII redaction.
- **Synthetic in-memory fixtures:** The bundled demo runs on three small in-memory fixtures (`SAMPLE_CSV`, `SAMPLE_JSON`, `SAMPLE_TEXT`) rather than persistent storage or a large real-world benchmark.
- **Lexical retrieval & 1-hop matching:** `query()` combines BM25 lexical scoring with case-insensitive substring matching on outgoing 1-hop edges only (no dense/semantic embeddings, entity resolution, or multi-hop graph traversal).
- **Manual triple extraction for text:** `ingest_text()` accepts pre-extracted `Triple` objects rather than running an automated NER or relation-extraction pipeline.
- **Single-state rebuild audit:** `snapshot_state()` audits `triples`, `docs`, `df`, and `total_tokens`; it does not yet benchmark memory or latency scaling.

### Next Steps
- Replace the synthetic fixtures with a real heterogeneous dataset slice (e.g., `arXiv cs.CL` JSON metadata, CSV author/venue tables, and paper abstracts).
- Add a `pytest` suite covering edge cases (unlearning non-existent sources, unlearning all sources to an empty index, duplicate triples within one source, and repeated ingest/unlearn cycles).
- Benchmark `unlearn_source()` latency against full rebuild time across increasing corpus sizes.
- Explore optional entity/span-level redaction policies for unremoved text documents, persistent storage (e.g., SQLite/JSONL or RDF/property graphs), and automated relation extraction.

## License

MIT License — see [`LICENSE`](LICENSE).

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

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass(frozen=True, order=True)
class Triple:
    subject: str
    predicate: str
    obj: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    source_id: str
    source_format: str
    text: str


class ProvenanceKGEngine:
    """In-memory heterogeneous KG + BM25 index with exact source unlearning."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.triple_sources: dict[Triple, set[str]] = defaultdict(set)
        self.source_triples: dict[str, set[Triple]] = defaultdict(set)
        self.documents: dict[str, Document] = {}
        self.source_docs: dict[str, set[str]] = defaultdict(set)
        self.outgoing: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.doc_tokens: dict[str, Counter[str]] = {}
        self.doc_lengths: dict[str, int] = {}
        self.df: Counter[str] = Counter()
        self.total_tokens: int = 0

    def _add_triple(self, triple: Triple, source_id: str) -> None:
        is_new = triple not in self.triple_sources
        self.triple_sources[triple].add(source_id)
        self.source_triples[source_id].add(triple)
        if is_new:
            self.outgoing[triple.subject].add((triple.predicate, triple.obj))

    def _add_document(self, doc: Document) -> None:
        if doc.doc_id in self.documents:
            raise ValueError(f"Duplicate doc_id: {doc.doc_id}")
        tokens = tokenize(doc.text)
        counts = Counter(tokens)
        self.documents[doc.doc_id] = doc
        self.source_docs[doc.source_id].add(doc.doc_id)
        self.doc_tokens[doc.doc_id] = counts
        self.doc_lengths[doc.doc_id] = len(tokens)
        self.total_tokens += len(tokens)
        for term in counts:
            self.df[term] += 1

    # ---------- 1. Heterogeneous ingestion ----------

    def ingest_csv(self, csv_text: str, source_id: str) -> None:
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        for idx, row in enumerate(reader, start=1):
            subj = row["subject"].strip()
            pred = row["predicate"].strip()
            obj = row["object"].strip()
            self._add_triple(Triple(subj, pred, obj), source_id)
            self._add_document(
                Document(
                    doc_id=f"{source_id}:row:{idx}",
                    source_id=source_id,
                    source_format="csv",
                    text=f"{subj} {pred.replace('_', ' ')} {obj}",
                )
            )

    def ingest_json(self, json_text: str, source_id: str) -> None:
        records = json.loads(json_text)
        for idx, rec in enumerate(records, start=1):
            entity = rec["entity"].strip()
            parts = [entity]
            for pred, obj in rec["attributes"].items():
                obj_str = str(obj).strip()
                self._add_triple(Triple(entity, pred.strip(), obj_str), source_id)
                parts.append(f"{pred.replace('_', ' ')} {obj_str}")
            self._add_document(
                Document(
                    doc_id=f"{source_id}:rec:{idx}",
                    source_id=source_id,
                    source_format="json",
                    text=" ".join(parts),
                )
            )

    def ingest_text(self, note_text: str, source_id: str, triples: Iterable[Triple]) -> None:
        for triple in triples:
            self._add_triple(triple, source_id)
        self._add_document(
            Document(
                doc_id=f"{source_id}:doc:1",
                source_id=source_id,
                source_format="text",
                text=note_text.strip(),
            )
        )

    # ---------- 2. Hybrid Retrieval (BM25 + 1-hop KG) ----------

    def _bm25_score(self, query_terms: list[str], doc_id: str) -> float:
        n_docs = len(self.documents)
        if n_docs == 0:
            return 0.0
        avgdl = self.total_tokens / n_docs if n_docs else 1.0
        dl = self.doc_lengths[doc_id]
        counts = self.doc_tokens[doc_id]
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            df = self.df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
            score += idf * ((tf * (self.k1 + 1.0)) / denom)
        return score

    def query(self, question: str, top_k: int = 3) -> dict:
        terms = tokenize(question)
        scored = [
            (self._bm25_score(terms, doc_id), doc_id)
            for doc_id in self.documents
        ]
        scored = [item for item in scored if item[0] > 0.0]
        scored.sort(key=lambda x: (-x[0], x[1]))

        hits = []
        for score, doc_id in scored[:top_k]:
            doc = self.documents[doc_id]
            hits.append(
                {
                    "doc_id": doc_id,
                    "source_id": doc.source_id,
                    "format": doc.source_format,
                    "score": round(score, 4),
                    "text": doc.text,
                }
            )
        q_lower = question.lower()
        graph_facts = []
        for subj in sorted(self.outgoing):
            if subj.lower() in q_lower:
                for pred, obj in sorted(self.outgoing[subj]):
                    sources = sorted(self.triple_sources[Triple(subj, pred, obj)])
                    graph_facts.append(
                        {"subject": subj, "predicate": pred, "object": obj, "sources": sources}
                    )
        return {"hits": hits, "graph_facts": graph_facts}

    # ---------- 3. Exact Selective Source Unlearning ----------

    def unlearn_source(self, source_id: str) -> dict:
        removed_triples = 0
        retained_shared_triples = 0
        for triple in list(self.source_triples.pop(source_id, set())):
            srcs = self.triple_sources.get(triple)
            if not srcs:
                continue
            srcs.discard(source_id)
            if not srcs:
                del self.triple_sources[triple]
                self.outgoing[triple.subject].discard((triple.predicate, triple.obj))
                if not self.outgoing[triple.subject]:
                    del self.outgoing[triple.subject]
                removed_triples += 1
            else:
                retained_shared_triples += 1

        removed_docs = 0
        for doc_id in list(self.source_docs.pop(source_id, set())):
            counts = self.doc_tokens.pop(doc_id)
            self.total_tokens -= self.doc_lengths.pop(doc_id)
            del self.documents[doc_id]
            for term in counts:
                self.df[term] -= 1
                if self.df[term] <= 0:
                    del self.df[term]
            removed_docs += 1

        return {
            "unlearned_source": source_id,
            "removed_docs": removed_docs,
            "removed_unique_triples": removed_triples,
            "retained_shared_triples": retained_shared_triples,
        }

    def snapshot_state(self) -> dict:
        return {
            "triples": {
                (t.subject, t.predicate, t.obj): sorted(srcs)
                for t, srcs in sorted(self.triple_sources.items())
            },
            "docs": sorted(self.documents.keys()),
            "df": dict(sorted(self.df.items())),
            "total_tokens": self.total_tokens,
        }


# ---------- 4. Self-Contained Demo & Unlearning Audit ----------

SAMPLE_CSV = """
subject,predicate,object
Lyon_1,hosts_track,Heterogeneous_Systems
TU_Wien,hosts_track,Knowledge_Driven_Data_Management
Lyon_1,country,France
"""

SAMPLE_JSON = json.dumps(
    [
        {
            "entity": "Private_Vendor_X",
            "attributes": {
                "provides_dataset": "Confidential_Telemetry_99",
                "retention_policy": "delete_on_request",
            },
        },
        {
            "entity": "Lyon_1",
            "attributes": {
                "country": "France",
                "focus": "Data_Engineering_and_AI",
            },
        },
    ]
)

SAMPLE_TEXT = (
    "Private_Vendor_X shared confidential telemetry log token ZQ7781 "
    "linked to Confidential_Telemetry_99 during a temporary pilot."
)
SAMPLE_TEXT_TRIPLES = [
    Triple("Private_Vendor_X", "logged_token", "ZQ7781"),
    Triple("Lyon_1", "collaborates_with", "TU_Wien"),
]


def load_all(engine: ProvenanceKGEngine, skip_source: str | None = None) -> None:
    if skip_source != "src_csv":
        engine.ingest_csv(SAMPLE_CSV, source_id="src_csv")
    if skip_source != "src_json":
        engine.ingest_json(SAMPLE_JSON, source_id="src_json")
    if skip_source != "src_text":
        engine.ingest_text(SAMPLE_TEXT, source_id="src_text", triples=SAMPLE_TEXT_TRIPLES)


def main() -> None:
    engine = ProvenanceKGEngine()
    load_all(engine)

    print("=== BEFORE UNLEARNING src_json ===")
    print("Query 'Confidential_Telemetry_99':", engine.query("Confidential_Telemetry_99"))
    print("Query 'Lyon_1 country':", engine.query("Lyon_1 country")["graph_facts"])

    report = engine.unlearn_source("src_json")
    print("\n=== UNLEARNING REPORT ===")
    print(json.dumps(report, indent=2))

    rebuilt = ProvenanceKGEngine()
    load_all(rebuilt, skip_source="src_json")

    after_json = engine.query("Private_Vendor_X retention_policy")
    after_shared = engine.query("Lyon_1 country")["graph_facts"]
    leak_check = any(hit["source_id"] == "src_json" for hit in after_json["hits"])
    shared_preserved = any(
        f["predicate"] == "country" and f["object"] == "France" and f["sources"] == ["src_csv"]
        for f in after_shared
    )
    exact_match = engine.snapshot_state() == rebuilt.snapshot_state()

    print("\n=== VERIFICATION AUDIT ===")
    print(f"Leakage from src_json in query hits : {leak_check} (expected False)")
    print(f"Shared fact (Lyon_1, country, France) preserved via src_csv: {shared_preserved} (expected True)")
    print(f"Exact state match vs clean rebuild  : {exact_match} (expected True)")

    assert not leak_check, "Unlearning leakage detected!"
    assert shared_preserved, "Shared provenance fact was wrongly deleted!"
    assert exact_match, "Index state diverged from clean rebuild!"
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()

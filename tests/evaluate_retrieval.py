"""Labelled retrieval evaluation. Live local models require explicit paths."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DOCUMENTS = {
    "hospital": "Dr Maren treated the patient at the hospital. The physician wore a green coat.",
    "reef": "A lantern glowed beside the reef. The diver returned to the coral at dusk.",
    "appearance": "Iona had silver hair and bright amber eyes. Her blue jacket was torn.",
    "bank-river": "The bank of the river was covered in reeds. Water flowed past the boat.",
    "bank-money": "The bank approved the loan. The clerk counted money behind the counter.",
    "appearance-copy": "Iona had silver hair and bright amber eyes. Her blue jacket was torn.",
    "neighbor": "The physician walked beside an unrelated red bicycle. A quiet bell rang.",
    "revision": "The revised observatory opened on Tuesday. The old Monday schedule is obsolete.",
}
CASES = [
    ("exact-name", "Dr Maren", ["hospital"]),
    ("exact-phrase", "bright amber eyes", ["appearance", "appearance-copy"]),
    ("synonym", "doctor treating someone", ["hospital"]),
    ("equivalent-description", "person with silvery hair and golden eyes", ["appearance", "appearance-copy"]),
    ("similar-passages", "physician at hospital", ["hospital"]),
    ("ambiguous-term", "river bank reeds", ["bank-river"]),
    ("finance", "bank loan money", ["bank-money"]),
    ("irrelevant-neighbor", "medical treatment", ["hospital"]),
    ("duplicate-evidence", "Iona blue jacket", ["appearance", "appearance-copy"]),
    ("document-revision", "observatory Tuesday", ["revision"]),
    ("missing-evidence", "the spacecraft engine exploded", []),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Pipeline fixture, NOT model quality")
    parser.add_argument("--embedding-model-path")
    parser.add_argument("--reranking-model-path")
    parser.add_argument("--reranker-backend", choices=["cross-encoder", "qwen-reranker"], default="cross-encoder")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not args.synthetic and not args.embedding_model_path:
        parser.error("Select --synthetic or an explicitly authorized local --embedding-model-path")
    from services.retrieval import RetrievalStore, build_index, search
    if args.synthetic:
        themes = ("hospital", "reef", "hair", "river", "money", "Tuesday")
        def encode(model, texts, **kwargs):
            return {"identity": "synthetic-evaluation-v1",
                    "data": [{"index": i, "embedding": [1.] + [float(word.casefold() in text.casefold())
                                                              for word in themes]}
                             for i, text in enumerate(texts)]}
        counter = lambda text: len(text)
        identity = "synthetic-evaluation-v1"
        model = "synthetic"
        def rerank(query, texts):
            words = set(query.casefold().split())
            return sorted(range(len(texts)),
                          key=lambda i: (-len(words & set(texts[i].casefold().split())), i))
        maximum = 4096
    else:
        from services.retrieval.embeddings import EmbeddingEngine
        from services.retrieval.reranking import RerankingEngine
        from services.retrieval.models import ModelProfile
        engine = EmbeddingEngine()
        model = engine.register_local(args.embedding_model_path)
        identity = engine.compatibility_identity(model)
        encode = engine.embed
        counter = lambda text: engine.token_count(model, [text], purpose="document")["counts"][0]
        maximum = engine.token_count(model, [""], purpose="document")["max_tokens"]
        if args.reranking_model_path:
            engine.registry.register("evaluation-reranker", args.reranking_model_path,
                                     profile=ModelProfile("evaluation-reranker", "reranking",
                                                          args.reranker_backend, max_tokens=32768))
            ranker = RerankingEngine(registry=engine.registry)
            def rerank(query, texts):
                return [row["index"] for row in ranker.rerank("evaluation-reranker", query, texts)["results"]]
        else:
            rerank = None
    results = {}
    with tempfile.TemporaryDirectory() as directory:
        store = RetrievalStore(Path(directory, "evaluation.sqlite3"))
        try:
            collection = store.create_collection("evaluation", "public-labelled-fixture")
            for source, text in DOCUMENTS.items():
                store.put_document("evaluation", collection, source, [text])
            build_index(store, "evaluation", collection, encode, model, counter,
                        max_tokens=maximum, model_revision=identity)
            for mode in ("lexical", "semantic", "hybrid", "hybrid_rerank"):
                if mode == "hybrid_rerank" and rerank is None:
                    results[mode] = {"status": "NOT RUN — reranker path required"}
                    continue
                per_case = []
                for category, query, expected in CASES:
                    rows = search(store, "evaluation", collection, query,
                                  mode="hybrid" if mode == "hybrid_rerank" else mode,
                                  embed=encode, model=model, limit=8,
                                  exact_phrase=category == "exact-phrase")
                    if mode == "hybrid_rerank" and rows:
                        rows = [rows[i] for i in rerank(query, [r["text"] for r in rows])]
                    sources = [r["source"] for r in rows[:5]]
                    recall = len(set(sources) & set(expected)) / len(expected) if expected else None
                    reciprocal = next((1 / (i + 1) for i, source in enumerate(sources) if source in expected), 0.)
                    per_case.append({"category": category, "expected": expected, "returned": sources,
                                     "recall_at_5": recall, "reciprocal_rank": reciprocal,
                                     "unsupported_results": bool(sources) if not expected else False})
                positives = [case for case in per_case if case["expected"]]
                results[mode] = {
                    "recall_at_5": sum(c["recall_at_5"] for c in positives) / len(positives),
                    "mrr_at_5": sum(c["reciprocal_rank"] for c in positives) / len(positives),
                    "cases": per_case}
        finally:
            store.close()
    report = {"synthetic": args.synthetic,
              "qualification": "PIPELINE FIXTURE ONLY — NOT REAL MODEL QUALITY" if args.synthetic else "LOCAL CPU MODEL EVALUATION",
              "identity": identity, "results": results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

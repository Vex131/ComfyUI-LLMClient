"""Local reranking with explicit backend compatibility."""
import math
import numbers
import time

from .models import DEFAULT_REGISTRY, cached_model_identity, check_runtime_requirements
from .runtime import SHARED_RUNTIME, check_cancel, run_async, resolve_device


class _QwenReranker:
    """Qwen3's documented causal yes/no scoring, not a classification head."""

    def __init__(self, profile, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            profile.path, padding_side="left", local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            profile.path, local_files_only=True, trust_remote_code=False).to(resolve_device(device)).eval()
        self.max_length = profile.max_tokens
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        if (not isinstance(self.yes, int) or not isinstance(self.no, int) or self.yes == self.no
                or self.yes < 0 or self.no < 0
                or self.yes == self.tokenizer.unk_token_id or self.no == self.tokenizer.unk_token_id):
            raise ValueError("Reranker tokenizer lacks distinct yes/no tokens.")
        self.prefix = self.tokenizer.encode(
            '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
            'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
            '<|im_start|>user\n', add_special_tokens=False)
        self.suffix = self.tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    def prepare(self, pairs):
        texts = ["<Instruct>: Given a web search query, retrieve relevant passages that answer the query"
                 f"\n<Query>: {query}\n<Document>: {doc}" for query, doc in pairs]
        ids = self.tokenizer(texts, padding=False, truncation=False, add_special_tokens=False)["input_ids"]
        return [self.prefix + item + self.suffix for item in ids]

    def score_prepared(self, tokens):
        import torch
        inputs = self.tokenizer.pad({"input_ids": tokens}, padding=True, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits[:, -1, :]
            return torch.softmax(torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1),
                                 dim=1)[:, 1].tolist()


def _load(profile, device):
    check_runtime_requirements(profile)
    if profile.backend == "qwen-reranker":
        return _QwenReranker(profile, device)
    if profile.backend != "cross-encoder":
        raise ValueError("Unsupported reranker backend.")
    from sentence_transformers import CrossEncoder
    return CrossEncoder(profile.path, device=resolve_device(device),
                        local_files_only=True, trust_remote_code=False)


class RerankingEngine:
    def __init__(self, registry=None, runtime=None, backend_factory=None):
        self.registry = registry or DEFAULT_REGISTRY
        self.runtime = runtime or SHARED_RUNTIME
        self.backend_factory = backend_factory or _load

    def preload(self, model, device="CPU"):
        """Load using the normal lease; on-demand residency releases immediately."""
        profile = self.registry.lookup(model, "reranking")
        revision = cached_model_identity(profile.path)
        with self.runtime.lease((profile.id, revision, device, "reranking"), profile, device,
                                self.backend_factory):
            actual = resolve_device(device)
        return {"model": model, "revision": revision, "device": actual,
                "runtime": self.runtime.stats()}

    def rerank(self, model, query, documents, top_n=None, device="CPU", cancel=None):
        started = time.monotonic()
        if not isinstance(query, str) or not query:
            raise ValueError("A nonempty query is required.")
        if not isinstance(documents, (list, tuple)) or not documents or len(documents) > 256 or any(
                not isinstance(doc, str) or not doc for doc in documents):
            raise ValueError("Expected nonempty documents.")
        if len(query.encode("utf-8")) + sum(len(doc.encode("utf-8")) for doc in documents) > 4 * 1024**2:
            raise ValueError("Reranking request exceeds byte limit.")
        if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int)
                                  or not 1 <= top_n <= len(documents)):
            raise ValueError("top_n must be a positive integer.")
        profile = self.registry.lookup(model, "reranking")
        identity = cached_model_identity(profile.path)
        with self.runtime.lease((profile.id, identity, device, "reranking"), profile, device,
                                self.backend_factory, cancel) as backend:
            pairs = [(query, document) for document in documents]
            if profile.backend == "qwen-reranker":
                tokens = backend.prepare(pairs)
            else:
                tokens = backend.tokenizer([p[0] for p in pairs], [p[1] for p in pairs],
                                           truncation=False, add_special_tokens=True)["input_ids"]
            limit = min(profile.max_tokens, int(backend.max_length or profile.max_tokens))
            if len(tokens) != len(pairs) or any(len(item) > limit for item in tokens):
                raise ValueError("Reranking input exceeds model token limit.")
            scores = []
            start = 0
            while start < len(pairs):
                end = start
                longest = 0
                while end < len(pairs) and end - start < 16:
                    longest = max(longest, len(tokens[end]))
                    if end > start and longest * (end - start + 1) > 16384:
                        break
                    end += 1
                check_cancel(cancel)
                batch = (backend.score_prepared(tokens[start:end]) if profile.backend == "qwen-reranker"
                         else backend.predict(pairs[start:end], show_progress_bar=False, batch_size=end - start))
                if not hasattr(batch, "__len__"):
                    batch = [batch]
                if len(batch) != end - start:
                    raise ValueError("Reranking backend returned incomplete output.")
                scores.extend(batch)
                start = end
            results = []
            for i, score in enumerate(scores):
                if isinstance(score, (bool, str, bytes)) or not isinstance(score, numbers.Real):
                    raise ValueError("Reranking backend returned a nonnumeric score.")
                value = float(score)
                if not math.isfinite(value):
                    raise ValueError("Reranking backend returned an invalid score.")
                results.append({"index": i, "relevance_score": value})
            check_cancel(cancel)
            if cached_model_identity(profile.path) != identity:
                raise ValueError("Model changed during inference.")
            del backend
        results.sort(key=lambda result: (-result["relevance_score"], result["index"]))
        return {"model": model, "revision": identity, "results": results[:top_n], "device": resolve_device(device),
                "usage": {"input_tokens": sum(map(len, tokens))},
                "timing": {"seconds": time.monotonic() - started}}

    async def rerank_async(self, model, query, documents, top_n=None, device="CPU", cancel=None):
        return await run_async(self.rerank, model, query, documents, top_n, device, cancel)


RERANKING = RerankingEngine()

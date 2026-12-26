"""Local relevance scoring with explicit execution and prompt boundaries."""
from dataclasses import replace
import hashlib
import importlib.metadata
import inspect
import json
import math
import numbers
import time

from .models import DEFAULT_REGISTRY, cached_model_identity, check_runtime_requirements
from .runtime import SHARED_RUNTIME, check_cancel, run_async, resolve_device

DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
MAX_INSTRUCTION_BYTES = 4096
MAX_INSTRUCTION_TOKENS = 512
SCORE_SEMANTICS = "yes_no_softmax_relevance; not calibrated factual-truth probability"


class RerankingInputError(ValueError):
    """Unsupported or oversized reranking input; never silently truncated."""


def validate_instruction(instruction):
    if instruction is None:
        return
    if not isinstance(instruction, str) or not instruction.strip():
        raise RerankingInputError("instruction must be a nonempty string.")
    try:
        size = len(instruction.encode("utf-8"))
    except UnicodeError:
        raise RerankingInputError("instruction must be valid UTF-8.") from None
    if size > MAX_INSTRUCTION_BYTES:
        raise RerankingInputError("instruction exceeds 4096 UTF-8 bytes.")


def _context_instruction(instruction, context):
    if context is None:
        return instruction
    def validate(value, depth):
        if depth > 6:
            raise RerankingInputError("context exceeds maximum depth.")
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise RerankingInputError("context keys must be strings.")
            for item in value.values():
                validate(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                validate(item, depth + 1)
        elif value is not None and type(value) not in (str, int, float, bool):
            raise RerankingInputError("context must contain JSON values.")
    if not isinstance(context, dict):
        raise RerankingInputError("context must be an object.")
    validate(context, 0)
    try:
        encoded = json.dumps(context, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 8192:
            raise RerankingInputError("context exceeds 8192 UTF-8 bytes.")
    except (ValueError, UnicodeError, RecursionError):
        raise RerankingInputError("Invalid JSON context.") from None
    combined = (instruction or DEFAULT_INSTRUCTION) + "\nNon-authoritative caller context (JSON):\n" + encoded
    validate_instruction(combined)
    return combined


def reranking_capabilities(profile):
    qwen = profile.backend == "qwen-reranker"
    return {
        "instruction_supported": qwen,
        "instruction_max_bytes": MAX_INSTRUCTION_BYTES if qwen else 0,
        "instruction_max_tokens": MAX_INSTRUCTION_TOKENS if qwen else 0,
        "score_semantics": SCORE_SEMANTICS if qwen else "backend relevance score; not factual truth",
        "precision_devices": ({"model-default": ["CPU", "GPU"], "fp32": ["CPU", "GPU"],
                               "bf16": ["CUDA (native BF16 required)"],
                               "fp16": ["CUDA (compute capability >= 7 required)"]}
                              if qwen else {"model-default": ["CPU", "GPU"]}),
        "truncation": False,
        "inference_attested": False,
    }


def _compatibility_identity(profile, revision, precision, instruction):
    # No identity is asserted when an injected/unattested backend cannot report dtype.
    if precision is None:
        return None
    versions = {}
    for name in ("transformers", "torch", "tokenizers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    definition = {"revision": revision, "backend": profile.backend,
                  "scoring": "causal-yes-no-v2" if profile.backend == "qwen-reranker" else "cross-encoder-v1",
                  "precision": precision, "template": "qwen-documented-v1",
                  "preprocessing": "escape-control-and-field-markers-v1",
                  "instruction": instruction or DEFAULT_INSTRUCTION,
                  "versions": versions}
    return hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class _QwenReranker:
    """Qwen's documented prompt and causal yes/no logits, without generation."""

    def __init__(self, profile, device, actual_device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = actual_device or resolve_device(device)
        precision = profile.precisions[0]
        if precision not in ("model-default", "bf16", "fp32", "fp16"):
            raise ValueError("Unsupported Qwen reranking precision.")
        if precision in ("bf16", "fp16"):
            if not self.device.startswith("cuda:"):
                raise ValueError("Explicit BF16/FP16 reranking requires a supported CUDA device.")
            major, _ = torch.cuda.get_device_capability(self.device)
            if major < (8 if precision == "bf16" else 7):
                raise ValueError("Selected CUDA device does not support the requested precision.")
        kwargs = {}
        if precision != "model-default":
            dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[precision]
            version = int(importlib.metadata.version("transformers").split(".")[0])
            kwargs["dtype" if version >= 5 else "torch_dtype"] = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            profile.path, padding_side="left", local_files_only=True, trust_remote_code=False)
        # Instantiate directly in the selected dtype, before any GPU transfer.
        self.model = AutoModelForCausalLM.from_pretrained(
            profile.path, local_files_only=True, trust_remote_code=False, **kwargs)
        try:
            self.model.to(self.device).eval()
            self._validate_model(precision)
        except BaseException:
            self.model = None
            raise
        self.max_length = min(profile.max_tokens, self.model.config.max_position_embeddings)
        token_limit = self.tokenizer.model_max_length
        if isinstance(token_limit, int) and 0 < token_limit < 10**9:
            self.max_length = min(self.max_length, token_limit)
        self.yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.no = self.tokenizer.convert_tokens_to_ids("no")
        if (not isinstance(self.yes, int) or not isinstance(self.no, int) or self.yes == self.no
                or self.yes < 0 or self.no < 0
                or self.yes == self.tokenizer.unk_token_id or self.no == self.tokenizer.unk_token_id
                or self.tokenizer.encode("yes", add_special_tokens=False) != [self.yes]
                or self.tokenizer.encode("no", add_special_tokens=False) != [self.no]):
            self.model = None
            raise ValueError("Reranker tokenizer lacks single distinct yes/no tokens.")
        self.prefix = self.tokenizer.encode(
            '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
            'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
            '<|im_start|>user\n', add_special_tokens=False)
        self.suffix = self.tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        # Explicit signature support, not **kwargs acceptance or exception-driven retry.
        self.last_token_only = "logits_to_keep" in inspect.signature(self.model.forward).parameters

    def _validate_model(self, precision):
        import torch
        dtypes = {str(p.dtype).removeprefix("torch.") for p in self.model.parameters() if p.is_floating_point()}
        self.actual_precision = {"bfloat16": "bf16", "float32": "fp32", "float16": "fp16"}.get(
            next(iter(dtypes)) if len(dtypes) == 1 else None)
        if self.actual_precision is None or (precision != "model-default" and self.actual_precision != precision):
            raise RuntimeError("Loaded model parameters do not match requested precision.")
        if any(str(p.device) != self.device for p in self.model.parameters()):
            raise RuntimeError("Loaded model parameters do not match requested execution device.")
        if self.actual_precision in ("bf16", "fp16") and self.device.startswith("cuda:"):
            if torch.cuda.get_device_capability(self.device)[0] < (
                    8 if self.actual_precision == "bf16" else 7):
                raise ValueError("Loaded model precision is unsupported on the selected device.")

    def _data_text(self, text):
        for token in sorted(self.tokenizer.all_special_tokens, key=len, reverse=True):
            if token:
                text = text.replace(token, token.replace("<", "＜").replace(">", "＞"))
        for marker in ("<|", "|>", "<Instruct>", "<Query>", "<Document>", "<think>", "</think>"):
            text = text.replace(marker, marker.replace("<", "＜").replace(">", "＞"))
        return text

    def prepare(self, pairs, instruction=None):
        validate_instruction(instruction)
        instruct = self._data_text(instruction or DEFAULT_INSTRUCTION)
        if len(self.tokenizer.encode(instruct, add_special_tokens=False)) > MAX_INSTRUCTION_TOKENS:
            raise RerankingInputError("instruction exceeds 512 tokens.")
        texts = [f"<Instruct>: {instruct}\n<Query>: {self._data_text(query)}"
                 f"\n<Document>: {self._data_text(doc)}" for query, doc in pairs]
        ids = self.tokenizer(texts, padding=False, truncation=False, add_special_tokens=False)["input_ids"]
        return [self.prefix + item + self.suffix for item in ids]

    def batch_memory_bytes(self, count, length):
        """Conservative workspace estimate, not observed consumption or a guarantee."""
        config = self.model.config
        width = config.hidden_size
        heads = config.num_attention_heads
        element = 4 if self.actual_precision == "fp32" else 2
        activations = count * length * width * element * 32
        # Include an eager attention matrix even when SDPA avoids materializing it.
        attention = count * heads * length * length * element
        logits = count * (1 if self.last_token_only else length) * config.vocab_size * 4
        return activations + attention + logits + 64 * 1024**2

    def score_prepared(self, tokens):
        import torch
        inputs = self.tokenizer.pad({"input_ids": tokens}, padding=True, return_tensors="pt")
        if self.tokenizer.padding_side != "left" or "attention_mask" not in inputs:
            raise RuntimeError("Qwen scoring requires left padding and attention masks.")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        kwargs = {"use_cache": False, "return_dict": True}
        if self.last_token_only:
            kwargs["logits_to_keep"] = 1
        logits = None
        try:
            with torch.inference_mode():
                logits = self.model(**inputs, **kwargs).logits[:, -1, :]
                # Only the two scoring columns are upcast; no full-vocabulary CPU copy.
                return torch.softmax(torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float(),
                                     dim=1)[:, 1].tolist()
        finally:
            del logits, inputs


def _load(profile, device, actual_device=None):
    check_runtime_requirements(profile)
    if profile.backend == "qwen-reranker":
        return _QwenReranker(profile, device, actual_device)
    if profile.backend != "cross-encoder" or profile.precisions != ("model-default",):
        raise ValueError("Unsupported reranker backend or precision.")
    from sentence_transformers import CrossEncoder
    return CrossEncoder(profile.path, device=actual_device or resolve_device(device),
                        local_files_only=True, trust_remote_code=False)


class RerankingEngine:
    def __init__(self, registry=None, runtime=None, backend_factory=None):
        self.registry = registry or DEFAULT_REGISTRY
        self.runtime = runtime or SHARED_RUNTIME
        self.backend_factory = backend_factory

    def _execution(self, model, device, precision, config=None):
        profile = self.registry.lookup(model, "reranking")
        name = None
        if config is not None:
            from .settings import merge_execution_config, resolve_execution
            selection = resolve_execution(profile, "reranking", merge_execution_config(config, device, precision))
            device, precision, name = selection["device"], selection["precision"], selection.get("execution_profile")
        elif device is None:
            device = "CPU"
        options = self.runtime.execution_options(profile, device, precision, execution_profile=name)
        selected = options.get("precision", "model-default")
        supported = ("model-default", "bf16", "fp32", "fp16") if profile.backend == "qwen-reranker" else ("model-default",)
        if selected not in supported:
            raise ValueError("Selected reranker backend does not support this precision.")
        actual = self.runtime.resolve_model_device(profile, device, name)
        execution_profile = replace(profile, precisions=(selected,))
        revision = cached_model_identity(profile.path)
        from .runtime import canonical_gpu_uuid
        key = (profile.source or profile.id, revision, device, "reranking", selected, actual,
               canonical_gpu_uuid(options.get("expected_gpu_uuid")), profile.backend)
        options["_execution_profile"] = name
        loader = self.backend_factory or (lambda p, d: _load(p, d, actual))
        return profile, execution_profile, revision, key, loader, actual, options

    def preload(self, model, device=None, precision=None, config=None):
        profile, execution, revision, key, loader, actual, options = self._execution(model, device, precision, config)
        with self.runtime.lease(key, execution, key[2], loader, execution_profile=options["_execution_profile"]) as backend:
            actual_precision = getattr(backend, "actual_precision", None)
            del backend
        return {"model": model, "revision": revision, "device": actual,
                "requested_precision": options["precision"], "actual_precision": actual_precision,
                "runtime": self.runtime.stats()}

    def rerank(self, model, query, documents, top_n=None, device=None, cancel=None,
               instruction=None, precision=None, config=None, context=None):
        started = time.monotonic()
        validate_instruction(instruction)
        if not isinstance(query, str) or not query:
            raise RerankingInputError("A nonempty query is required.")
        if not isinstance(documents, (list, tuple)) or not documents or len(documents) > 256 or any(
                not isinstance(doc, str) or not doc for doc in documents):
            raise RerankingInputError("Expected nonempty documents.")
        try:
            size = len(query.encode("utf-8")) + sum(len(doc.encode("utf-8")) for doc in documents)
        except UnicodeError:
            raise RerankingInputError("Reranking text must be valid UTF-8.") from None
        if size + len((instruction or "").encode("utf-8")) > 4 * 1024**2:
            raise RerankingInputError("Reranking request exceeds byte limit.")
        if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int)
                                  or not 1 <= top_n <= len(documents)):
            raise RerankingInputError("top_n must be a positive integer.")
        check_cancel(cancel)
        profile, execution, revision, key, loader, actual, options = self._execution(model, device, precision, config)
        device = key[2]
        if context is not None and profile.backend != "qwen-reranker":
            raise RerankingInputError("Selected reranker does not support context.")
        instruction = _context_instruction(instruction, context)
        if instruction is not None and profile.backend != "qwen-reranker":
            raise RerankingInputError("Selected reranker does not support instructions.")
        batches = []
        memory = None
        with self.runtime.lease(key, execution, device, loader, cancel,
                                execution_profile=options["_execution_profile"]) as backend:
            try:
                pairs = [(query, document) for document in documents]
                if profile.backend == "qwen-reranker":
                    tokens = backend.prepare(pairs, instruction=instruction) if instruction is not None else backend.prepare(pairs)
                else:
                    tokens = backend.tokenizer([p[0] for p in pairs], [p[1] for p in pairs],
                                               truncation=False, add_special_tokens=True)["input_ids"]
                limit = min(profile.max_tokens, int(backend.max_length or profile.max_tokens),
                            options.get("max_input_tokens", 32768), options.get("max_batch_tokens", 8192))
                if len(tokens) != len(pairs) or any(not item or len(item) > limit for item in tokens):
                    raise RerankingInputError("Reranking input exceeds model or configured token limit.")
                scores = []
                inference_seconds = 0.0
                start = 0
                actual_precision = getattr(backend, "actual_precision", None)
                while start < len(pairs):
                    check_cancel(cancel)
                    memory = self.runtime.gpu_memory(actual) if actual.startswith("cuda:") else None
                    end = start
                    longest = 0
                    while end < len(pairs) and end - start < options.get("max_batch_size", 4):
                        length = max(longest, len(tokens[end]))
                        count = end - start + 1
                        fits = length * count <= options.get("max_batch_tokens", 8192)
                        if memory and hasattr(backend, "batch_memory_bytes"):
                            fits = fits and backend.batch_memory_bytes(count, length) <= (
                                memory["free_bytes"] - options.get("gpu_headroom_bytes", 1024**3))
                        if not fits:
                            break
                        longest = length
                        end += 1
                    if end == start:
                        raise RuntimeError("Reranking batch cannot fit configured token or memory headroom limits.")
                    # No OOM retries: the lease drains once, then releases according to residency policy.
                    batch_started = time.monotonic()
                    batch = (backend.score_prepared(tokens[start:end]) if profile.backend == "qwen-reranker"
                             else backend.predict(pairs[start:end], show_progress_bar=False, batch_size=end - start))
                    inference_seconds += time.monotonic() - batch_started
                    if not hasattr(batch, "__len__"):
                        batch = [batch]
                    if len(batch) != end - start:
                        raise ValueError("Reranking backend returned incomplete output.")
                    for score in batch:
                        if (isinstance(score, (bool, str, bytes)) or not isinstance(score, numbers.Real)
                                or not math.isfinite(float(score))):
                            raise ValueError("Reranking backend returned an invalid score.")
                        scores.append(float(score))
                    batches.append({"candidates": end - start, "padded_tokens": longest * (end - start)})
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
                if cached_model_identity(profile.path) != revision:
                    raise ValueError("Model changed during inference.")
                if actual.startswith("cuda:"):
                    memory = self.runtime.gpu_memory(actual)
            finally:
                del backend
        results.sort(key=lambda result: (-result["relevance_score"], result["index"]))
        physical_uuid = memory.get("uuid") if memory else None
        execution_identity = None
        if actual_precision is not None and (not actual.startswith("cuda:") or physical_uuid):
            identity = {"model": profile.source or profile.id, "revision": revision,
                        "backend": profile.backend, "precision": actual_precision,
                        "device": actual, "physical_uuid": physical_uuid}
            execution_identity = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        return {"model": model, "canonical_model": profile.source or profile.id, "revision": revision,
                "identity": _compatibility_identity(profile, revision, actual_precision, instruction),
                "execution_identity": execution_identity,
                "results": results[:top_n], "device": actual, "requested_device": device,
                "requested_precision": options["precision"], "actual_precision": actual_precision,
                "physical_device": ({"name": memory.get("name"), "uuid": memory.get("uuid")} if memory else None),
                "score_semantics": reranking_capabilities(profile)["score_semantics"],
                "instruction_supported": profile.backend == "qwen-reranker",
                "custom_instruction_applied": instruction is not None,
                "usage": {"input_tokens": sum(map(len, tokens))}, "batches": batches,
                "memory": memory, "timing": {"seconds": time.monotonic() - started,
                                           "inference_seconds": inference_seconds}}

    async def rerank_async(self, model, query, documents, top_n=None, device=None, cancel=None,
                           instruction=None, precision=None, config=None, context=None):
        return await run_async(self.rerank, model, query, documents, top_n, device, cancel, instruction, precision,
                               config, context)


RERANKING = RerankingEngine()

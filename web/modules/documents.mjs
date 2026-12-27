import { hookNode, originalConfiguration } from "../shared/lifecycle.mjs";
import { captureVisibility, setVisible } from "../shared/visibility.mjs";

const uploadExtensions = "pdf,docx,txt,md,json,csv,tsv,xml,html,yaml,yml,log,png,jpg,jpeg,webp,bmp,mp4,mkv,webm,mov,avi,wav".split(",");
const supportedUpload = new RegExp(`\\.(${uploadExtensions.join("|")})$`, "i");
const downloadLabel = "Download selected embedding model";

// Parse only the published monolithic order. A button label may be skipped
// between fields, but never guessed away when it could be a legitimate string.
function legacyMonolith(values) {
    if (!Array.isArray(values) || values.length > 100 || !values.includes(downloadLabel)) return null;
    const str = value => typeof value === "string";
    const num = value => typeof value === "number" && Number.isFinite(value);
    const choice = (...options) => value => options.includes(value);
    const field = (name, accept, children = () => []) => ({ name, accept, children });
    const text = name => field(name, str), number = name => field(name, num);
    const storage = field("persistence.storage", choice("default", "approved", "custom"), value =>
        value === "approved" ? [text("persistence.storage.location")] :
            value === "custom" ? [text("persistence.storage.path")] : []);
    const verificationFields = () => [text("verification.verification_instruction"),
        number("verification.verification_candidates"),
        field("verification.evidence_selection", choice("broad", "support_or_contradict", "support_only", "classify_only")),
        field("verification.evidence_policy", choice("classification", "strict"))];
    const fields = [
        field("embedding_model", str, value => value === "Local path / local model"
            ? [text("embedding_model.embedding_model_path")] : []),
        number("top_k"), field("device", choice("CPU", "GPU")),
        field("embedding_config", choice("model-default", "custom"), value =>
            value === "custom" ? [text("embedding_config.execution_profile")] : []),
        field("retrieval", choice("semantic", "lexical", "hybrid", "hybrid_rerank"), value =>
            value === "hybrid_rerank" ? [text("retrieval.reranking_model"),
                field("retrieval.reranking_precision", choice("model-default", "bf16", "fp32", "fp16")),
                text("retrieval.reranking_instruction"),
                field("retrieval.reranking_device", choice("inherit", "model-default", "CPU", "GPU")),
                text("retrieval.reranking_execution_profile")] : []),
        field("persistence", choice("ephemeral", "automatic", "collection"), value =>
            value === "collection" ? [text("persistence.collection_name"), storage] :
                value === "automatic" ? [storage] : []),
        ...["chunk_size", "chunk_overlap", "candidate_count", "context_bytes", "neighbor_count", "context_tokens"].map(number),
        field("exact_phrase", value => typeof value === "boolean"),
        field("cosine_filter", choice("disabled", "enabled"), value =>
            value === "enabled" ? [number("cosine_filter.relevance_threshold")] : []),
        field("verification", choice("disabled", "profile", "native"), value =>
            value === "profile" ? [text("verification.profile"), ...verificationFields()] :
                value === "native" ? [text("verification.resource_profile"), ...verificationFields()] : []),
        text("visual_model"), text("audio_model"),
        ...["media_limit", "lexical_candidates", "semantic_candidates", "rerank_candidates"].map(number),
    ];
    const results = [];
    function parse(index, pending, result, skipped) {
        if (results.length > 1) return;
        if (index === values.length) {
            if (skipped && Object.hasOwn(result, "device")) results.push(result);
            return;
        }
        if (values[index] === downloadLabel) parse(index + 1, pending, result, true);
        if (!pending.length) return;
        const [current, ...rest] = pending, value = values[index];
        if (current.accept(value)) parse(index + 1, [...current.children(value), ...rest],
            { ...result, [current.name]: value }, skipped);
    }
    parse(0, fields, {}, false);
    return results.length === 1 ? results[0] : null;
}

export function register(context) {
    const registerFeature = context.registerFeature || (extension => context.app.registerExtension(extension));
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
registerFeature({
    name: "LLMClient.LoadDocuments",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMLoadDocuments") return;
        const input = document.createElement("input");
        input.type = "file";
        input.multiple = true;
        input.accept = uploadExtensions.map(extension => `.${extension}`).join(",");
        const folderInput = document.createElement("input");
        folderInput.type = "file";
        folderInput.multiple = true;
        folderInput.setAttribute("webkitdirectory", "");
        const upload = async (picker) => {
            try {
                const selected = Array.from(picker.files || []);
                if (!selected.length) return;
                const files = selected.filter(file => supportedUpload.test(file.name));
                const excluded = selected.length - files.length;
                if (!files.length) {
                    alert("No supported readable files were selected.");
                    return;
                }
                if (excluded) {
                    alert(picker === folderInput
                        ? `Skipped ${excluded} unsupported file(s) in the folder.`
                        : `${excluded} selected file(s) have unsupported extensions and were skipped.`);
                }
                if (files.length > 500 || files.some((file) => file.size > 20 * 1024 * 1024)) {
                    alert("Choose at most 500 files, each no larger than 20 MB.");
                    return;
                }
                if (files.reduce((total, file) => total + file.size, 0) > 100 * 1024 * 1024) {
                    alert("Choose files totaling no more than 100 MB.");
                    return;
                }
                const id = Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16)).join("-");
                const folder = `llm_documents/${id}`;
                for (const file of files) {
                    const relative = file.webkitRelativePath || file.name;
                    const segments = relative.split("/");
                    if (segments.some(part => !part || part === "." || part === ".." || part.includes("\\"))) {
                        throw new Error("Invalid folder entry.");
                    }
                    const filename = segments.pop();
                    const form = new FormData();
                    form.append("image", file, filename);
                    form.append("type", "input");
                    form.append("subfolder", [folder, ...segments].join("/"));
                    const response = await api.fetchApi("/upload/image", { method: "POST", body: form });
                    if (!response.ok) throw new Error("HTTP " + response.status);
                }
                const widget = getWidget(node, "file_path");
                if (!widget) throw new Error("File path input not found.");
                widget.value = `input:${folder}`;
                widget.callback?.(widget.value);
                node.setDirtyCanvas(true, true);
            } catch (error) {
                alert("File upload failed. Check the selected files and try again.");
            } finally {
                picker.value = "";
            }
        };
        input.onchange = () => upload(input);
        folderInput.onchange = () => upload(folderInput);
        for (const button of [
            node.addWidget("button", "upload_document", "Choose file to upload", () => input.click()),
            node.addWidget("button", "upload_folder", "Choose folder to upload", () => folderInput.click()),
        ]) {
            button.tooltip = button.name === "upload_document"
                ? "Choose supported files to upload to the ComfyUI server and set the document path. Up to 500 files, 20 MB each."
                : "Choose a folder of supported files to upload to the ComfyUI server and set the document path. Up to 500 files, 20 MB each.";
            button.serialize = false;
            (button.options ||= {}).serialize = false;
        }
    },
});

registerFeature({
    name: "LLMClient.RagConfig",
    nodeCreated(node) {
        if (!["LLMRagConfig", "LLMRagConfigV2", "LLMRagConfigV3", "LLMDocumentRagConfig",
            "LLMVisualRagConfig", "LLMAudioRagConfigV2"].includes(node.comfyClass) || node._llmRagInstalled) return;
        node._llmRagInstalled = true;
        const persistentWidgets = () => (node.widgets || []).filter(
            widget => widget.name && widget.serialize !== false && widget.options?.serialize !== false);
        const defaults = Object.fromEntries(persistentWidgets().map(widget => [widget.name, widget.value]));
        hookNode(node, "onConfigure", { after(info) {
            const saved = originalConfiguration(node, info) || {};
            const values = saved.widgets_values;
            const named = saved.widgets_values_named;
            // Before retrieval controls existed, the only values were model,
            // top_k, device and a mistakenly persisted download-button label.
            // Native positional assignment puts that label into new selectors.
            const legacy = Array.isArray(values) && (
                (values.length === 3 || values.length === 4) &&
                typeof values[1] === "number" && ["CPU", "GPU"].includes(values[2]) ||
                (values.length === 4 || values.length === 5) &&
                values[0] === "Local path / local model" &&
                typeof values[2] === "number" && ["CPU", "GPU"].includes(values[3]));
            const hasNamed = named && typeof named === "object" && !Array.isArray(named);
            const parsed = !legacy && node.comfyClass === "LLMRagConfig" ? legacyMonolith(values) : null;
            const restored = legacy || parsed ? { ...defaults, ...(parsed || {}) } : {};
            if (legacy) {
                const offset = values[0] === "Local path / local model" ? 1 : 0;
                restored.embedding_model = values[0];
                if (offset) restored["embedding_model.embedding_model_path"] = values[1];
                restored.top_k = values[1 + offset];
                restored.device = values[2 + offset];
            }
            if (hasNamed) {
                for (const [name, value] of Object.entries(named)) {
                    if (name !== "download_embedding") restored[name] = value;
                }
            }
            // Selecting a DynamicCombo recreates its children. Resolve widgets
            // by name at each step, not through references captured at creation.
            const selectors = ["embedding_model", "embedding_config", "retrieval",
                "persistence", "persistence.storage", "cosine_filter", "verification"];
            for (const name of [...selectors, ...Object.keys(restored).filter(name => !selectors.includes(name))]) {
                if (!Object.hasOwn(restored, name)) continue;
                const widget = getWidget(node, name);
                if (!widget) continue;
                widget.value = restored[name];
                if (selectors.includes(name)) widget.callback?.(widget.value);
            }
            // Never submit a native positional coercion to NaN. Retain the
            // original array for manual recovery when its layout is ambiguous.
            let invalid = false;
            const numericDefaults = { "cosine_filter.relevance_threshold": 0,
                "verification.verification_candidates": 16, ...defaults };
            for (const [name, fallback] of Object.entries(numericDefaults)) {
                if (typeof fallback !== "number" || !Number.isFinite(fallback)) continue;
                const widget = getWidget(node, name);
                if (widget && (typeof widget.value !== "number" || !Number.isFinite(widget.value))) {
                    widget.value = fallback;
                    invalid = true;
                }
            }
            const ambiguous = node.comfyClass === "LLMRagConfig" && Array.isArray(values)
                && values.includes(downloadLabel) && !legacy && !parsed && !hasNamed;
            if (invalid || ambiguous) {
                if (Array.isArray(values)) (node.properties ||= {}).llm_rag_unresolved_widgets_values = values.slice();
                if (!getWidget(node, "rag_recovery_warning")) {
                    const warning = node.addWidget("button", "rag_recovery_warning",
                        "RAG settings need review (original values retained)", () => {
                            alert("This workflow contains ambiguous or invalid RAG widget values. Review the settings before running. The original array is retained in node properties as llm_rag_unresolved_widgets_values.");
                        });
                    warning.serialize = false;
                    (warning.options ||= {}).serialize = false;
                }
                console.warn("LLM RAG: review incompatible saved settings; original values are retained in node properties for recovery.");
            }
        } });
        hookNode(node, "onSerialize", { after(info) {
            if (info) info.widgets_values_named = Object.fromEntries(
                persistentWidgets().map(widget => [widget.name, widget.value]));
        } });
        if (["LLMRagConfig", "LLMRagConfigV2", "LLMRagConfigV3"].includes(node.comfyClass)) {
            const legacy = new Set(["embedding_model", "device", "embedding_config", "chunk_size", "chunk_overlap",
                "visual_model", "audio_model", "media_limit", "download_embedding", "candidate_count", "neighbor_count",
                "context_tokens", "exact_phrase", "cosine_filter", "lexical_candidates", "semantic_candidates",
                "rerank_candidates"]);
            if (node.comfyClass !== "LLMRagConfig") legacy.add("context_bytes");
            const fields = new Map();
            const isLegacy = name => legacy.has(name) || [...legacy].some(parent => name.startsWith(parent + "."));
            const modular = name => {
                const root = name.split(".")[0];
                const connected = socket => node.inputs?.some(input => input.name === socket && input.link != null);
                if (root === "visual_model") return connected("image_rag") || connected("video_rag");
                const socket = root === "audio_model" ? "audio_rag"
                    : ["embedding_model", "device", "embedding_config", "chunk_size", "chunk_overlap", "download_embedding"].includes(root)
                        ? "document_rag" : null;
                return socket && connected(socket);
            };
            const refresh = () => {
                for (const widget of node.widgets || []) {
                    if (!widget.name || !isLegacy(widget.name)) continue;
                    if (!fields.has(widget)) fields.set(widget, captureVisibility(widget));
                    const root = widget.name.split(".")[0];
                    const retrieval = getWidget(node, "retrieval")?.value;
                    const connectedRetrieval = node.inputs?.some(input => input.name === "retrieval" && input.link != null);
                    const applicable = connectedRetrieval || (root === "rerank_candidates"
                        ? retrieval === "hybrid_rerank"
                        : !["cosine_filter", "semantic_candidates"].includes(root) || retrieval !== "lexical");
                    const selected = getWidget(node, "embedding_model")?.value;
                    const downloadApplicable = root !== "download_embedding" || typeof selected === "string" &&
                        !!selected && selected !== "Local path / local model" &&
                        !selected.startsWith("Installed: ") && !selected.endsWith(" | Downloaded");
                    setVisible(fields.get(widget), !!node.properties?.llm_rag_advanced &&
                        !modular(widget.name) && applicable && downloadApplicable);
                }
                const height = node.computeSize?.()?.[1];
                if (node.setSize && Number.isFinite(height) && node.size &&
                    Math.abs(height - node.size[1]) > 0.5) {
                    node.setSize([node.size[0], height]);
                }
                node.setDirtyCanvas?.(true, true);
            };
            node.properties ||= {};
            const toggle = node.addWidget("toggle", "rag_advanced", !!node.properties.llm_rag_advanced, value => {
                node.properties.llm_rag_advanced = !!value;
                refresh();
            });
            toggle.serialize = false;
            (toggle.options ||= {}).serialize = false;
            toggle.tooltip = node.comfyClass !== "LLMRagConfig"
                ? "Show shared retrieval budgets and limits."
                : "Show legacy compatibility settings. Connected modality configurations override their corresponding legacy settings.";
            for (const name of ["embedding_model", "embedding_config", "cosine_filter", "retrieval"]) {
                const widget = getWidget(node, name);
                if (!widget) continue;
                const callback = widget.callback;
                widget.callback = function (...args) {
                    const result = callback?.apply(this, args);
                    refresh();
                    return result;
                };
            }
            hookNode(node, "onConfigure", { after() {
                toggle.value = !!node.properties?.llm_rag_advanced;
                refresh();
            } });
            hookNode(node, "onConnectionsChange", { after: refresh });
            // The download button is created below; refresh again afterwards.
            node._llmRefreshRagCompatibility = refresh;
        }
        if (["LLMVisualRagConfig", "LLMAudioRagConfigV2"].includes(node.comfyClass)) {
            node.properties ||= {};
            const fields = new Map();
            const refresh = () => {
                for (const widget of node.widgets || []) {
                    if (widget.name !== "execution_profile") continue;
                    if (!fields.has(widget)) fields.set(widget, captureVisibility(widget));
                    setVisible(fields.get(widget), !!node.properties.llm_rag_advanced);
                }
                const height = node.computeSize?.()?.[1];
                if (node.setSize && node.size && Number.isFinite(height) && Math.abs(height - node.size[1]) > 0.5)
                    node.setSize([node.size[0], height]);
                node.setDirtyCanvas?.(true, true);
            };
            const toggle = node.addWidget("toggle", "rag_advanced", !!node.properties.llm_rag_advanced, value => {
                node.properties.llm_rag_advanced = !!value;
                refresh();
            });
            toggle.serialize = false;
            (toggle.options ||= {}).serialize = false;
            toggle.tooltip = "Show advanced execution settings.";
            hookNode(node, "onConfigure", { after() {
                toggle.value = !!node.properties?.llm_rag_advanced;
                refresh();
            } });
            node._llmRefreshModalityAdvanced = refresh;
            refresh();
            setTimeout(refresh, 0);
        }
        const modality = node.comfyClass === "LLMVisualRagConfig" ? "visual"
            : node.comfyClass === "LLMAudioRagConfigV2" ? "audio" : "document";
        const restoreSelection = async () => {
            const widget = getWidget(node, "embedding_model");
            if (!widget || typeof widget.value !== "string") return false;
            const selected = widget.value;
            try {
                const response = await api.fetchApi(modality === "document" ? "/llmclient/embedding-models"
                    : `/llmclient/embedding-models?modality=${modality}`);
                if (!response.ok) return false;
                const data = await response.json();
                const aliases = modality === "document" ? data.aliases : data.status_aliases;
                if (modality !== "document" && aliases) {
                    const status = aliases[selected];
                    widget._llmInstalled = typeof status === "string" && status.endsWith(" | Downloaded");
                    widget.label = widget._llmInstalled ? "embedding_model · Downloaded" : "embedding_model";
                    const stable = status?.replace(/ \| Downloaded$/, "");
                    if (stable && stable !== selected && widget.value === selected) {
                        widget.value = stable;
                        widget.callback?.(stable);
                    }
                    node._llmRefreshDownload?.();
                    node.setDirtyCanvas?.(true, true);
                    return true;
                }
                if (Array.isArray(widget.options?.values) && aliases) {
                    widget.options.values = [...new Set(widget.options.values.map(value =>
                        typeof value === "string" ? aliases[value] || value : value))];
                }
                const current = aliases?.[selected];
                if (current && current !== selected && widget.value === selected) {
                    widget.value = current;
                    widget.callback?.(current);
                    node.setDirtyCanvas(true, true);
                }
                node._llmRefreshDownload?.();
                return !!aliases;
            } catch (error) {
                console.warn("Unable to refresh embedding model selection:", error);
                return false;
            }
        };
        const previousConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = previousConfigure?.apply(this, args);
            setTimeout(restoreSelection, 0);
            return result;
        };
        setTimeout(restoreSelection, 0);
        if (!getWidget(node, "embedding_model")) {
            node._llmRefreshRagCompatibility?.();
            setTimeout(() => node._llmRefreshRagCompatibility?.(), 0);
            return;
        }
        const modelFolder = modality === "document" ? "llm_embeddings" : "llm_media";
        let downloading = false;
        const button = node.addWidget("button", "download_embedding", downloadLabel, async () => {
            if (downloading) return;
            const value = getWidget(node, "embedding_model")?.value;
            const model = typeof value === "string" ? value : value?.embedding_model;
            if (!model || model === "Local path / local model" || model.startsWith("Installed: ") ||
                model.endsWith(" | Downloaded") || getWidget(node, "embedding_model")?._llmInstalled) {
                alert("Select a downloadable embedding model preset first.");
                return;
            }
            if (!confirm(`Download ${model} to ComfyUI's models/${modelFolder} folder?`)) return;
            downloading = true;
            const downloadId = Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16)).join("-");
            const onProgress = event => {
                const data = event.detail;
                if (data?.download_id !== downloadId) return;
                const mb = (data.downloaded / 1000000).toFixed(1);
                const total = data.total ? ` / ${(data.total / 1000000).toFixed(1)} MB` : " MB";
                setButtonLabel(button, `Downloading: ${mb}${total}`);
                node.setDirtyCanvas(true, true);
            };
            api.addEventListener("llmclient-download-progress", onProgress);
            setButtonLabel(button, "Starting download...");
            node.setDirtyCanvas(true, true);
            try {
                const response = await api.fetchApi("/llmclient/embedding-models/download", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ model, client_id: api.clientId, download_id: downloadId,
                        ...(modality === "document" ? {} : { modality }) }),
                });
                const result = await response.json();
                if (!response.ok) throw new Error(result.error || "HTTP " + response.status);
                const refreshed = await restoreSelection();
                alert("Embedding model downloaded to " + result.path +
                    (refreshed ? "." : ". Model status could not be refreshed; refresh the browser."));
            } catch (error) {
                alert("Embedding model download failed: " + error.message);
            } finally {
                downloading = false;
                api.removeEventListener("llmclient-download-progress", onProgress);
                setButtonLabel(button, downloadLabel);
                node.setDirtyCanvas(true, true);
            }
        });
        button.serialize = false;
        (button.options ||= {}).serialize = false;
        button.tooltip = `Download the selected preset embedding model to the ComfyUI server's models/${modelFolder} folder.`;
        const buttonVisibility = captureVisibility(button);
        const refreshDownload = () => {
            const value = getWidget(node, "embedding_model")?.value;
            const selected = typeof value === "string" ? value : value?.embedding_model;
            const downloadable = typeof selected === "string" && !!selected &&
                selected !== "Local path / local model" && !selected.startsWith("Installed: ") &&
                !selected.endsWith(" | Downloaded") && !getWidget(node, "embedding_model")?._llmInstalled &&
                !selected.includes("unavailable (no safetensors)");
            const legacyVisible = !node._llmRefreshRagCompatibility ||
                (!!node.properties?.llm_rag_advanced &&
                 !node.inputs?.some(input => input.name === "document_rag" && input.link != null));
            setVisible(buttonVisibility, downloadable && legacyVisible);
            const height = node.computeSize?.()?.[1];
            if (node.setSize && node.size && Number.isFinite(height) && Math.abs(height - node.size[1]) > 0.5)
                node.setSize([node.size[0], height]);
            node.setDirtyCanvas?.(true, true);
        };
        node._llmRefreshDownload = refreshDownload;
        const modelWidget = getWidget(node, "embedding_model");
        const modelCallback = modelWidget.callback;
        modelWidget.callback = function (...args) {
            const result = modelCallback?.apply(this, args);
            modelWidget._llmInstalled = false;
            if (modality !== "document") {
                modelWidget.label = "embedding_model";
                setTimeout(restoreSelection, 0);
            }
            refreshDownload();
            return result;
        };
        hookNode(node, "onConfigure", { after: refreshDownload });
        hookNode(node, "onConnectionsChange", { after: refreshDownload });
        const advancedToggle = getWidget(node, "rag_advanced");
        if (advancedToggle && node._llmRefreshRagCompatibility) {
            const callback = advancedToggle.callback;
            advancedToggle.callback = function (...args) {
                const result = callback?.apply(this, args);
                refreshDownload();
                return result;
            };
        }
        node._llmRefreshRagCompatibility?.();
        refreshDownload();
        // Native construction may assign its initial height after nodeCreated.
        setTimeout(() => { node._llmRefreshRagCompatibility?.(); refreshDownload(); }, 0);
    },
});

}

import { hookNode, originalConfiguration } from "../shared/lifecycle.mjs";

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
        input.accept = ".pdf,.docx,.txt,.md,.json,.csv,.tsv,.xml,.html,.yaml,.yml,.log";
        const folderInput = document.createElement("input");
        folderInput.type = "file";
        folderInput.multiple = true;
        folderInput.setAttribute("webkitdirectory", "");
        const upload = async (picker) => {
            const supported = /\.(pdf|docx|txt|md|json|csv|tsv|xml|html|yaml|yml|log)$/i;
            try {
                const selected = Array.from(picker.files || []);
                if (!selected.length) return;
                const files = selected.filter(file => supported.test(file.name));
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
        if (node.comfyClass !== "LLMRagConfig") return;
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
            if (!legacy && (!named || typeof named !== "object" || Array.isArray(named))) return;
            const restored = { ...defaults };
            if (legacy) {
                const offset = values[0] === "Local path / local model" ? 1 : 0;
                restored.embedding_model = values[0];
                if (offset) restored["embedding_model.embedding_model_path"] = values[1];
                restored.top_k = values[1 + offset];
                restored.device = values[2 + offset];
            }
            Object.assign(restored, named);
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
        } });
        hookNode(node, "onSerialize", { after(info) {
            if (info) info.widgets_values_named = Object.fromEntries(
                persistentWidgets().map(widget => [widget.name, widget.value]));
        } });
        const restoreSelection = async () => {
            const widget = getWidget(node, "embedding_model");
            if (!widget || typeof widget.value !== "string") return;
            const selected = widget.value;
            try {
                const response = await api.fetchApi("/llmclient/embedding-models");
                if (!response.ok) return;
                const data = await response.json();
                const current = data.aliases?.[selected];
                if (current && current !== selected && widget.value === selected) {
                    widget.value = current;
                    widget.callback?.(current);
                    node.setDirtyCanvas(true, true);
                }
            } catch (error) {
                console.warn("Unable to refresh embedding model selection:", error);
            }
        };
        const previousConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = previousConfigure?.apply(this, args);
            setTimeout(restoreSelection, 0);
            return result;
        };
        setTimeout(restoreSelection, 0);
        const button = node.addWidget("button", "download_embedding", "Download selected embedding model", async () => {
            const value = getWidget(node, "embedding_model")?.value;
            const model = typeof value === "string" ? value : value?.embedding_model;
            if (!model || model === "Local path / local model" || model.startsWith("Installed: ")) {
                alert("Select a downloadable embedding model preset first.");
                return;
            }
            if (!confirm(`Download ${model} to ComfyUI's models/llm_embeddings folder?`)) return;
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
                    body: JSON.stringify({ model, client_id: api.clientId, download_id: downloadId }),
                });
                const result = await response.json();
                if (!response.ok) throw new Error(result.error || "HTTP " + response.status);
                alert("Embedding model downloaded to " + result.path + ". Refresh the browser to see its status in the menu.");
            } catch (error) {
                alert("Embedding model download failed: " + error.message);
            } finally {
                api.removeEventListener("llmclient-download-progress", onProgress);
                setButtonLabel(button, "Download selected embedding model");
                node.setDirtyCanvas(true, true);
            }
        });
        button.serialize = false;
        (button.options ||= {}).serialize = false;
        button.tooltip = "Download the selected preset embedding model to the ComfyUI server's models/llm_embeddings folder.";
    },
});

}

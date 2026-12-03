const states = new WeakMap();
const VISIBLE_LIMIT = 64 * 1024;

function visiblePrefix(text) {
    let bytes = 0, end = 0;
    for (const char of text) {
        const code = char.codePointAt(0);
        const length = code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;
        if (bytes + length > VISIBLE_LIMIT) break;
        bytes += length;
        end += char.length;
    }
    return text.slice(0, end);
}

export function register(context) {
    const registerFeature = context.registerFeature || (extension => context.app.registerExtension(extension));
    const { app, document = globalThis.document, navigator = globalThis.navigator } = context;
    registerFeature({
        name: "LLMClient.TextPreview",
        nodeCreated(node) {
            if (node.comfyClass !== "LLMTextPreview") return;
            const container = document.createElement("div");
            const counts = document.createElement("div");
            const textarea = document.createElement("textarea");
            const copy = document.createElement("button");
            const clear = document.createElement("button");
            const status = document.createElement("div");
            container.style.cssText = "display:flex;flex-direction:column;width:100%;height:100%;gap:4px;overflow:hidden;";
            counts.style.cssText = "font-size:11px;flex:none;color:var(--descrip-text,#aaa);";
            textarea.style.cssText = "width:100%;min-height:48px;flex:1;resize:none;overflow:auto;box-sizing:border-box;" +
                "background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);";
            textarea.readOnly = true;
            textarea.setAttribute("aria-label", "Text preview");
            copy.textContent = "Copy";
            clear.textContent = "Clear";
            copy.type = clear.type = "button";
            copy.style.cssText = clear.style.cssText = "padding:2px 8px;margin-right:4px;font-size:11px;" +
                "background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);border-radius:3px;";
            status.setAttribute("role", "status");
            status.style.fontSize = "11px";
            const buttons = document.createElement("div");
            buttons.append(copy, clear);
            container.append(counts, textarea, buttons, status);
            const widget = node.addDOMWidget("llm_text_preview", "llm_text_preview", container,
                { serialize: false, getMinHeight: () => 120 });
            widget.serialize = false;
            widget.options ||= {};
            widget.options.serialize = false;
            // This runs on creation only; configure subsequently restores saved dimensions.
            if (node.size && node.setSize) node.setSize([Math.max(node.size[0], 320), Math.max(node.size[1], 220)]);
            const state = { text: "", counts, textarea, copy, status, container, active: true };
            states.set(node, state);
            function reset() {
                state.text = "";
                textarea.value = "";
                counts.textContent = "0 codepoints · 0 lines · 0 bytes";
                copy.textContent = "Copy";
                status.textContent = "";
                node.setDirtyCanvas?.(true, true);
            }
            reset();
            copy.onclick = async () => {
                const text = state.text;
                try {
                    if (!navigator?.clipboard?.writeText) throw new Error("Clipboard unavailable");
                    await navigator.clipboard.writeText(text);
                    if (state.active && state.text === text) status.textContent = "Copied";
                    return;
                } catch (_) {
                    if (!state.active || state.text !== text) return;
                    // A temporary offscreen control permits copying the entire retained payload.
                    const temporary = document.createElement("textarea");
                    temporary.value = text;
                    temporary.style.cssText = "position:fixed;left:-10000px;top:0;";
                    document.body.append(temporary);
                    temporary.focus();
                    temporary.select();
                    let copied = false;
                    try { copied = !!document.execCommand?.("copy"); } catch (_) { /* manual selection below */ }
                    temporary.remove();
                    if (copied) {
                        status.textContent = "Copied";
                    } else {
                        textarea.focus();
                        textarea.select();
                        status.textContent = "Clipboard unavailable. Press Ctrl+C (or Cmd+C) to copy the selected visible text.";
                    }
                }
            };
            clear.onclick = reset;
            const previous = node.onExecuted;
            node.onExecuted = function (output, ...args) {
                // Do not allow a default callback to persist our payload in widget values.
                previous?.call(this, {}, ...args);
                const data = output?.llm_text_preview?.[0];
                if (!state.active || !data || typeof data.text !== "string") return;
                state.text = data.text;
                const visible = visiblePrefix(data.text);
                textarea.value = visible;
                counts.textContent = `${data.codepoints} codepoints · ${data.lines} lines · ${data.bytes} bytes` +
                    (data.truncated ? " · delivery truncated" : "") +
                    (visible.length < data.text.length ? " · display truncated" : "");
                copy.textContent = data.truncated ? "Copy available preview" : "Copy";
                status.textContent = "";
                node.setDirtyCanvas?.(true, true);
            };
            const removed = node.onRemoved;
            node.onRemoved = function (...args) {
                state.active = false;
                reset();
                copy.onclick = clear.onclick = null;
                states.delete(node);
                return removed?.apply(this, args);
            };
        },
    });
}

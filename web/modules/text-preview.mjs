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
            container.style.cssText = "display:flex;flex-direction:column;width:100%;height:100%;min-height:0;min-width:0;gap:2px;overflow:hidden;box-sizing:border-box;";
            counts.style.cssText = "font-size:10px;line-height:12px;flex:none;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--descrip-text,#aaa);";
            // Match the host's multiline font preference without introducing a new setting.
            textarea.className = "comfy-multiline-input";
            textarea.style.cssText = "display:block;position:static;width:100%;height:0;min-width:0;min-height:36px;flex:1 1 0;resize:none;overflow:auto;box-sizing:border-box;margin:0;padding:2px;" +
                "font-family:monospace;font-size:var(--comfy-textarea-font-size,10px);line-height:1.25;" +
                "background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);";
            textarea.spellcheck = false;
            textarea.readOnly = true;
            textarea.title = "Read-only preview of the latest delivered text. Large text may be shortened in this display.";
            textarea.setAttribute("aria-label", "Text preview");
            copy.textContent = "Copy";
            clear.textContent = "Clear";
            copy.title = "Copy all available delivered text, including text not shown in the shortened display.";
            clear.title = "Clear this preview only; it does not change the source text.";
            copy.type = clear.type = "button";
            copy.style.cssText = clear.style.cssText = "padding:1px 6px;margin:0;font-size:10px;line-height:12px;min-height:0;" +
                "background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);border:1px solid var(--border-color,#555);border-radius:3px;";
            status.setAttribute("role", "status");
            status.style.cssText = "display:none;flex:none;font-size:10px;line-height:12px;overflow-wrap:anywhere;";
            const buttons = document.createElement("div");
            buttons.style.cssText = "display:flex;align-items:center;flex-wrap:wrap;flex:none;gap:3px;";
            buttons.append(copy, clear);
            container.append(counts, textarea, buttons, status);
            const widget = node.addDOMWidget("llm_text_preview", "llm_text_preview", container,
                { serialize: false, getMinHeight: () => 90 });
            widget.serialize = false;
            widget.options ||= {};
            widget.options.serialize = false;
            // This runs on creation only; configure subsequently restores saved dimensions.
            if (node.size && node.setSize) node.setSize([Math.max(node.size[0], 300), Math.max(node.size[1], 200)]);
            const state = { text: "", counts, textarea, copy, status, container, active: true };
            states.set(node, state);
            function setStatus(message) {
                status.textContent = message;
                status.style.display = message ? "block" : "none";
            }
            function setCounts(message, warning = false) {
                counts.textContent = message;
                counts.title = message;
                // Never ellipsize a truncation warning, even in a narrow node.
                counts.style.whiteSpace = warning ? "normal" : "nowrap";
                counts.style.overflowWrap = warning ? "anywhere" : "normal";
            }
            function reset() {
                state.text = "";
                textarea.value = "";
                setCounts("0 codepoints · 0 lines · 0 bytes");
                copy.textContent = "Copy";
                setStatus("");
                node.setDirtyCanvas?.(true, true);
            }
            reset();
            copy.onclick = async () => {
                const text = state.text;
                try {
                    if (!navigator?.clipboard?.writeText) throw new Error("Clipboard unavailable");
                    await navigator.clipboard.writeText(text);
                    if (state.active && state.text === text) setStatus("Copied");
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
                        setStatus("Copied");
                    } else {
                        textarea.focus();
                        textarea.select();
                        setStatus("Clipboard unavailable. Press Ctrl+C (or Cmd+C) to copy the selected visible text.");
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
                const displayTruncated = visible.length < data.text.length;
                setCounts(`${data.codepoints} codepoints · ${data.lines} lines · ${data.bytes} bytes` +
                    (data.truncated ? " · delivery truncated" : "") +
                    (displayTruncated ? " · display truncated" : ""), data.truncated || displayTruncated);
                copy.textContent = data.truncated ? "Copy available preview" : "Copy";
                setStatus("");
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

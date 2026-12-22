// Evaluate through the installed Playwright MCP in a disposable ComfyUI tab.
// Uses the host's own Node Info action and renderer; adds no extension UI.
(async () => {
    const { app } = await import("/scripts/app.js");
    const { api } = await import("/scripts/api.js");
    const info = await fetch("/object_info").then(response => response.json());
    const ids = [
        "LLMProvider", "LLMModelConfig", "LLMContextManagement", "LLMGenerate",
        "LLMAgentConfig", "LLMLoadDocuments", "LLMRagConfig", "LLMPatternExtract",
        "LLMTypedPatternExtract", "LLMUnload", "LLMFreeComfyModels", "LLMTextPreview",
        "LLMDebugConfig", "LLMVideoConfig", "LLMImageConfig",
    ];
    const assert = (condition, message) => { if (!condition) throw new Error(message); };
    const widgetNames = node => node.widgets.map(widget => widget.name);
    const set = (node, name, value) => {
        const widget = node.widgets.find(widget => widget.name === name);
        assert(widget, `Missing widget ${name}`);
        widget.value = value;
        widget.callback?.(value);
    };
    const waitFor = (test, description) => new Promise((resolve, reject) => {
        let timeout;
        const observer = new MutationObserver(check);
        function check() {
            if (!test()) return;
            observer.disconnect();
            clearTimeout(timeout);
            resolve();
        }
        observer.observe(document.body, { childList: true, subtree: true, characterData: true });
        timeout = setTimeout(() => {
            observer.disconnect();
            reject(new Error(`Timed out: ${description}`));
        }, 15000);
        check();
    });
    globalThis.nativeHelpAcceptance = {
        app, api, info, ids, assert, set, widgetNames, waitFor,
        pages: [],
        async checkPage(id) {
            const metadata = info[id];
            assert(metadata, `Unregistered node ${id}`);
            const module = metadata.python_module.replace(/^custom_nodes\./, "");
            const path = `/extensions/${module}/docs/${id}.md`;
            const response = await fetch(path);
            assert(response.ok, `Missing shipped documentation: ${path}`);
            const markdown = await response.text();
            const title = /^# (.+)$/m.exec(markdown)?.[1];
            assert(title, `Missing document title ${id}`);
            const node = LiteGraph.createNode(id);
            assert(node, `Cannot create ${id}`);
            node.pos = [80, 140];
            app.graph.add(node);
            app.canvas.deselectAllNodes();
            app.canvas.selectNode(node);
            await waitFor(() => document.querySelector('[data-testid="info-button"]'), "native Node Info action");
            document.querySelector('[data-testid="info-button"]').click();
            const panel = () => document.querySelector(".node-help-content");
            await waitFor(() => panel()?.querySelector("h1")?.textContent.trim() === title,
                `${id} native Markdown rendering`);
            const content = panel();
            assert(content.querySelectorAll("h2").length >= 4, `${id}: Markdown headings not rendered`);
            assert(content.querySelectorAll("table").length >= 1, `${id}: Markdown table not rendered`);
            assert(content.querySelectorAll("pre code").length >= 1, `${id}: Code example not rendered`);
            assert(!node.widgets.some(widget => /pattern_help|field syntax/i.test(widget.name)),
                `${id}: custom help widget remains`);
            const record = {
                id, path, title,
                headings: content.querySelectorAll("h2").length,
                tables: content.querySelectorAll("table").length,
                codeExamples: content.querySelectorAll("pre code").length,
                widgets: widgetNames(node),
            };
            this.pages.push(record);
            app.graph.remove(node);
            return record;
        },
    };
    return { ready: true, nodes: ids.length, frontend: globalThis.__LLMClientFrontend };
})();

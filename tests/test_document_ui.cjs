const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const loadUI = require("./ui_modules.cjs");

test("local web access switch follows web tool visibility and retains its value", () => {
    const extensions = [];
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api: {}, console });
    const web = { name: "web_tool", value: false, callback(value) { this.value = value; } };
    const size = () => [100, 20];
    const local = { name: "allow_local_web", value: true, type: "toggle", computeSize: size };
    const node = { comfyClass: "LLMAgentConfig", widgets: [web, local], setDirtyCanvas() {} };
    extensions.find(e => e.name === "LLMClient.AgentWebAccess").nodeCreated(node);
    assert.equal(local.type, "hidden");
    web.callback(true);
    assert.equal(local.type, "toggle");
    assert.equal(local.computeSize, size);
    web.callback(false);
    assert.equal(local.value, true);
    web.value = true;
    node.onConfigure({});
    assert.equal(local.type, "toggle");
});

test("agent web access stays below web tools and preserves node size", () => {
    const extensions = [];
    loadUI({app:{registerExtension:e=>extensions.push(e)},api:{}});
    const web = {name:"web_tool",value:false,callback(value){this.value=value;}};
    const local = {name:"allow_local_web",value:true,type:"toggle",computeSize:()=>[100,20]};
    const node={comfyClass:"LLMAgentConfig",widgets:[local,web],size:[400,300],setSize(size){this.size=size;}};
    extensions.find(e=>e.name==="LLMClient.AgentWebAccess").nodeCreated(node);
    assert.deepEqual(node.widgets.map(w=>w.name),["web_tool","allow_local_web"]);
    web.callback(true);assert.equal(node.size[1],324);
    web.callback(false);assert.equal(node.size[1],300);assert.equal(local.value,true);
});

test("Generate JSON schema is shown only in JSON mode and retains its value", () => {
    const extensions = [];
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api: {}, console });
    const format = { name: "output_format", value: "text", callback(value) { this.value = value; } };
    const size = () => [100, 20];
    const hint = { name: "json_schema", value: "{}", type: "text", computeSize: size,
        element: { style: { display: "" } } };
    const node = { comfyClass: "LLMGenerate", widgets: [format, hint], size: [400, 300],
        setSize(size) { this.size = size; }, setDirtyCanvas() {} };
    extensions.find(e => e.name === "LLMClient.JsonControls").nodeCreated(node);
    assert.equal(hint.type, "hidden");
    assert.equal(hint.element.style.display, "none");
    format.callback("json");
    assert.equal(hint.type, "text");
    assert.equal(hint.computeSize, size);
    assert.equal(hint.value, "{}");
    assert.equal(node.size[1], 324);
    format.callback("text");
    assert.equal(hint.value, "{}");
    assert.equal(node.size[1], 300);
    format.value = "json";
    node.onConfigure({});
    assert.equal(hint.value, "{}");
    assert.equal(hint.type, "text");
});



test("folder upload and advertised reasoning controls", async () => {
    const extensions = [];
    const listeners = {};
    const pickers = [];
    const window = {
        addEventListener: (name, fn) => { listeners[name] = fn; },
        removeEventListener: name => { delete listeners[name]; },
        dispatchEvent: () => {},
    };
    const document = { createElement: () => {
        const input = { setAttribute(name) { this[name] = true; }, click() { this.clicked = true; } };
        pickers.push(input);
        return input;
    }};
    const api = { fetchApi: async () => ({ ok: true, json: async () => ({ modes: ["low", "medium", "high"] }) }) };
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api, window, document, console, setTimeout });
    function makeNode(comfyClass, widgets) {
        return { comfyClass, widgets, setDirtyCanvas() {},
            addWidget(type, name, value, callback, options = {}) {
                const widget = { type, name, value, callback, options };
                this.widgets.push(widget);
                return widget;
            },
        };
    }
    const loader = makeNode("LLMLoadDocuments", [{ name: "file_path", value: "" }]);
    extensions.find(e => e.name === "LLMClient.LoadDocuments").nodeCreated(loader);
    assert.match(loader.widgets.find(w => w.name === "upload_document").tooltip, /server.*500 files/);
    assert.match(loader.widgets.find(w => w.name === "upload_folder").tooltip, /folder.*server/);
    loader.widgets.find(w => w.name === "upload_folder").callback();
    assert.equal(pickers[1].webkitdirectory, true);
    assert.equal(pickers[1].clicked, true);

    const provider = makeNode("LLMProvider", [
        { name: "base_url", value: "http://localhost" }, { name: "model", value: "m" },
    ]);
    const generate = makeNode("LLMGenerate", [{ name: "reasoning_effort", value: "custom", type: "text" }]);
    generate.inputs = [{ name: "model", link: 1 }];
    generate.graph = { links: { 1: { origin_id: 2 } }, getNodeById: () => provider };
    extensions.find(e => e.name === "LLMClient.ReasoningModes").nodeCreated(generate);
    await new Promise(resolve => setTimeout(resolve, 10));
    const selector = generate.widgets[0];
    assert.equal(selector.type, "combo");
    assert.equal(selector.value, "custom");
    assert.equal(generate.widgets.length, 1);
    selector.callback("high");
    assert.equal(selector.value, "high");
});

test("installed preset status refreshes the current menu entry", async () => {
    const extensions = [];
    const oldValue = "Small | MiniLM-L6-v2 | 23M params | ~91 MB";
    const newValue = "Small | MiniLM-L6-v2 | 23M params | ~91 MB | Downloaded";
    const api = { fetchApi: async () => ({
        ok: true, json: async () => ({ aliases: { [oldValue]: newValue } }),
    }) };
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api, console, setTimeout });
    const model = { name: "embedding_model", value: oldValue };
    const node = { comfyClass: "LLMRagConfig", widgets: [model], setDirtyCanvas() {},
        addWidget(type, name, value, callback) {
            const widget = { type, name, value, callback };
            this.widgets.push(widget);
            return widget;
        },
    };
    extensions.find(e => e.name === "LLMClient.RagConfig").nodeCreated(node);
    assert.match(node.widgets.find(w => w.name === "download_embedding").tooltip, /server.*llm_embeddings/);
    assert.equal(node.widgets.find(w => w.name === "download_embedding").serialize, false);
    assert.equal(node.widgets.find(w => w.name === "download_embedding").options.serialize, false);
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(model.value, newValue);
});

test("legacy RAG button values cannot migrate into retrieval selectors", () => {
    const extensions = [];
    loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, setTimeout() {} });
    const widgets = [
        ["embedding_model", "Local path / local model"], ["top_k", 5], ["device", "GPU"],
        ["embedding_config", "model-default"], ["retrieval", "semantic"],
        ["persistence", "ephemeral"], ["exact_phrase", false], ["verification", "disabled"],
    ].map(([name, value]) => ({ name, value }));
    const node = { comfyClass: "LLMRagConfig", widgets, addWidget(type, name, value, callback) {
        const widget = { type, name, value, callback }; this.widgets.push(widget); return widget;
    } };
    extensions.find(e => e.name === "LLMClient.RagConfig").nodeCreated(node);
    for (const named of [undefined, { embedding_model: "MiniLM", top_k: 7, device: "CPU" }]) {
        // Model the native positional assignment of the old fourth value.
        widgets.find(w => w.name === "embedding_config").value = "Download selected embedding model";
        node.onConfigure({ widgets_values: ["MiniLM", 7, "CPU", "Download selected embedding model"],
            widgets_values_named: named });
        assert.equal(widgets.find(w => w.name === "embedding_config").value, "model-default");
        assert.equal(widgets.find(w => w.name === "retrieval").value, "semantic");
        assert.equal(widgets.find(w => w.name === "device").value, "CPU");
        assert.equal(widgets.find(w => w.name === "top_k").value, 7);
    }
    const saved = {};
    node.onSerialize(saved);
    assert.equal(saved.widgets_values_named.download_embedding, undefined);
});

test("RAG saves and restores current DynamicCombo children by name", () => {
    const extensions = [];
    loadUI({ app: { registerExtension: e => extensions.push(e) }, api: {}, setTimeout() {} });
    const node = { comfyClass: "LLMRagConfig", widgets: [],
        addWidget(type, name, value, callback) {
            const widget = { type, name, value, callback }; this.widgets.push(widget); return widget;
        } };
    const retrieval = node.addWidget("combo", "retrieval", "semantic", value => {
        node.widgets = node.widgets.filter(w => !w.name.startsWith("retrieval."));
        if (value === "hybrid_rerank") {
            node.addWidget("combo", "retrieval.reranking_device", "inherit");
            node.addWidget("combo", "retrieval.reranking_model", "default");
        }
    });
    extensions.find(e => e.name === "LLMClient.RagConfig").nodeCreated(node);
    retrieval.value = "hybrid_rerank"; retrieval.callback(retrieval.value);
    node.widgets.find(w => w.name === "retrieval.reranking_device").value = "GPU";
    node.widgets.find(w => w.name === "retrieval.reranking_model").value = "installed";
    const saved = {};
    node.onSerialize(saved);
    assert.equal(saved.widgets_values_named["retrieval.reranking_device"], "GPU");
    retrieval.value = "semantic"; retrieval.callback(retrieval.value);
    node.onConfigure(saved);
    assert.equal(retrieval.value, "hybrid_rerank");
    assert.equal(node.widgets.find(w => w.name === "retrieval.reranking_device").value, "GPU");
    assert.equal(node.widgets.find(w => w.name === "retrieval.reranking_model").value, "installed");
});

test("folder upload sends a basename and keeps the folder in subfolder", async () => {
    const extensions = [];
    const pickers = [];
    const submitted = [];
    class FormData {
        constructor() { this.fields = {}; }
        append(name, value, filename) { this.fields[name] = { value, filename }; }
    }
    const document = { createElement: () => {
        const input = { setAttribute() {}, click() {} };
        pickers.push(input);
        return input;
    }};
    const api = { fetchApi: async (path, request) => {
        submitted.push(request.body.fields);
        return { ok: true };
    }};
    const app = { registerExtension: extension => extensions.push(extension) };
    const crypto = { getRandomValues: arr => { arr.fill(1); return arr; } };
    loadUI({ app, api, document, crypto, FormData, console });
    const path = { name: "file_path", value: "" };
    const node = { comfyClass: "LLMLoadDocuments", widgets: [path], setDirtyCanvas() {},
        addWidget(type, name, value, callback) {
            const widget = { type, name, value, callback };
            this.widgets.push(widget);
            return widget;
        },
    };
    extensions.find(e => e.name === "LLMClient.LoadDocuments").nodeCreated(node);
    pickers[1].files = [{ name: "New folder/1.txt", webkitRelativePath: "New folder/1.txt", size: 2 }];
    pickers[1].onchange();
    await new Promise(setImmediate);
    assert.equal(submitted[0].image.filename, "1.txt");
    assert.equal(submitted[0].subfolder.value, "llm_documents/1-1-1-1/New folder");
    assert.equal(path.value, "input:llm_documents/1-1-1-1");
});

test("file and folder uploads report exclusions and enforce limits without leaking errors", async () => {
    const extensions = [], pickers = [], alerts = [], requests = [];
    class FormData { append() {} }
    const document = { createElement() {
        const input = { value: "selected", setAttribute() {}, click() {} };
        pickers.push(input); return input;
    }};
    const app = { registerExtension: e => extensions.push(e) };
    const api = { fetchApi: async (url, request) => {
        requests.push([url, request]); return { ok: true };
    }};
    loadUI({ app, api, document, FormData, console, alert: message => alerts.push(message),
        crypto: { getRandomValues: arr => arr.fill(1) } });
    const path = { name: "file_path", value: "" };
    const node = { comfyClass: "LLMLoadDocuments", widgets: [path], setDirtyCanvas() {},
        addWidget(type, name, value, callback) {
            const widget = { type, name, value, callback }; this.widgets.push(widget); return widget;
        } };
    extensions.find(e => e.name === "LLMClient.LoadDocuments").nodeCreated(node);
    assert.equal(node.widgets[1].value, "Choose file to upload");
    assert.equal(node.widgets[2].value, "Choose folder to upload");
    assert.equal(node.widgets[1].serialize, false);
    assert.equal(node.widgets[2].serialize, false);
    assert.equal(node.widgets[1].options.serialize, false);
    assert.equal(node.widgets[2].options.serialize, false);
    pickers[0].files = [{ name: "secret.exe", size: 1 }];
    await pickers[0].onchange();
    assert.match(alerts.pop(), /No supported readable files/);
    assert.equal(requests.length, 0);
    pickers[1].files = [{ name: "a.txt", webkitRelativePath: "dir/a.txt", size: 1 },
        { name: "b.exe", webkitRelativePath: "dir/b.exe", size: 21 * 1024 * 1024 }];
    await pickers[1].onchange();
    assert.match(alerts.pop(), /Skipped 1 unsupported/);
    assert.equal(requests[0][0], "/upload/image");
    assert.equal(path.value, "input:llm_documents/1-1-1-1");
    pickers[1].files = [{ name: "a.txt", webkitRelativePath: "dir/a.txt", size: 1 },
        ...Array.from({ length: 501 }, () => ({ name: "b.exe", size: 1 }))];
    await pickers[1].onchange();
    assert.match(alerts.pop(), /Skipped 501 unsupported/);
    assert.equal(requests.length, 2);
    pickers[0].files = Array.from({ length: 501 }, () => ({ name: "a.txt", size: 1 }));
    await pickers[0].onchange();
    assert.match(alerts.pop(), /500 files/);
    pickers[0].files = [{ name: "large.txt", size: 20 * 1024 * 1024 + 1 }];
    await pickers[0].onchange();
    assert.match(alerts.pop(), /20 MB/);
    pickers[1].files = [{ name: "a.txt", webkitRelativePath: "../a.txt", size: 1 }];
    await pickers[1].onchange();
    assert.match(alerts.pop(), /File upload failed/);
    assert.equal(requests.length, 2);
    assert.equal(pickers[1].value, "");
    api.fetchApi = async () => { throw new Error("private file contents"); };
    pickers[0].files = [{ name: "a.txt", size: 1 }];
    await pickers[0].onchange();
    assert.equal(alerts.pop(), "File upload failed. Check the selected files and try again.");
});

test("sessions are generated per node and the menu hides when memory is off", async () => {
    const extensions = [];
    let count = 0;
    const crypto = { getRandomValues: arr => { arr.fill(++count); return arr; } };
    const app = { registerExtension: extension => extensions.push(extension) };
    const requests = [];
    const api = { fetchApi: async (path, request) => {
        requests.push({ path, body: JSON.parse(request.body) });
        return { ok: true, json: async () => ({ sessions: [] }) };
    } };
    loadUI({ app, api, crypto, console, setTimeout });
    const graph = { _nodes: [] };
    function node() {
        const instance = { comfyClass: "LLMGenerate", graph, setDirtyCanvas() {},
            widgets: [{ name: "memory", value: false }, { name: "sessions", value: "" }],
            addWidget(type, name, value, callback, options = {}) {
                const widget = { type, name, value, callback, options, computeSize: () => [100, 20] };
                this.widgets.push(widget);
                return widget;
            },
            addCustomWidget(widget) { this.widgets.push(widget); return widget; },
        };
        graph._nodes.push(instance);
        extensions.find(e => e.name === "LLMClient.Sessions").nodeCreated(instance);
        return instance;
    }
    const first = node();
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(first.widgets.find(w => w.name === "session_menu").type, "hidden");
    first.widgets[0].value = true;
    first.widgets[0].callback();
    assert.match(first.widgets[1].value, /^[0-9a-f]{32}:[0-9a-f]{32}$/);
    assert.equal(requests.at(-1).body.kind, "generate");
    const menu = first.widgets.find(w => w.name === "session_menu");
    assert.match(menu.tooltip, /saved conversation.*read-only/);
    const spacer = first.widgets.find(w => w.name === "session_layout_space");
    assert.equal(menu.type, "combo");
    assert.equal(menu.computeSize()[1], 20);
    assert.equal(spacer, undefined);
    const second = node();
    second.widgets[1].value = first.widgets[1].value;
    second.widgets[0].value = true;
    second.widgets[0].callback();
    assert.equal(second.widgets[1].value, first.widgets[1].value);
    first.widgets[0].value = false;
    first.widgets[0].callback();
    assert.equal(menu.type, "hidden");
    assert.equal(menu.computeSize()[1], -4);
    assert.equal(spacer, undefined);
    extensions.find(e => e.name === "LLMClient.Sessions").nodeCreated(first);
    assert.equal(first.widgets.filter(w => w.name === "session_menu").length, 1);
});

test("new Generate sessions remain unnamed until saved", async () => {
    const extensions = [];
    let count = 0;
    let saved = [];
    const crypto = { getRandomValues: arr => { arr.fill(++count); return arr; } };
    const listeners = new Map();
    const api = {
        fetchApi: async () => ({ ok: true, json: async () => ({ sessions: saved }) }),
        addEventListener: (event, fn) => listeners.set(event, fn),
        removeEventListener: (event, fn) => { if (listeners.get(event) === fn) listeners.delete(event); },
    };
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api, crypto, console, setTimeout });
    for (const comfyClass of ["LLMGenerate"]) {
        saved = [];
        const node = { comfyClass, widgets: [{ name: "memory", value: true }, { name: "sessions", value: "" }],
            graph: { _nodes: [] }, setDirtyCanvas() {},
            addWidget(type, name, value, callback, options = {}) {
                const widget = { type, name, value, callback, options };
                this.widgets.push(widget);
                return widget;
            },
            addCustomWidget(widget) { this.widgets.push(widget); return widget; },
        };
        node.graph._nodes.push(node);
        extensions.find(e => e.name === "LLMClient.Sessions").nodeCreated(node);
        await new Promise(resolve => setTimeout(resolve, 10));
        const menu = node.widgets.find(w => w.name === "session_menu");
        const session = node.widgets.find(w => w.name === "sessions");
        assert.deepEqual(Array.from(menu.options.values), ["New Session"]);
        assert.equal(menu.value, "New Session");
        const original = session.value;
        menu.callback("New Session");
        await new Promise(resolve => setTimeout(resolve, 10));
        assert.notEqual(session.value, original);
        assert.deepEqual(Array.from(menu.options.values), ["New Session"]);
        saved = [{ id: session.value, created_at: 1700000000, updated_at: 200 }];
        listeners.get("execution_success")();
        await new Promise(resolve => setTimeout(resolve, 10));
        assert.equal(menu.value, "2023-11-14T22:13:20.000Z");
        assert.equal(session.value, saved[0].id);
        assert.deepEqual(Array.from(menu.options.values), ["New Session", menu.value]);
        node.onRemoved();
        assert.equal(listeners.size, 0);
    }
});

test("session menu lists and switches saved sessions", async () => {
    const extensions = [];
    const owner = "a".repeat(32), current = owner + ":" + "b".repeat(32);
    const prior = owner + ":" + "c".repeat(32);
    class Element {
        constructor() { this.children = []; this.value = ""; }
        append(...children) { this.children.push(...children); }
        showModal() {}
        close() {}
        remove() {}
    }
    const document = { body: new Element(), createElement: () => new Element() };
    const app = { registerExtension: extension => extensions.push(extension) };
    const api = { fetchApi: async () => ({ ok: true, json: async () => ({
        sessions: [
            { id: prior, created_at: 1700000001, updated_at: 100 },
            { id: current, created_at: 1700000000, updated_at: 200 },
        ],
    }) }) };
    const crypto = { getRandomValues: arr => { arr.fill(1); return arr; } };
    loadUI({ app, api, document, crypto, console, setTimeout });
    const memory = { name: "memory", value: true }, session = { name: "sessions", value: current };
    const node = { comfyClass: "LLMGenerate", widgets: [memory, session], graph: { _nodes: [] },
        setDirtyCanvas() {}, addWidget(type, name, value, callback, options = {}) {
            const widget = { type, name, value, callback, options };
            this.widgets.push(widget);
            return widget;
        },
        addCustomWidget(widget) { this.widgets.push(widget); return widget; },
    };
    node.graph._nodes.push(node);
    extensions.find(e => e.name === "LLMClient.Sessions").nodeCreated(node);
    await new Promise(resolve => setTimeout(resolve, 10));
    const select = node.widgets.find(w => w.name === "session_menu");
    assert.equal(select.type, "combo");
    node.onConfigure({});
    await new Promise(resolve => setTimeout(resolve, 10));
    assert.equal(session.value, current);
    assert.equal(node.widgets.filter(w => w.name === "session_menu").length, 1);
    assert.equal(select.options.values[0], "New Session");
    assert.equal(select.options.values[1], "2023-11-14T22:13:20.000Z");
    assert.equal(select.options.values[2], "2023-11-14T22:13:21.000Z");
    select.callback(select.options.values[2]);
    assert.equal(session.value, prior);
    select.callback("New Session");
    assert.equal(session.value.split(":")[0], owner);
    assert.notEqual(session.value, prior);
});





test("new model config leaves output limit at -1", () => {
    const extensions = [];
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api: {}, console });
    const widgets = ["temperature", "top_p", "top_k", "timeout_seconds", "max_output_tokens"]
        .map(name => ({ name, value: name === "timeout_seconds" ? 300 : -1 }));
    const node = { comfyClass: "LLMModelConfig", widgets, properties: {} };
    extensions.find(e => e.name === "LLMClient.ModelConfigLayout").nodeCreated(node);
    assert.equal(widgets.find(w => w.name === "max_output_tokens").value, -1);
    assert.equal(widgets.find(w => w.name === "timeout_seconds").value, 300);
});

test("current starter model config restores named limits rather than swapped positional values", () => {
    const file = "llm-chat-files-starter";
    const info = JSON.parse(fs.readFileSync(`examples/advanced/${file}.json`, "utf8"))
        .nodes.find(node => node.type === "LLMModelConfig");
    const extensions = [];
    loadUI({ app: { registerExtension: extension => extensions.push(extension) }, api: {}, console });
    const widgets = Object.keys(info.widgets_values_named).map(name => ({ name, value: -1 }));
    const node = { comfyClass: "LLMModelConfig", widgets, properties: {},
        onConfigure(data) { widgets.forEach((widget, i) => { widget.value = data.widgets_values[i]; }); } };
    extensions.find(extension => extension.name === "LLMClient.ModelConfigLayout").nodeCreated(node);
    node.onConfigure(info);
    for (const [name, value] of Object.entries(info.widgets_values_named))
        assert.equal(widgets.find(widget => widget.name === name).value, value, `${file}: ${name}`);
});

test("session menu confirms deletion and replaces only the active session", async () => {
    const extensions = [];
    const owner = "a".repeat(32), active = owner + ":" + "b".repeat(32);
    const other = "d".repeat(32) + ":" + "c".repeat(32);
    let entries = [
        { id: active, created_at: 1700000000, updated_at: 20 },
        { id: other, created_at: 1699999999, updated_at: 10, size_bytes: 2048 },
    ];
    let confirmed = false;
    const deleted = [];
    class Element {
        constructor() { this.children = []; this.style = {}; }
        append(...children) { for (const child of children) { child.parent = this; this.children.push(child); } }
        setAttribute() {}
        contains(target) { return target === this || this.children.some(child => child.contains(target)); }
        querySelector() { return this.children[0]?.children[0]; }
        focus() {}
        remove() {
            if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this);
        }
    }
    const document = { body: new Element(), createElement: () => new Element(),
        addEventListener() {}, removeEventListener() {} };
    const api = { fetchApi: async (path, request) => {
        assert.equal(JSON.parse(request.body).kind, "generate");
        if (path.endsWith("/delete")) {
            const target = JSON.parse(request.body).target;
            deleted.push(target);
            entries = entries.filter(item => item.id !== target);
            return { ok: true, json: async () => ({ ok: true }) };
        }
        return { ok: true, json: async () => ({ sessions: entries }) };
    }};
    const window = { innerWidth: 1000, innerHeight: 800 };
    const crypto = { getRandomValues: arr => { arr.fill(1); return arr; } };
    const app = { registerExtension: extension => extensions.push(extension) };
    loadUI({ app, api, document, window, crypto, console, setTimeout,
                                confirm: () => confirmed, alert: message => { throw Error(message); } });
    const memory = { name: "memory", value: true }, session = { name: "sessions", value: active };
    const node = { comfyClass: "LLMGenerate", widgets: [memory, session], graph: { _nodes: [] },
        setDirtyCanvas() {}, addWidget(type, name, value, callback, options = {}) {
            const widget = { type, name, value, callback, options };
            this.widgets.push(widget);
            return widget;
        },
        addCustomWidget(widget) { this.widgets.push(widget); return widget; },
    };
    node.graph._nodes.push(node);
    extensions.find(e => e.name === "LLMClient.Sessions").nodeCreated(node);
    const selector = node.widgets.find(w => w.name === "session_menu");
    const pointer = { eDown: { clientX: 50, clientY: 50 } };
    assert.equal(selector.onPointerDown(pointer), true);
    await pointer.onClick();
    let menu = document.body.children[0];
    assert.equal(menu.children[0].placeholder, "Filter sessions");
    assert.match(menu.children[0].title, /Filter/);
    assert.match(menu.children[1].children[0].title, /new conversation/);
    assert.match(menu.children[2].children[0].title, /saved conversation/);
    assert.match(menu.children[2].children[1].title, /Permanently delete/);
    assert.equal(menu.children[1].children[0].textContent, "New Session");
    assert.equal(menu.children[2].children[0].textContent, "2023-11-14T22:13:20.000Z");
    assert.match(menu.children[3].children[0].textContent, /2048 bytes/);
    menu.children[0].value = "22:13:19";
    menu.children[0].oninput();
    assert.equal(menu.children[2].style.display, "none");
    assert.equal(menu.children[3].style.display, "flex");
    menu.children[0].value = "";
    menu.children[0].oninput();
    const event = { stopPropagation() {} };
    await menu.children[2].children[1].onclick(event);
    assert.equal(deleted.length, 0);
    confirmed = true;
    await menu.children[3].children[1].onclick(event);
    assert.equal(deleted[0], other);
    assert.equal(session.value, active);
    await pointer.onClick();
    menu = document.body.children[0];
    await menu.children[2].children[1].onclick(event);
    assert.equal(deleted[1], active);
    assert.notEqual(session.value, active);
    assert.equal(session.value.split(":")[0], owner);
});

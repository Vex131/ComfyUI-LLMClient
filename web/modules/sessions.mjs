import { captureVisibility, setVisible } from "../shared/visibility.mjs";
import { hookNode } from "../shared/lifecycle.mjs";

// Graph-derived hints are deliberately ephemeral; the connected runtime value is
// authoritative and must never replace the node's serialized local owner.
const sessionStates = new WeakMap();

export function register(context) {
    const registerFeature = context.registerFeature || (extension => context.app.registerExtension(extension));
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
    // Capture the exact graph submitted, not the graph visible when a queued
    // execution eventually starts. Unroutable results remain pending.
    const captures = new WeakMap(), routes = new Map(), members = new Set();
    let installed = false, originalGraph, graphWrapper, originalQueue, queueWrapper;
    let pending = 0, buffered = [], active = null;
    const signature = graph => JSON.stringify([(graph?._nodes || []).filter(n => sessionStates.has(n)).map(n => [
        n.id, getWidget(n, "memory")?.value, getWidget(n, "sessions")?.value,
        n.inputs?.find(i => i.name === "session")?.link,
        (() => {
            const id = n.inputs?.find(i => i.name === "session")?.link;
            const link = graph.links?.[id];
            return link ? [link.origin_id, link.origin_slot] : null;
        })(),
    ]), Object.entries(graph?.links || {}).map(([id, link]) =>
        [id, link.origin_id, link.origin_slot, link.target_id, link.target_slot])]);
    const watchedRoutes = new WeakSet();
    const watchRoute = (route, graph) => {
        if (watchedRoutes.has(route)) return;
        watchedRoutes.add(route);
        const changed = () => {
            const current = route.graph || graph;
            for (const node of current?._nodes || []) sessionStates.get(node)?.invalidate();
            for (const node of current?._nodes || []) sessionStates.get(node)?.update();
        };
        const reconcile = () => {
            changed();
            // Some hosts finish updating links after the node callback.
            setTimeout(changed, 0);
        };
        hookNode(route, "onConnectionsChange", { after: reconcile });
        hookNode(route, "onConfigure", { after: reconcile });
        hookNode(route, "onAdded", { after: reconcile });
        hookNode(route, "onRemoved", { after: reconcile });
    };
    // The host reroute and our exact STRING preview pass values unchanged.
    // Other STRING-producing nodes may transform it or choose a different input.
    const sessionSource = (node, seen = new Set()) => {
        const input = node.inputs?.find(i => i.name === "session");
        let link = input?.link == null ? null : node.graph?.links?.[input.link];
        while (link) {
            const source = node.graph?.getNodeById?.(link.origin_id);
            if (!source || seen.has(source)) return null;
            seen.add(source);
            const output = source.outputs?.[link.origin_slot];
            if (source.comfyClass === "LLMGenerate")
                return (!output || output.name === "session") ? source : null;
            if (!["Reroute", "LLMTextPreview"].includes(source.comfyClass || source.type) || link.origin_slot !== 0 ||
                source.inputs?.length !== 1 || source.outputs?.length !== 1) return null;
            watchRoute(source, node.graph);
            const next = source.inputs[0].link;
            link = next == null ? null : node.graph?.links?.[next];
        }
        return null;
    };
    const trackable = (node, seen = new Set()) => {
        if (seen.has(node)) return false;
        seen.add(node);
        const input = node.inputs?.find(i => i.name === "session");
        if (input?.link == null) return true;
        const source = sessionSource(node);
        return !!source && sessionStates.has(source) && trackable(source, seen);
    };
    const deliver = event => {
        const d = event.detail || {}, route = routes.get(d.prompt_id);
        if (!route) {
            if (pending) {
                buffered.push(event);
                if (buffered.length > 256) buffered.shift();
            }
            return;
        }
        if (event.type === "execution_start") { active = d.prompt_id; return; }
        if (event.type === "executed") {
            if (active !== d.prompt_id || signature(route.graph) !== route.signature) return;
            const item = route.nodes.get(String(d.node));
            if (item && item.node.graph === route.graph && trackable(item.node) &&
                sessionStates.get(item.node)?.epoch() === item.epoch)
                sessionStates.get(item.node)?.executed(d.output);
            return;
        }
        if (event.type === "execution_error" || event.type === "execution_interrupted") {
            for (const { node, epoch } of route.nodes.values()) {
                const state = sessionStates.get(node);
                if (node.graph === route.graph && state?.epoch() === epoch) state.failed();
            }
        }
        if (active === d.prompt_id) active = null;
        routes.delete(d.prompt_id);
    };
    const events = ["execution_start", "executed", "execution_success", "execution_error", "execution_interrupted"];
    const installRouter = () => {
        if (installed || typeof app.graphToPrompt !== "function" ||
            typeof api.queuePrompt !== "function" || !api.addEventListener) return;
        installed = true;
        for (const event of events) api.addEventListener(event, deliver);
        originalGraph = app.graphToPrompt;
        graphWrapper = function (...args) {
            const graph = app.rootGraph || app.graph;
            const snapshot = new Map((graph?._nodes || []).flatMap(node => {
                const state = sessionStates.get(node);
                return state ? [[String(node.id), { node, epoch: state.epoch() }]] : [];
            }));
            const mark = signature(graph);
            const result = originalGraph.apply(this, args);
            const remember = value => {
                const capture = { graph, nodes: snapshot, signature: mark };
                if (value?.workflow && value?.output) {
                    captures.set(value.workflow, capture);
                    captures.set(value.output, capture);
                }
            };
            if (result?.then) result.then(remember, () => {});
            else remember(result);
            return result;
        };
        app.graphToPrompt = graphWrapper;
        originalQueue = api.queuePrompt;
        queueWrapper = function (...args) {
            const workflow = args[1]?.workflow, output = args[1]?.output;
            const capture = workflow && output && captures.get(workflow);
            const route = capture && capture === captures.get(output) ? capture : null;
            pending++;
            let result;
            try { result = originalQueue.apply(this, args); }
            catch (error) { if (!--pending) buffered = []; throw error; }
            return Promise.resolve(result).then(value => {
                if (route && typeof value?.prompt_id === "string") {
                    routes.set(value.prompt_id, route);
                    while (routes.size > 100) routes.delete(routes.keys().next().value);
                    const replay = buffered.filter(e => e.detail?.prompt_id === value.prompt_id);
                    buffered = buffered.filter(e => e.detail?.prompt_id !== value.prompt_id);
                    for (const event of replay) deliver(event);
                }
                return value;
            }).finally(() => { if (!--pending) buffered = []; });
        };
        api.queuePrompt = queueWrapper;
    };
    const removeRouter = () => {
        if (!installed || members.size) return;
        for (const event of events) api.removeEventListener?.(event, deliver);
        if (app.graphToPrompt === graphWrapper) app.graphToPrompt = originalGraph;
        if (api.queuePrompt === queueWrapper) api.queuePrompt = originalQueue;
        routes.clear(); buffered = []; active = null; installed = false;
    };
registerFeature({
    name: "LLMClient.Sessions",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMGenerate") return;
        if (node._llmSessionWidgetInstalled) return;
        const memory = getWidget(node, "memory");
        const session = getWidget(node, "sessions");
        const ownerWidget = getWidget(node, "session_owner");
        if (!memory || !session) return;
        node._llmSessionWidgetInstalled = true;
        const randomId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
                                          value => value.toString(16).padStart(2, "0")).join("");
        const valid = value => /^[0-9a-f]{32}:[0-9a-f]{32}$/.test(value || "");
        const validOwner = value => /^[0-9a-f]{32}$/.test(value || "");
        setVisible(captureVisibility(session), false);
        if (ownerWidget) setVisible(captureVisibility(ownerWidget), false);
        const ownerInEarlierWorkflow = owner => {
            const manager = app.extensionManager?.workflow;
            const active = manager?.activeWorkflow;
            const open = manager?.openWorkflows;
            if (!active?.path || !Array.isArray(open)) return false;
            const index = open.indexOf(active);
            if (index < 0) return false;
            return open.slice(0, index).some(workflow => {
                if (!workflow?.path || workflow.path === active.path) return false;
                return (workflow.activeState?.nodes || []).some(saved => {
                    if (saved.type !== "LLMGenerate") return false;
                    const named = saved.widgets_values_named ??
                        (!Array.isArray(saved.widgets_values) ? saved.widgets_values : undefined);
                    return named?.session_owner === owner;
                });
            });
        };
        const ensureSession = () => {
            const owner = ownerWidget?.value;
            const nodes = node.graph?._nodes || [];
            const index = nodes.indexOf(node);
            const duplicate = validOwner(owner) && index >= 0 && nodes.slice(0, index).some(other =>
                other.comfyClass === "LLMGenerate"
                && getWidget(other, "session_owner")?.value === owner);
            const needsOwner = ownerWidget && (!validOwner(owner) || duplicate || ownerInEarlierWorkflow(owner));
            const needsSession = !valid(session.value);
            if (needsOwner || needsSession) {
                const canvas = app.canvas;
                const notify = node.graph && app.graph === node.graph &&
                    typeof canvas?.emitBeforeChange === "function" &&
                    typeof canvas?.emitAfterChange === "function";
                if (notify) canvas.emitBeforeChange();
                try {
                    if (needsOwner) ownerWidget.value = randomId();
                    if (needsSession) session.value = (ownerWidget?.value || randomId()) + ":" + randomId();
                } finally {
                    if (notify) canvas.emitAfterChange();
                }
            }
        };
        const newSession = "New Session";
        let entries = [];
        let names = new Map();
        let refreshVersion = 0;
        let menuVersion = 0;
        let closeMenu = () => {};
        let displayKey = "";
        let mode = "local";
        let runtime = null;
        let epoch = 0;
        const sourceHint = (current, seen = new Set()) => {
            if (seen.has(current)) return { kind: "unknown" };
            seen.add(current);
            const input = current.inputs?.find(item => item.name === "session");
            if (input?.link != null) {
                const source = sessionSource(current);
                if (!source) return { kind: "unknown" };
                const inherited = sourceHint(source, seen);
                if (inherited.kind !== "temporary") return inherited;
            }
            const sourceMemory = getWidget(current, "memory");
            if (!sourceMemory) return { kind: "unknown" };
            if (!sourceMemory.value) return { kind: "temporary" };
            const value = getWidget(current, "sessions")?.value;
            const name = sessionStates.get(current)?.name(value);
            return { kind: "persistent", name: name && name !== newSession ? name : "New Session" };
        };
        const notifyGraph = (invalidate = false, except = null) => {
            if (invalidate) {
                for (const other of node.graph?._nodes || [node])
                    if (other !== except) sessionStates.get(other)?.invalidate();
            }
            for (const other of node.graph?._nodes || [node])
                sessionStates.get(other)?.update();
        };
        const label = value => names.get(value) || newSession;
        const updateNames = () => {
            const counts = new Map();
            names = new Map();
            for (const item of entries) {
                if (!item.saved) continue;
                const stamp = new Date(item.created_at * 1000).toISOString();
                counts.set(stamp, (counts.get(stamp) || 0) + 1);
            }
            for (const item of entries) {
                if (!item.saved) continue;
                const stamp = new Date(item.created_at * 1000).toISOString();
                names.set(item.id, counts.get(stamp) > 1 ? `${stamp} | ${item.id}` : stamp);
            }
        };
        const setOptions = () => {
            updateNames();
            selector.options.values = [newSession, ...entries.filter(item => item.saved).map(item => label(item.id))];
            if (mode === "local" || mode === "promotion") selector.value = label(session.value);
            else if (mode === "pending") selector.value = `Fallback: ${label(session.value)} (source pending)`;
        };
        const localEntry = id => ({ id, saved: false, updated_at: Number.MAX_SAFE_INTEGER });
        const selector = node.addWidget("combo", "session_menu", "", value => {
            if (!memory.value || !["local", "promotion", "pending"].includes(mode)) return;
            if (value === newSession) {
                session.value = (ownerWidget?.value || session.value.split(":")[0]) + ":" + randomId();
                entries = entries.filter(item => item.saved);
                entries.unshift(localEntry(session.value));
                setOptions();
            } else {
                const selected = entries.find(item => label(item.id) === value);
                if (!selected) {
                    selector.value = label(session.value);
                    return;
                }
                session.value = selected.id;
            }
            session.callback?.(session.value);
            setOptions();
            refresh();
            node.setDirtyCanvas(true, true);
        }, { values: [], serialize: false });
        selector.tooltip = "Choose a saved conversation or start a new session when memory is enabled. Connected sessions may be read-only.";
        const selectorVisibility = { ...captureVisibility(selector), type: "combo", size: () => [0, 20] };
        setVisible(selectorVisibility, !!memory.value);
        selector.serialize = false;
        const refresh = async () => {
            if (!memory.value || !valid(session.value)) return;
            const selected = session.value;
            const version = ++refreshVersion;
            try {
                const response = await api.fetchApi("/llmclient/sessions", {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ kind: "generate",
                                           session: selected }),
                });
                const data = await response.json();
                if (!response.ok) throw new Error(data.error || "HTTP " + response.status);
                if (version !== refreshVersion || session.value !== selected) return;
                entries = (data.sessions || []).filter(item => valid(item.id)
                    && Number.isFinite(item.created_at) && item.created_at > 0 && item.created_at < 253402300800
                    && Number.isFinite(item.updated_at)).map(item => ({ ...item, saved: true }));
                if (!entries.some(item => item.id === selected)) {
                    entries.unshift(localEntry(selected));
                }
                entries.sort((a, b) => b.updated_at - a.updated_at || b.id.localeCompare(a.id));
                setOptions();
                node.setDirtyCanvas(true, true);
                notifyGraph();
            } catch (error) {
                console.warn("Unable to load sessions:", error);
                if (version === refreshVersion && session.value === selected) {
                    if (!entries.some(item => item.id === selected)) {
                        entries = [localEntry(selected)];
                    }
                    setOptions();
                }
            }
        };
        const openMenu = async event => {
            if (!memory.value || !["local", "promotion", "pending"].includes(mode)) return;
            const version = ++menuVersion;
            closeMenu();
            await refresh();
            if (version !== menuVersion || !memory.value || !node.graph ||
                !["local", "promotion", "pending"].includes(mode)) return;
            const menu = document.createElement("div");
            menu.className = "litecontextmenu llmclient-session-menu";
            Object.assign(menu.style, {
                position: "fixed", zIndex: "10000", minWidth: "300px",
                maxWidth: "calc(100vw - 16px)", maxHeight: "min(400px, calc(100vh - 16px))",
                overflowY: "auto", left: `${Math.max(8, Math.min(event.clientX, window.innerWidth - 310))}px`,
                top: `${Math.max(8, Math.min(event.clientY, window.innerHeight - 200))}px`,
                background: "var(--comfy-menu-bg, #242424)", color: "var(--fg-color, #eee)",
                border: "1px solid var(--border-color, #555)", borderRadius: "6px",
                boxShadow: "0 6px 20px #0008", padding: "4px",
            });
            menu.setAttribute("role", "menu");
            const close = () => {
                document.removeEventListener("pointerdown", outside, true);
                document.removeEventListener("keydown", keydown, true);
                menu.remove();
                if (closeMenu === close) closeMenu = () => {};
            };
            const outside = e => { if (!menu.contains(e.target)) close(); };
            const keydown = e => { if (e.key === "Escape") close(); };
            closeMenu = close;
            const filter = document.createElement("input");
            filter.type = "search";
            filter.placeholder = "Filter sessions";
            filter.title = "Filter the saved session list by its displayed date and time.";
            filter.setAttribute("aria-label", "Filter sessions");
            Object.assign(filter.style, { width: "100%", boxSizing: "border-box", marginBottom: "4px",
                                           background: "var(--comfy-input-bg, #222)", color: "inherit" });
            const filterRows = [];
            filter.oninput = () => {
                const query = filter.value.trim().toLowerCase();
                for (const item of filterRows) {
                    item.row.style.display = item.text.toLowerCase().includes(query) ? "flex" : "none";
                }
            };
            menu.append(filter);
            const addRow = (text, callback, entry) => {
                const row = document.createElement("div");
                row.className = "litemenu-entry";
                Object.assign(row.style, { display: "flex", alignItems: "center", gap: "8px" });
                row.onmouseenter = () => { row.style.background = "var(--comfy-input-bg, #333)"; };
                row.onmouseleave = () => { row.style.background = ""; };
                const choose = document.createElement("button");
                choose.type = "button";
                choose.textContent = text;
                if (entry && Number.isFinite(entry.size_bytes) && entry.size_bytes >= 0)
                    choose.textContent += ` (${entry.size_bytes} bytes)`;
                choose.title = entry ? "Use this saved conversation session." : "Start a new conversation session.";
                Object.assign(choose.style, { flex: "1", textAlign: "left", background: "transparent",
                                               color: "inherit", border: "0", cursor: "pointer" });
                choose.onclick = () => { close(); callback(); };
                row.append(choose);
                if (entry?.saved) {
                    const remove = document.createElement("button");
                    remove.type = "button";
                    remove.textContent = "×";
                    remove.title = "Permanently delete this saved session after confirmation.";
                    remove.setAttribute("aria-label", `Delete session ${text}`);
                    Object.assign(remove.style, { background: "transparent", color: "inherit",
                                                   border: "0", cursor: "pointer", fontSize: "18px" });
                    remove.onclick = async e => {
                        e.stopPropagation();
                        if (!confirm(`Permanently delete session ${text}? This cannot be undone.`)) return;
                        remove.disabled = true;
                        try {
                            const response = await api.fetchApi("/llmclient/sessions/delete", {
                                method: "POST", headers: { "Content-Type": "application/json" },
                                body: JSON.stringify({ kind: "generate",
                                                       session: session.value, target: entry.id }),
                            });
                            const data = await response.json();
                            if (!response.ok) throw new Error(data.error || "HTTP " + response.status);
                            close();
                            entries = entries.filter(item => item.id !== entry.id);
                            if (session.value === entry.id) selector.callback(newSession);
                            else { setOptions(); node.setDirtyCanvas(true, true); }
                        } catch (error) {
                            remove.disabled = false;
                            alert("Unable to delete session: " + error.message);
                        }
                    };
                    row.append(remove);
                }
                menu.append(row);
                if (entry) filterRows.push({ row, text });
            };
            addRow(newSession, () => selector.callback(newSession));
            for (const entry of entries.filter(item => item.saved)) {
                const name = label(entry.id);
                addRow(name, () => selector.callback(name), entry);
            }
            document.body.append(menu);
            document.addEventListener("pointerdown", outside, true);
            document.addEventListener("keydown", keydown, true);
            filter.focus();
        };
        selector.onPointerDown = pointer => {
            if (!memory.value || !["local", "promotion", "pending"].includes(mode)) return false;
            pointer.onClick = () => openMenu(pointer.eDown);
            return true;
        };
        const update = () => {
            const previousMode = mode;
            const connected = node.inputs?.some(input => input.name === "session" && input.link != null);
            // sourceHint(node) also considers local promotion, so inspect the
            // upstream independently to distinguish a temporary input.
            let upstream = null;
            if (connected) {
                const source = sessionSource(node);
                upstream = source ? sourceHint(source) : { kind: "unknown" };
            }
            mode = !connected ? "local" : upstream.kind === "temporary"
                ? (memory.value ? "promotion" : "temporary")
                : upstream.kind === "unknown" ? "pending" : "inherited";
            if (connected && runtime) mode = runtime.persistent && runtime.inherited ? "inherited"
                : runtime.persistent ? "promotion" : "temporary";
            const editable = mode === "local" || mode === "promotion" || mode === "pending";
            ensureSession();
            if (memory.value && editable) {
                if (!entries.some(item => item.id === session.value)) {
                    entries = [localEntry(session.value)];
                }
                setOptions();
                if (previousMode !== mode && (previousMode === "inherited" || previousMode === "temporary"))
                    refresh();
            } else {
                ++refreshVersion;
                ++menuVersion;
                closeMenu();
            }
            const visible = memory.value === true || connected;
            const wasVisible = selector.type === "combo";
            setVisible(selectorVisibility, visible);
            if (mode === "inherited")
                selector.value = runtime
                    ? `Inherited: ${new Date(runtime.created_at * 1000).toISOString()} (read-only)`
                    : upstream.kind === "persistent"
                    ? `Inherited: ${upstream.name} (pending, read-only)`
                    : "Inherited session (pending, read-only)";
            else if (mode === "temporary") selector.value = runtime ? "Temporary session" : "Temporary session (pending)";
            else if (mode === "pending" && !memory.value) selector.value = "Session source pending";
            if (visible !== wasVisible && node.size && node.setSize)
                node.setSize([node.size[0], node.size[1] + (visible ? 24 : -24)]);
            const key = `${mode}|${selector.value}|${visible}`;
            if (key !== displayKey) {
                displayKey = key;
                node.setDirtyCanvas(true, true);
            }
        };
        const state = {
            update, name: label, epoch: () => epoch,
            invalidate: () => { runtime = null; epoch++; },
            failed: () => { runtime = null; epoch++; update(); },
            executed(message) {
                const value = message?.llm_session?.[0];
                runtime = value?.version === 1 && typeof value.persistent === "boolean" &&
                    typeof value.inherited === "boolean" &&
                    (!value.persistent || (Number.isFinite(value.created_at) && value.created_at > 0 &&
                        value.created_at < 253402300800))
                    ? { persistent: value.persistent, inherited: value.inherited, created_at: value.created_at }
                    : null;
                notifyGraph();
            },
        };
        sessionStates.set(node, state);
        members.add(node);
        installRouter();
        const previousSession = session.callback;
        session.callback = function (...args) {
            const result = previousSession?.apply(this, args);
            notifyGraph(true);
            return result;
        };
        const previous = memory.callback;
        memory.callback = function (...args) {
            const result = previous?.apply(this, args);
            notifyGraph(true);
            if (memory.value) refresh();
            return result;
        };
        hookNode(node, "onConfigure", { before: () => notifyGraph(true), after: () => setTimeout(() => {
            notifyGraph();
            if (memory.value) refresh();
        }, 0) });
        hookNode(node, "onConnectionsChange", { after(type, slot) {
            if (type === 1 && node.inputs?.[slot]?.name === "session") notifyGraph(true);
        } });
        const executionEvents = ["execution_success", "execution_error", "execution_interrupted"];
        const refreshAfterExecution = () => {
            if (memory.value) refresh();
        };
        for (const event of executionEvents) api.addEventListener?.(event, refreshAfterExecution);
        let removed = false;
        hookNode(node, "onAdded", { after() {
            if (removed) {
                removed = false;
                sessionStates.set(node, state);
                members.add(node);
                installRouter();
                for (const event of executionEvents) api.addEventListener?.(event, refreshAfterExecution);
            }
            setTimeout(() => notifyGraph(true), 0);
        } });
        hookNode(node, "onRemoved", { before() {
            removed = true;
            ++refreshVersion;
            ++menuVersion;
            closeMenu();
            state.invalidate();
            sessionStates.delete(node);
            members.delete(node);
            removeRouter();
            setTimeout(() => notifyGraph(true), 0);
            for (const event of executionEvents) api.removeEventListener?.(event, refreshAfterExecution);
        } });
        setTimeout(() => {
            notifyGraph();
            if (memory.value) refresh();
        }, 0);
    },
});

}

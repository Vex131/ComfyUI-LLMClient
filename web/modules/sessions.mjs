export function register(context) {
    const { app, api, getWidget, setButtonLabel,
        window = globalThis.window, document = globalThis.document,
        crypto = globalThis.crypto, FormData = globalThis.FormData,
        alert = globalThis.alert, confirm = globalThis.confirm,
        Event = globalThis.Event, setTimeout = globalThis.setTimeout } = context;
app.registerExtension({
    name: "LLMClient.Sessions",
    nodeCreated(node) {
        if (node.comfyClass !== "LLMGenerate") return;
        if (node._llmSessionWidgetInstalled) return;
        const memory = getWidget(node, "memory");
        const session = getWidget(node, "sessions");
        if (!memory || !session) return;
        node._llmSessionWidgetInstalled = true;
        const randomId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
                                          value => value.toString(16).padStart(2, "0")).join("");
        const valid = value => /^[0-9a-f]{32}:[0-9a-f]{32}$/.test(value || "");
        session.type = "hidden";
        session.hidden = true;
        (session.options ||= {}).hidden = true;
        session.computeSize = () => [0, -4];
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
                    return valid(named?.sessions) && named.sessions.startsWith(owner + ":");
                });
            });
        };
        const ensureSession = () => {
            const owner = valid(session.value) ? session.value.split(":")[0] : null;
            const nodes = node.graph?._nodes || [];
            const index = nodes.indexOf(node);
            const duplicate = owner && index >= 0 && nodes.slice(0, index).some(other =>
                other.comfyClass === "LLMGenerate"
                && getWidget(other, "sessions")?.value?.startsWith(owner + ":"));
            if (!owner || duplicate || ownerInEarlierWorkflow(owner)) {
                // Notify Comfy's change tracker so an isolated owner survives drafts and reload.
                const canvas = app.canvas;
                const notify = node.graph && app.graph === node.graph &&
                    typeof canvas?.emitBeforeChange === "function" &&
                    typeof canvas?.emitAfterChange === "function";
                if (notify) canvas.emitBeforeChange();
                try {
                    session.value = randomId() + ":" + randomId();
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
                names.set(item.id, counts.get(stamp) > 1 ? `${stamp} | ${item.id.split(":")[1]}` : stamp);
            }
        };
        const setOptions = () => {
            updateNames();
            selector.options.values = [newSession, ...entries.filter(item => item.saved).map(item => label(item.id))];
            selector.value = label(session.value);
        };
        const localEntry = id => ({ id, saved: false, updated_at: Number.MAX_SAFE_INTEGER });
        const selector = node.addWidget("combo", "session_menu", "", value => {
            if (!memory.value) return;
            if (value === newSession) {
                session.value = session.value.split(":")[0] + ":" + randomId();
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
            selector.value = label(session.value);
            refresh();
            node.setDirtyCanvas(true, true);
        }, { values: [], serialize: false });
        selector.computeSize = () => [0, memory.value ? 20 : -4];
        selector.type = memory.value ? "combo" : "hidden";
        selector.hidden = !memory.value;
        (selector.options ||= {}).hidden = !memory.value;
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
                const owner = selected.split(":")[0];
                entries = (data.sessions || []).filter(item => valid(item.id)
                    && item.id.startsWith(owner + ":")
                    && Number.isFinite(item.created_at) && item.created_at > 0 && item.created_at < 253402300800
                    && Number.isFinite(item.updated_at)).map(item => ({ ...item, saved: true }));
                if (!entries.some(item => item.id === selected)) {
                    entries.unshift(localEntry(selected));
                }
                entries.sort((a, b) => b.updated_at - a.updated_at || b.id.localeCompare(a.id));
                setOptions();
                node.setDirtyCanvas(true, true);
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
            if (!memory.value) return;
            const version = ++menuVersion;
            closeMenu();
            await refresh();
            if (version !== menuVersion || !memory.value || !node.graph) return;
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
                Object.assign(choose.style, { flex: "1", textAlign: "left", background: "transparent",
                                               color: "inherit", border: "0", cursor: "pointer" });
                choose.onclick = () => { close(); callback(); };
                row.append(choose);
                if (entry?.saved) {
                    const remove = document.createElement("button");
                    remove.type = "button";
                    remove.textContent = "×";
                    remove.title = "Delete session";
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
            if (!memory.value) return false;
            pointer.onClick = () => openMenu(pointer.eDown);
            return true;
        };
        const update = () => {
            if (memory.value) {
                ensureSession();
                if (!entries.some(item => item.id === session.value)) {
                    entries = [localEntry(session.value)];
                }
                setOptions();
                refresh();
            } else {
                ++refreshVersion;
                ++menuVersion;
                closeMenu();
            }
            const visible = memory.value === true;
            const wasVisible = selector.type === "combo";
            selector.type = visible ? "combo" : "hidden";
            selector.hidden = !visible;
            (selector.options ||= {}).hidden = !visible;
            if (visible !== wasVisible && node.size && node.setSize)
                node.setSize([node.size[0], node.size[1] + (visible ? 24 : -24)]);
            node.setDirtyCanvas(true, true);
        };
        const previous = memory.callback;
        memory.callback = function (...args) {
            const result = previous?.apply(this, args);
            update();
            return result;
        };
        const configured = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            setTimeout(update, 0);
            return result;
        };
        const executionEvents = ["execution_success", "execution_error", "execution_interrupted"];
        const refreshAfterExecution = () => { if (memory.value) refresh(); };
        for (const event of executionEvents) api.addEventListener?.(event, refreshAfterExecution);
        const removed = node.onRemoved;
        node.onRemoved = function (...args) {
            ++refreshVersion;
            ++menuVersion;
            closeMenu();
            for (const event of executionEvents) api.removeEventListener?.(event, refreshAfterExecution);
            return removed?.apply(this, args);
        };
        setTimeout(update, 0);
    },
});

}

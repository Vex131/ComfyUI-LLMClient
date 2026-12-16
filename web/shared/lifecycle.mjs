// One composed lifecycle callback per target/hook, preserving native return values.
// Before hooks run newest-first; after hooks run oldest-first, matching nested
// wrappers. If another extension replaces a hook, wrap that new hook rather
// than discarding it. No serialized node fields or global listeners are added.
const hooks = new WeakMap();

export function hookNode(node, name, { before, after }) {
    let byName = hooks.get(node);
    if (!byName) hooks.set(node, byName = new Map());
    let chain = byName.get(name);
    if (!chain || node[name] !== chain.wrapper) {
        const original = node[name];
        chain = { before: [], after: [] };
        const current = chain;
        chain.wrapper = function (...args) {
            for (let i = current.before.length - 1; i >= 0; i--)
                current.before[i].apply(this, args);
            const result = original?.apply(this, args);
            for (const fn of current.after) fn.apply(this, args);
            return result;
        };
        byName.set(name, chain);
        node[name] = chain.wrapper;
    }
    if (before) chain.before.push(before);
    if (after) chain.after.push(after);
}

// Comfy can rewrite the incoming widget/input arrays before calling onConfigure.
// Capture only the original serialized data; never change the native hook's args.
const configuring = new WeakMap();
export function captureConfiguration(node) {
    if (typeof node.configure !== 'function') return;
    const native = node.configure;
    node.configure = function(info, ...args) {
        const previous = configuring.get(this);
        if (info && typeof info === 'object') {
            const clone = value => value == null ? value : JSON.parse(JSON.stringify(value));
            configuring.set(this, { ...info, widgets_values: clone(info.widgets_values),
                widgets_values_named: clone(info.widgets_values_named), inputs: clone(info.inputs),
                outputs: clone(info.outputs), properties: clone(info.properties) });
        }
        try { return native.call(this, info, ...args); }
        finally {
            if (previous) configuring.set(this, previous);
            else configuring.delete(this);
        }
    };
}
export function originalConfiguration(node, info) {
    return configuring.get(node) || info;
}

// Avoid intermediate duplicate widget names on reactive widget arrays while
// moving fields. Preserve the same widget instances, callbacks and values.
export function reorderWidgets(node, names) {
    const widgets = node.widgets;
    if (!widgets?.length) return;
    const ordered = names.map(name => widgets.find(widget => widget.name === name)).filter(Boolean);
    const result = [...widgets];
    const slots = result.flatMap((widget, index) => ordered.includes(widget) ? [index] : []);
    slots.forEach((slot, index) => { result[slot] = ordered[index]; });
    if (result.every((widget, index) => widget === widgets[index])) return;
    let descriptor;
    for (let object = node; object && !descriptor; object = Object.getPrototypeOf(object))
        descriptor = Object.getOwnPropertyDescriptor(object, 'widgets');
    if (descriptor?.set) node.widgets = result;
    else widgets.splice(0, widgets.length, ...result);
}

// Serialize current schema values by name. No previous layout/version is interpreted.
// Capture before native configure can mutate the supplied serialized record.
export function installCurrentValues(node) {
    const widgets = (node.widgets || []).filter(w => w.name && w.serialize !== false && w.options?.serialize !== false);
    const byName = new Map(widgets.map(w => [w.name, w]));
    hookNode(node, "onConfigure", { after(info) {
        const saved = originalConfiguration(node, info)?.widgets_values_named;
        if (!saved || typeof saved !== "object" || Array.isArray(saved)) return;
        for (const [name, value] of Object.entries(saved)) {
            const widget = byName.get(name);
            if (widget && value !== undefined) widget.value = value;
        }
    } });
    hookNode(node, "onSerialize", { after(info) {
        if (!info) return;
        info.widgets_values_named = Object.fromEntries(widgets.map(w => [w.name, w.value]).filter(([, v]) => v !== undefined));
    } });
}

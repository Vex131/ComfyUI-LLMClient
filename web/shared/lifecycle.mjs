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

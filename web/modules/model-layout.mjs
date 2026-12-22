import { hookNode, originalConfiguration, reorderWidgets } from "../shared/lifecycle.mjs";
import { captureVisibility, linkedWidget, setVisible } from "../shared/visibility.mjs";

const specs = {
    temperature: [1, 0, 4], top_p: [1, 0, 1], top_k: [0, -1, 1000, true],
    min_p: [.05, 0, 1], repetition_penalty: [1, .01, 10],
    frequency_penalty: [0, -2, 2], presence_penalty: [0, -2, 2],
};
const names = Object.keys(specs);
const penalties = names.slice(4);
const flag = name => `${name}_use_provider_default`;
const old5 = ["temperature", "top_p", "top_k", "max_output_tokens", "timeout_seconds"];
const old13 = [...names.slice(0, 3), ...names.slice(3).flatMap(name => [flag(name), name]),
    "max_output_tokens", "timeout_seconds"];
const current = [...names.flatMap(name => [flag(name), name]), "max_output_tokens", "timeout_seconds"];

export function register(context) {
    context.registerFeature({ name: "LLMClient.ModelConfigLayout", nodeCreated(node) {
        const byName = new Map((node.widgets || []).map(widget => [widget.name, widget]));
        // Old hosts may not yet expose the new schema. Do not invent API inputs.
        if (!names.every(name => byName.has(name) && byName.has(flag(name))) ||
            typeof node.addCustomWidget !== "function") {
            reorderWidgets(node, old5);
            return;
        }
        reorderWidgets(node, current);
        for (const name of names.slice(0, 3)) {
            if (byName.get(flag(name)).value && byName.get(name).value === -1)
                byName.get(name).value = specs[name][0];
        }
        const originalDefaults = Object.fromEntries(current.map(name => [name, byName.get(name)?.value]));
        const hidden = names.flatMap(name => [byName.get(flag(name)), byName.get(name)]).map(captureVisibility);
        const rows = new Map();
        const socketProperty = "llmclient_sampling_inputs";
        const exposed = () => Array.isArray(node.properties?.[socketProperty])
            ? node.properties[socketProperty].filter(name => names.includes(name)) : [];
        let expanded = false;
        const redraw = () => {
            node.setDirtyCanvas?.(true, true);
            node.graph?.setDirtyCanvas?.(true, true);
        };
        const change = action => {
            node.graph?.beforeChange?.(node);
            try { action(); }
            finally {
                node.graph?.afterChange?.(node);
                node.graph?.change?.();
                redraw();
            }
        };
        const update = () => {
            for (const field of hidden) setVisible(field, false);
            for (const name of names) {
                const input = node.inputs?.find(input => input.name === name);
                const linked = linkedWidget(node, name);
                const socket = linked || exposed().includes(name);
                if (input) {
                    if (socket) input.widget = undefined;
                    else if (!input.widget) input.widget = { name };
                }
                if (linked) byName.get(flag(name)).value = false;
                setVisible(rows.get(name).visibility, !socket && (!penalties.includes(name) || expanded));
            }
            const size = node.computeSize?.();
            if (size && node.size) node.setSize?.([node.size[0], size[1]]);
            redraw();
        };
        const nativeStyle = () => {
            const lite = globalThis.LiteGraph;
            let theme;
            const css = (name, fallback) => {
                if (typeof document === "undefined" || typeof getComputedStyle !== "function")
                    return fallback;
                theme ??= getComputedStyle(document.documentElement);
                return theme?.getPropertyValue(name).trim() || fallback;
            };
            return {
                background: lite?.WIDGET_BGCOLOR || css("--comfy-input-bg", "#222"),
                outline: lite?.WIDGET_OUTLINE_COLOR || css("--border-color", "#666"),
                text: lite?.WIDGET_TEXT_COLOR || css("--input-text", "#ddd"),
                secondary: lite?.WIDGET_SECONDARY_TEXT_COLOR || css("--descrip-text", "#999"),
                fontSize: lite?.NODE_SUBTEXT_SIZE ?? 12,
                fontFamily: lite?.NODE_FONT || "Inter",
            };
        };
        const fitText = (ctx, text, maxWidth) => {
            text = String(text);
            if (!(maxWidth > 0)) return "";
            if (ctx.measureText(text).width <= maxWidth) return text;
            const ellipsis = "…";
            if (ctx.measureText(ellipsis).width > maxWidth) return "";
            let low = 0, high = text.length;
            while (low < high) {
                const mid = Math.ceil((low + high) / 2);
                if (ctx.measureText(text.slice(0, mid) + ellipsis).width <= maxWidth) low = mid;
                else high = mid - 1;
            }
            return low ? text.slice(0, low) + ellipsis : ellipsis;
        };
        const drawRow = (ctx, width, y, height, label, value, { arrows = false, expanded } = {}) => {
            const style = nativeStyle(), margin = 15;
            ctx.save();
            ctx.lineWidth = 1;
            ctx.strokeStyle = style.outline;
            ctx.fillStyle = style.background;
            ctx.textAlign = "left";
            ctx.beginPath();
            ctx.roundRect(margin, y, width - margin * 2, height, [height * 0.5]);
            ctx.fill();
            ctx.stroke();
            ctx.font = `normal ${style.fontSize}px ${style.fontFamily}`;
            ctx.textBaseline = "alphabetic";
            if (arrows) {
                const tip = margin + 6, inner = tip + 10;
                const arrow = (innerX, tipX) => {
                    ctx.beginPath();
                    ctx.moveTo(innerX, y + 5);
                    ctx.lineTo(tipX, y + height * 0.5);
                    ctx.lineTo(innerX, y + height - 5);
                    ctx.fill();
                };
                ctx.fillStyle = style.text;
                arrow(inner, tip);
                arrow(width - inner, width - tip);
            }
            if (expanded !== undefined) {
                ctx.fillStyle = style.text;
                ctx.beginPath();
                if (expanded) {
                    ctx.moveTo(margin + 6, y + 4);
                    ctx.lineTo(margin + 16, y + 4);
                    ctx.lineTo(margin + 11, y + height - 4);
                } else {
                    ctx.moveTo(margin + 6, y + 4);
                    ctx.lineTo(margin + 16, y + height * 0.5);
                    ctx.lineTo(margin + 6, y + height - 4);
                }
                ctx.fill();
            }
            const left = margin * 2 + 5, right = width - margin * 2 - 20;
            const available = right - left, gap = 5, baseline = y + height * 0.7;
            const labelWidth = ctx.measureText(label).width;
            const valueWidth = ctx.measureText(value).width;
            if (labelWidth + gap + valueWidth <= available) {
                ctx.fillStyle = style.secondary;
                ctx.textAlign = "left";
                ctx.fillText(label, left, baseline);
                ctx.fillStyle = style.text;
                ctx.textAlign = "right";
                ctx.fillText(value, right, baseline);
            } else {
                const cappedValue = Math.min(valueWidth, Math.max(available, 0));
                const labelArea = Math.max(available - gap - cappedValue, 0);
                ctx.fillStyle = style.secondary;
                ctx.textAlign = "left";
                const fittedLabel = fitText(ctx, label, labelArea);
                if (fittedLabel) ctx.fillText(fittedLabel, left, baseline);
                ctx.fillStyle = style.text;
                ctx.textAlign = "right";
                const fittedValue = fitText(ctx, value, cappedValue);
                if (fittedValue) ctx.fillText(fittedValue, right, baseline);
            }
            ctx.restore();
        };
        const disclosure = {
            name: "__sampling_penalties", type: "custom", serialize: false, options: { serialize: false },
            tooltip: "Show or hide repetition, frequency and presence penalties.",
            computeSize: width => [width, 20],
            draw(ctx, _node, width, y, height) {
                const count = penalties.filter(name => !byName.get(flag(name)).value).length;
                drawRow(ctx, width, y, height, "Penalties",
                    !expanded && count ? `${count} active` : "", { expanded });
            },
            mouse(event) {
                if (event.type !== "pointerdown" && event.type !== "mousedown") return false;
                expanded = !expanded;
                update();
                return true;
            },
        };
        node.addCustomWidget(disclosure);
        for (const name of names) {
            const number = byName.get(name), useDefault = byName.get(flag(name));
            const row = {
                name: `__sampling_${name}`, type: "custom", serialize: false, options: { serialize: false },
                tooltip: number.tooltip || `${name}: click Default to enter a value; click ↺ to restore Default.`,
                computeSize: width => [width, 20],
                draw(ctx, _node, width, y, height) {
                    drawRow(ctx, width, y, height, name,
                        useDefault.value ? "Default" : `${number.value}   ↺`, { arrows: true });
                },
                mouse(event, pos) {
                    if (event.type !== "pointerdown" && event.type !== "mousedown") return false;
                    if (!useDefault.value && pos[0] >= node.size[0] - 55) {
                        change(() => {
                            useDefault.value = true;
                            useDefault.callback?.(true);
                        });
                        return true;
                    }
                    context.app.canvas?.prompt(name, number.value, value => {
                        if (value == null || String(value).trim() === "") return;
                        const parsed = Number(value), [, min, max, integer] = specs[name];
                        if (!Number.isFinite(parsed) || parsed < min || parsed > max ||
                            (integer && !Number.isInteger(parsed))) return;
                        change(() => {
                            number.value = parsed;
                            number.callback?.(parsed);
                            if (useDefault.value) {
                                useDefault.value = false;
                                useDefault.callback?.(false);
                            }
                        });
                    }, event);
                    return true;
                },
            };
            node.addCustomWidget(row);
            rows.set(name, { widget: row, visibility: captureVisibility(row) });
        }
        reorderWidgets(node, [
            ...names.slice(0, 4).flatMap(name => [flag(name), name, rows.get(name).widget.name]),
            disclosure.name,
            ...penalties.flatMap(name => [flag(name), name, rows.get(name).widget.name]),
            "max_output_tokens", "timeout_seconds",
        ]);
        hookNode(node, "onConfigure", { after(info) {
            const saved = originalConfiguration(node, info) || {};
            const values = saved.widgets_values;
            const named = saved.widgets_values_named;
            const legacyOrder = Array.isArray(values) && values.length === 5 ? old5
                : Array.isArray(values) && values.length === 13 ? old13 : null;
            // Restore positional legacy records after native assignment, which can
            // otherwise land old values in newly inserted widgets.
            if (legacyOrder) {
                for (const [name, value] of Object.entries(originalDefaults)) {
                    if (byName.has(name)) byName.get(name).value = value;
                }
                legacyOrder.forEach((name, i) => { if (byName.has(name)) byName.get(name).value = values[i]; });
            } else if (Array.isArray(values) && values.length === current.length) {
                current.forEach((name, i) => { if (byName.has(name)) byName.get(name).value = values[i]; });
            }
            if (named && typeof named === "object") {
                for (const name of current) {
                    if (Object.hasOwn(named, name) && byName.has(name)) byName.get(name).value = named[name];
                }
            }
            for (const name of names.slice(0, 3)) {
                if ((legacyOrder || named) && !Object.hasOwn(named || {}, flag(name)) &&
                    (legacyOrder || Object.hasOwn(named, name))) {
                    const number = byName.get(name);
                    const isDefault = typeof number.value === "number" && number.value < 0;
                    byName.get(flag(name)).value = isDefault;
                    if (isDefault) number.value = specs[name][0];
                }
            }
            update();
        } });
        hookNode(node, "onConnectionsChange", { after: update });
        hookNode(node, "getExtraMenuOptions", { after(_canvas, options) {
            if (!Array.isArray(options)) return;
            options.push({
                content: "Sampling inputs",
                has_submenu: true,
                submenu: { options: names.map(name => {
                    const isExposed = exposed().includes(name);
                    const linked = linkedWidget(node, name);
                    return {
                        content: `${isExposed || linked ? "Use widget" : "Use input"}: ${name}`,
                        disabled: linked,
                        callback() {
                            change(() => {
                                node.properties ||= {};
                                const selected = new Set(exposed());
                                if (isExposed) selected.delete(name);
                                else selected.add(name);
                                node.properties[socketProperty] = [...selected];
                                update();
                            });
                        },
                    };
                }) },
            });
        } });
        update();
        // Initial native sizing includes long hidden schema labels. Saved widths
        // are applied later by configure and are never narrowed by update().
        const size = node.computeSize?.();
        if (size && node.size) node.setSize?.([Math.max(280, size[0]), size[1]]);
    } });
}

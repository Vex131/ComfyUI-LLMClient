// One visibility operation for canvas widgets and modern renderer widgets.
// Preserve the widget object/value and never delete a linked input.
export function captureVisibility(widget) {
    return { widget, type: widget.type, size: widget.computeSize,
        display: widget.element?.style?.display };
}

export function setVisible(field, visible) {
    const { widget } = field;
    if (widget.type?.startsWith('converted-widget')) return false;
    const changed = (widget.type !== 'hidden') !== visible;
    // Legacy canvas requires the hidden type; newer widgets additionally
    // synchronize visibility through the hidden/options setters.
    widget.type = visible ? field.type : 'hidden';
    if (!widget.options) widget.options = {};
    widget.options.hidden = !visible;
    // Some host versions expose a getter-only hidden property.
    const descriptor = (() => {
        for (let object = widget; object; object = Object.getPrototypeOf(object)) {
            const property = Object.getOwnPropertyDescriptor(object, 'hidden');
            if (property) return property;
        }
        return null;
    })();
    if (!descriptor || descriptor.set || descriptor.writable) widget.hidden = !visible;
    widget.computeSize = visible ? field.size : () => [0, -4];
    if (widget.element?.style) widget.element.style.display = visible ? field.display ?? '' : 'none';
    return changed;
}

export function linkedWidget(node, name) {
    return !!node.inputs?.some(input => (input.widget?.name || input.name) === name && input.link != null);
}

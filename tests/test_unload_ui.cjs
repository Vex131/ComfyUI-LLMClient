const { test } = require('node:test');
const assert = require('node:assert/strict');
const { register } = require('../web/modules/misc.mjs');

test('unload options depend on connected provider without changing legacy selection', async () => {
    const extensions = [];
    const queued = [];
    let profile = 'llamacpp';
    const mode = { name: 'mode', value: 'release_all', options: {} };
    const provider = { widgets: [{ name: 'base_url', value: 'http://example.test' }] };
    const node = { comfyClass: 'LLMUnload', widgets: [mode], inputs: [{ name: 'model', link: 1 }],
        graph: { links: { 1: { origin_id: 2 } }, getNodeById: () => provider } };
    register({ app: { registerExtension: x => extensions.push(x) },
        api: { fetchApi: async () => ({ ok: true, json: async () => ({ modes: profile === 'vllm'
            ? ['release_all', 'offload_vram_to_ram'] : ['release_all'] }) }) },
        getWidget: (n, name) => n?.widgets?.find(w => w.name === name),
        setTimeout: callback => queued.push(callback) });
    extensions.find(x => x.name === 'LLMClient.UnloadModes').nodeCreated(node);
    await queued.shift()();
    assert.deepEqual(mode.options.values, ['release_all']);
    profile = 'vllm'; node.onConnectionsChange(); await queued.shift()();
    assert.deepEqual(mode.options.values, ['release_all', 'offload_vram_to_ram']);
    mode.value = 'offload_vram_to_ram'; profile = 'llamacpp';
    node.onConnectionsChange(); await queued.shift()();
    assert.equal(mode.value, 'offload_vram_to_ram');
    mode.value = 'release_all'; mode.callback(); await queued.shift()();
    assert.deepEqual(mode.options.values, ['release_all']);
});

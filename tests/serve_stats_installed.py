"""Opt-in isolated installed ComfyUI host for paced, read-only tool acceptance."""
import argparse
import asyncio
from pathlib import Path
import sys

import run_workflow_http


def current_mappings(classes):
    import nodes
    from comfy_extras.nodes_video import CreateVideo

    CreateVideo.RELATIVE_PYTHON_MODULE = "comfy_extras.nodes_video"
    nodes.NODE_CLASS_MAPPINGS["CreateVideo"] = CreateVideo
    return original_mappings(classes)


original_mappings = run_workflow_http.acceptance_node_mappings
run_workflow_http.acceptance_node_mappings = current_mappings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-root", required=True, type=Path)
    parser.add_argument("--port", default=8190, type=int)
    args = parser.parse_args()
    # Reuse the maintained installed-host fixture with the current public catalog.
    run_workflow_http.EXPECTED_NODES.update(
        LLMDebugConfig="LLMDebugConfig", LLMVideoConfig="LLMVideoConfig")
    sys.argv = [sys.argv[0]]
    asyncio.run(run_workflow_http.serve(args.comfy_root.resolve(), args.port, execution_status=True))

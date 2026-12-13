"""Contract: the MCP server is declared only in the plugin manifest, so a session in this repo doesn't load it as a project server."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def test_manifest_declares_local_llm_server() -> None:
    manifest = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text())
    server = manifest["mcpServers"]["local-llm"]
    assert server["command"] == "uv"
    assert server["args"] == ["run", "--script", "${CLAUDE_PLUGIN_ROOT}/server/server.py"]
    assert server["env"] == {"REPO_ROOT": "${CLAUDE_PROJECT_DIR}"}


def test_no_root_mcp_json() -> None:
    assert not (REPO / ".mcp.json").exists()

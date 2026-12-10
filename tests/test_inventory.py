import json
import subprocess
import sys


def test_machine_inventory_detects_changed_prompt_hash(tmp_path):
    path = tmp_path / "inventory.json"
    command = [sys.executable, "scripts/ai_inventory.py", "--output", str(path)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    subprocess.run([*command, "--check"], check=True, capture_output=True, text=True)
    payload = json.loads(path.read_text())
    assert payload["chat"]["training_data"] == "unknown"
    assert payload["dependencies"]
    assert payload["documents"]
    payload["prompts"]["workflow"] = "0" * 64
    path.write_text(json.dumps(payload))
    changed = subprocess.run([*command, "--check"], check=False, capture_output=True, text=True)
    assert changed.returncode
    assert "устарел" in changed.stderr

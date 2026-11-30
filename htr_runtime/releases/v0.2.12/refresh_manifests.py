import hashlib
import json
from pathlib import Path

root = Path("/opt/vllm-htr")
bindings_path = root / "native-policy-bindings.json"
installed_path = root / "installed-files.json"

b = json.loads(bindings_path.read_text())
b = {k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in b}
bindings_path.write_text(json.dumps(b, indent=2, sort_keys=True) + "\n")

d = json.loads(installed_path.read_text())
d = {k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in d}
installed_path.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")

print(f"Manifests refreshed: {len(b)} bindings, {len(d)} installed")

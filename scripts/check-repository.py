"""Keep the Git backup limited to source, runtime configuration and tests."""
from pathlib import Path
import subprocess

files=subprocess.check_output(["git","ls-files","-z"],text=True).split("\0")
bad=[]
for name in filter(None,files):
    path=Path(name)
    if (path.parts[0] in {"models","data","runs","reports","results","experiments","output"} or path.name.startswith(".env")
        or path.suffix.lower() in {".bag",".mcap",".db3",".safetensors",".pt",".pth",".gguf",".mp4"}
        or path.stat().st_size>1_048_576):
        bad.append(name)
if bad:
    raise SystemExit("Unexpected tracked data: "+", ".join(bad))
print(f"PASS: {len(list(filter(None,files)))} tracked files; no large assets or credentials paths")

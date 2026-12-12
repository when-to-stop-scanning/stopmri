"""Records: one JSON line per slice and acquisition level."""
import gzip
import json
import math
from pathlib import Path

import pandas as pd


def write(path, records):
    """Write records to `path` in one step, so an interrupted run leaves no partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = [{k: None if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()} for r in records]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in clean))
    tmp.replace(path)


def read(path):
    """Records of a .jsonl or .jsonl.gz file, or of a run folder with one file per unit."""
    path = Path(path)
    files = [path] if path.is_file() else sorted((path / "units").glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no records under {path}")
    rows = []
    for file in files:
        with (gzip.open if file.suffix == ".gz" else open)(file, "rt") as f:
            rows += [json.loads(line) for line in f]
    return pd.DataFrame(rows).astype({"unit": str})

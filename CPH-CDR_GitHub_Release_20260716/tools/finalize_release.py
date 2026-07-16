"""Sanitize local metadata and regenerate the release manifest."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:\\")


def replacement(path: str) -> str:
    normalized = path.replace("\\", "/")
    for task in (1, 2, 3):
        if f"task{task}_protocol_v2/protocol.json" in normalized:
            return f"protocols/task{task}/protocol.json"
        if f"task{task}_protocol_v2/semantic_graph_train_only.pkl" in normalized:
            return f"data/processed/task{task}/semantic_graph_train_only.pkl (not included)"
        if f"task{task}_protocol_v2" in normalized and normalized.endswith("test_predictions.json"):
            return f"artifacts/predictions/task{task}/CPH-CDR.json"
    if normalized.endswith("semantic_graph.pkl"):
        return "data/processed/semantic_graph.pkl (not included)"
    if normalized.endswith("predictions/CPH-CDR.json"):
        return "artifacts/base_predictions/CPH-CDR.json (not included)"
    return f"LOCAL_PATH_OMITTED/{Path(normalized).name}"


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, str) and WINDOWS_ABSOLUTE.match(value):
        return replacement(value)
    return value


def sanitize_json_files():
    for path in ROOT.rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        sanitized = sanitize(data)
        path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False), encoding="utf8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest():
    manifest_path = ROOT / "release_manifest.json"
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == manifest_path or ".git" in path.parts:
            continue
        files.append({
            "path": path.relative_to(ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    manifest = {
        "release": ROOT.name,
        "file_count": len(files),
        "total_size_bytes": sum(item["size_bytes"] for item in files),
        "contains_raw_dataset": False,
        "contains_training_checkpoints": False,
        "contains_frozen_protocols": True,
        "contains_prediction_artifacts": True,
        "contains_k_sensitivity_pipeline": True,
        "contains_explainability_audit": True,
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    sanitize_json_files()
    write_manifest()

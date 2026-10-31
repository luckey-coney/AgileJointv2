"""Offline source-integrity audit; never imports models or changes files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Manifest path escapes project: {relative}")
    return path


def _record(root, relative, expected, matched, changed):
    path = _contained(root, relative)
    actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return {"path": relative, "expected_sha256": expected, "actual_sha256": actual,
            "status": "missing" if actual is None else matched if actual == expected else changed}


def audit_sources(root: Path) -> dict:
    root = root.resolve()
    manifest = json.loads((root / "upstream_sources.json").read_text(encoding="utf-8-sig"))
    upstream = []
    for category in ("sources", "reference_only_files"):
        for source in manifest.get(category, []):
            upstream.append(_record(root, source["vendored_path"], source["sha256"], "matched", "mismatch"))
    if not upstream:
        raise ValueError("No upstream source checksums found")
    original = json.loads((root / "reuse_manifest.json").read_text(encoding="utf-8-sig"))
    reuse = [_record(root, item["path"], item["sha256"], "reused", "modified")
             for item in original["files"]]
    return {"ok": all(item["status"] == "matched" for item in upstream)
                   and all(item["status"] != "missing" for item in reuse),
            "scope": "Offline bytes against recorded checksums; not a new online provenance verification.",
            "upstream": upstream, "reuse": reuse,
            "reuse_counts": {status: sum(item["status"] == status for item in reuse)
                             for status in ("reused", "modified", "missing")}}


def main(argv=None):
    parser = argparse.ArgumentParser(description="校验固定第三方源码，报告旧工程复用与本地改动")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="可选新报告路径，拒绝覆盖")
    args = parser.parse_args(argv)
    report = audit_sources(args.root)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

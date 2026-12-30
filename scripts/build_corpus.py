import json
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
for path in (str(ROOT), str(SCRIPT_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import corpus_generators as gen

CORPUS_DIR = ROOT / "corpus"
MANIFEST_PATH = CORPUS_DIR / "manifest.yaml"

REQUIRED_META = ("id", "category", "domain", "split", "tags", "origin", "validation")
VALID_SPLITS = {"train", "valid"}
VALID_VALIDATIONS = {"grader_full", "grader_cli_full", "grader_cli_short", "static"}
KIND_VALIDATION = {
    "generated_full": "grader_full",
    "generated_cli_full": "grader_cli_full",
    "generated_cli_short": "grader_cli_short",
    "markdown_pair": "static",
    "tool_messages": "static",
}
SECTION_KINDS = set(KIND_VALIDATION)

FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)

DOMAIN_FORBIDDEN = {
    "tool_file": re.compile(
        r"\b(?:watermark\w*|dct\w*|idctn|psnr|lenna|lena|jpeg|png|pillow|pil|"
        r"pixel\w*|image\w*|numpy|scipy|scikit|cv2)\b",
        re.I,
    ),
}


def _fail(message):
    raise SystemExit(f"corpus error: {message}")


def _resolve(rel):
    rel_path = pathlib.Path(rel)
    if rel_path.is_absolute():
        _fail(f"manifest path must be relative: {rel}")
    path = (CORPUS_DIR / rel_path).resolve()
    if not path.is_relative_to(CORPUS_DIR.resolve()):
        _fail(f"path escapes corpus directory: {rel}")
    if not path.is_file():
        _fail(f"missing corpus file: {rel}")
    return path


def _split_frontmatter(text, path):
    m = FRONTMATTER_RE.match(text)
    if not m:
        _fail(f"missing YAML frontmatter: {path}")
    meta = yaml.safe_load(m.group(1))
    if not isinstance(meta, dict):
        _fail(f"frontmatter must be a mapping: {path}")
    return meta, text[m.end():]


def load_markdown_pair(path):
    meta, body = _split_frontmatter(path.read_text(encoding="utf-8"), path)
    fields = {}
    for name in ("prompt", "answer"):
        start = f"<!-- corpus:{name}:start -->"
        end = f"<!-- corpus:{name}:end -->"
        if body.count(start) != 1 or body.count(end) != 1:
            _fail(f"{path}: expected exactly one {name} marker pair")
        i = body.index(start) + len(start)
        j = body.index(end, i)
        if j < i:
            _fail(f"{path}: malformed {name} markers")
        chunk = body[i:j]
        if chunk.startswith("\n"):
            chunk = chunk[1:]
        if chunk.endswith("\n"):
            chunk = chunk[:-1]
        fields[name] = chunk
    return meta, fields["prompt"], fields["answer"]


def load_yaml_mapping(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        _fail(f"YAML item must be a mapping: {path}")
    return data


def validate_meta(meta, section, kind, path):
    for key in REQUIRED_META:
        if key not in meta:
            _fail(f"{path}: missing metadata field {key!r}")
    for key in ("id", "category", "domain", "origin", "validation"):
        if not isinstance(meta[key], str) or not meta[key]:
            _fail(f"{path}: metadata {key!r} must be a non-empty string")
    if meta["split"] not in VALID_SPLITS:
        _fail(f"{path}: invalid split {meta['split']!r}")
    if meta["validation"] not in VALID_VALIDATIONS:
        _fail(f"{path}: invalid validation {meta['validation']!r}")
    if not isinstance(meta["tags"], list) or not all(isinstance(t, str) for t in meta["tags"]):
        _fail(f"{path}: tags must be a list of strings")
    if meta["domain"] != section["domain"]:
        _fail(f"{path}: domain {meta['domain']!r} != section domain {section['domain']!r}")
    expected = KIND_VALIDATION[kind]
    if meta["validation"] != expected:
        _fail(f"{path}: validation {meta['validation']!r} != {expected!r} for section kind {kind}")
    return meta


def _validate_params(params, required, path):
    if not isinstance(params, dict):
        _fail(f"{path}: params must be a mapping")
    for key in required:
        if key not in params:
            _fail(f"{path}: params missing {key!r}")


def validate_tool_messages(record, path):
    tools = record["tools"]
    messages = record["messages"]
    if not isinstance(tools, list) or not isinstance(messages, list) or not messages:
        _fail(f"{path}: tool record needs tools and messages lists")
    names = {t["function"]["name"] for t in tools}
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") not in {"user", "assistant", "tool"}:
            _fail(f"{path}: message {i} has invalid role")
        if "content" not in msg or not isinstance(msg["content"], str):
            _fail(f"{path}: message {i} needs string content")
        if msg["role"] == "assistant":
            for call in msg.get("tool_calls", []):
                if call.get("type") != "function":
                    _fail(f"{path}: message {i} tool call must be type function")
                fn = call.get("function", {})
                if fn.get("name") not in names:
                    _fail(f"{path}: message {i} unknown tool {fn.get('name')!r}")
                if not isinstance(fn.get("arguments"), dict):
                    _fail(f"{path}: message {i} tool arguments must be a mapping")


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _iter_strings(value)


def lint_domains(records):
    for meta, record in records:
        pattern = DOMAIN_FORBIDDEN.get(meta["domain"])
        if pattern is None:
            continue
        text = "\n".join(_iter_strings(record))
        hit = pattern.search(text)
        if hit:
            _fail(
                f"domain lint: {meta['id']} ({meta['domain']}) mentions forbidden term "
                f"{hit.group(0)!r}"
            )


def duplicate_checks(records):
    seen_records = {}
    prompt_owner = {}
    for meta, record in records:
        key = json.dumps(record, ensure_ascii=False, sort_keys=True)
        if key in seen_records:
            other = seen_records[key]
            if other["split"] != meta["split"]:
                _fail(f"train/valid overlap: {meta['id']} duplicates {other['id']}")
            _fail(f"duplicate example: {meta['id']} duplicates {other['id']}")
        seen_records[key] = meta

        messages = record.get("messages", [])
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        tool_key = json.dumps(record.get("tools", []), ensure_ascii=False, sort_keys=True)
        prompt_key = (user, tool_key)
        if prompt_key in prompt_owner:
            split, ident = prompt_owner[prompt_key]
            if split != meta["split"]:
                _fail(f"train/valid prompt overlap: {meta['id']} duplicates prompt from {ident}")
        else:
            prompt_owner[prompt_key] = (meta["split"], meta["id"])


def build_records():
    manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        _fail("manifest.yaml must be a version: 1 mapping")
    sections = manifest.get("sections")
    if not isinstance(sections, list) or not sections:
        _fail("manifest.yaml needs a non-empty sections list")

    records = []
    seen_ids = set()
    templates = {}
    schemas_cache = {}

    for section in sections:
        if not isinstance(section, dict):
            _fail("each manifest section must be a mapping")
        name = section.get("name")
        domain = section.get("domain")
        kind = section.get("kind")
        items = section.get("items")
        if not isinstance(name, str) or not name:
            _fail("section needs a name")
        if not isinstance(domain, str) or not domain:
            _fail(f"section {name}: needs a domain")
        if kind not in SECTION_KINDS:
            _fail(f"section {name}: unknown kind {kind!r}")
        if not isinstance(items, list) or not items:
            _fail(f"section {name}: needs a non-empty items list")

        template_text = None
        if kind.startswith("generated_"):
            template_rel = section.get("template")
            if not isinstance(template_rel, str):
                _fail(f"section {name}: missing template path")
            if template_rel not in templates:
                templates[template_rel] = _resolve(template_rel).read_text(encoding="utf-8")
            template_text = templates[template_rel]

        schemas = None
        if kind == "tool_messages":
            schemas_rel = section.get("schemas")
            if not isinstance(schemas_rel, str):
                _fail(f"section {name}: missing schemas path")
            if schemas_rel not in schemas_cache:
                tools = yaml.safe_load(_resolve(schemas_rel).read_text(encoding="utf-8"))
                if not isinstance(tools, list) or not tools:
                    _fail(f"{schemas_rel}: tool schemas must be a non-empty list")
                schemas_cache[schemas_rel] = tools
            schemas = schemas_cache[schemas_rel]

        for rel in items:
            path = _resolve(rel)
            if kind == "markdown_pair":
                meta, prompt, answer = load_markdown_pair(path)
                validate_meta(meta, section, kind, path)
                record = {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ]
                }
            elif kind == "tool_messages":
                data = load_yaml_mapping(path)
                meta = {k: data.get(k) for k in REQUIRED_META}
                validate_meta(meta, section, kind, path)
                if "messages" not in data:
                    _fail(f"{path}: missing messages")
                record = {"tools": schemas, "messages": data["messages"]}
                validate_tool_messages(record, path)
            else:
                item = load_yaml_mapping(path)
                meta = {k: item.get(k) for k in REQUIRED_META}
                validate_meta(meta, section, kind, path)
                params = item.get("params")
                if kind == "generated_full":
                    _validate_params(
                        params,
                        ("key", "delta", "payload_bytes", "psnr_min", "attacks", "images", "coef", "seed"),
                        path,
                    )
                    prompt, answer = gen.validate_full(item, template_text)
                    print(f"validated full  {meta['id']}")
                elif kind == "generated_cli_full":
                    _validate_params(
                        params,
                        ("key", "delta", "coef", "psnr_min", "seed_base"),
                        path,
                    )
                    prompt, answer = gen.validate_cli_full(item, template_text)
                    print(f"validated CLI full  {meta['id']}")
                elif kind == "generated_cli_short":
                    _validate_params(
                        params,
                        ("key", "delta", "coef", "psnr_min", "prompt"),
                        path,
                    )
                    prompt, answer = gen.validate_cli_short(item, template_text)
                    print(f"validated CLI short  {meta['id']}")
                else:
                    _fail(f"section {name}: unhandled kind {kind}")
                record = {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ]
                }

            if meta["id"] in seen_ids:
                _fail(f"duplicate id: {meta['id']}")
            seen_ids.add(meta["id"])
            records.append((meta, record))

    lint_domains(records)
    duplicate_checks(records)
    return records


def main():
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    records = build_records()
    train = [record for meta, record in records if meta["split"] == "train"]
    valid = [record for meta, record in records if meta["split"] == "valid"]

    for name, rows in (("train.jsonl", train), ("valid.jsonl", valid)):
        with (out / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out / name}: {len(rows)} examples")


if __name__ == "__main__":
    main()

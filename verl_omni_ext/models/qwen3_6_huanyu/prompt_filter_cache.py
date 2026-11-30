"""Cache only prompt-filter decisions; never cache media tensors or embeddings."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


def _json(value):
    from omegaconf import OmegaConf
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _paths(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _paths(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _paths(item)
    elif isinstance(value, str) and value.startswith("/"):
        yield value.split("::", 1)[0]


def decision_cache_path(context, dataframe):
    directory = context.config.get("huanyu_prompt_filter_cache_dir")
    if not directory:
        return None
    model = Path(context.processor.tokenizer.name_or_path).resolve()
    manifest = model / ".cache_complete.json"
    model_identity = (json.loads(manifest.read_text())["sha256"] if manifest.is_file() else
                      [(str(p.relative_to(model)), p.stat().st_size, p.stat().st_mtime_ns)
                       for p in sorted(model.rglob("*")) if p.is_file()])
    columns = [key for key in (context.image_key, context.video_key, context.audio_key)
               if key in dataframe.column_names]
    media = sorted(set(_paths(dataframe.select_columns(columns).to_list()))) if columns else []
    media_identity = []
    for name in media:
        try:
            stat = Path(name).stat()
            media_identity.append((name, stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            media_identity.append((name, None, None))
    root = Path(__file__).resolve().parent
    sources = [root / "dataset.py", root / "processor.py", Path(__file__),
               root / "video_decode.py", root / "video_frontend.py", root / "audio_chunking.py"]
    semantics = {key: getattr(context, key) for key in (
        "max_prompt_length", "prompt_key", "image_key", "video_key", "audio_key",
        "image_patch_size", "mm_processor_kwargs", "apply_chat_template_kwargs", "tool_schemas")}
    contract = dict(input=dataframe._fingerprint, rows=len(dataframe), model=model_identity,
                    media=media_identity, semantics=semantics,
                    video_env={k: v for k, v in os.environ.items()
                               if k.startswith("MINICPMO_VIDEO_") or k == "MINICPMO_USE_AUDIO_IN_VIDEO"},
                    sources=[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources])
    digest = hashlib.sha256(_json(contract).encode()).hexdigest()
    return Path(directory) / f"{digest}.json"


def read_decisions(path, rows):
    if path is None or not path.exists():
        return None
    payload = json.loads(path.read_text())
    statuses = payload["statuses"]
    digest = hashlib.sha256(_json(statuses).encode()).hexdigest()
    if len(statuses) != rows or digest != payload["sha256"]:
        raise ValueError(f"Corrupt Huanyu prompt-filter decisions: {path}")
    return statuses


def write_decisions(path, statuses):
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(statuses=statuses, sha256=hashlib.sha256(_json(statuses).encode()).hexdigest())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temporary = handle.name
            handle.write(_json(payload) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)

"""Lazy materialization for audio references stored outside an SSTable."""

from __future__ import annotations

import io
import os
import tarfile
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


class ExternalAudioReference(BaseModel):
    """Location of one AudioContent placeholder in a serialized train unit."""

    conversation_index: int = Field(ge=0)
    content_index: int = Field(ge=0)
    absolute_path: str
    relative_path: str
    archive_key: Optional[str] = None
    source_path: Optional[str] = None


def _configured_root(audio_root: Optional[str]) -> Optional[Path]:
    value = (audio_root or "").strip() or os.environ.get("AL_AUDIO_ROOT", "").strip()
    return Path(value).expanduser() if value else None


def resolve_audio_path(reference: ExternalAudioReference, audio_root: Optional[str]) -> Path:
    """Resolve absolute first, then ``audio_root/relative_path``."""

    absolute = Path(reference.absolute_path).expanduser()
    if absolute.is_file():
        return absolute

    root = _configured_root(audio_root)
    if root is not None:
        relative = Path(reference.relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe external audio relative path: {relative}")
        candidate = root / relative
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "external audio is missing: "
        f"absolute={reference.absolute_path!r}, relative={reference.relative_path!r}, "
        f"audio_root={str(root) if root else None!r}"
    )


def _audio_array_to_wav(audio: Any, sample_rate: int) -> bytes:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("soundfile is required to decode external archive audio") from exc
    output = io.BytesIO()
    sf.write(output, audio, int(sample_rate), format="WAV", subtype="PCM_16")
    return output.getvalue()


def _read_zarr_zip(path: Path, key: str) -> bytes:
    try:
        import zarr
        try:
            from zarr.storage import ZipStore
        except ImportError:
            from zarr import ZipStore
    except ImportError as exc:
        raise RuntimeError(
            "zarr is required to read .zarr.zip external audio; install the same "
            "zarr/numcodecs versions used by the existing AL loader"
        ) from exc

    candidates = (
        [key, key[:-4]]
        if key.endswith(".wav")
        else [key + ".wav", key]
    )
    with ZipStore(str(path), mode="r") as store:
        root = zarr.open_group(store=store, mode="r")
        selected = next((candidate for candidate in candidates if candidate in root), None)
        if selected is None:
            raise KeyError(f"audio key {key!r} is absent from {path}")
        group = root[selected]
        audio = group["audio"][:]
        sample_rate = int(group["sample_rate"][0])
    return _audio_array_to_wav(audio, sample_rate)


def _read_tar(path: Path, key: str) -> bytes:
    candidates = [key]
    if not key.endswith(".wav"):
        candidates.append(key + ".wav")
    with tarfile.open(path, mode="r:*") as archive:
        names = set(archive.getnames())
        selected = next((name for name in candidates if name in names), None)
        if selected is None:
            by_basename = {
                Path(name).name: name for name in names if Path(name).name in candidates
            }
            selected = next((by_basename[name] for name in candidates if name in by_basename), None)
        if selected is None:
            raise KeyError(f"audio key {key!r} is absent from {path}")
        handle = archive.extractfile(selected)
        if handle is None:
            raise RuntimeError(f"cannot read tar member {selected!r} from {path}")
        return handle.read()


def read_external_audio(reference: ExternalAudioReference, audio_root: Optional[str]) -> bytes:
    path = resolve_audio_path(reference, audio_root)
    key = reference.archive_key
    lower = path.name.lower()
    if lower.endswith(".zarr.zip"):
        if not key:
            raise ValueError(f"archive_key is required for {path}")
        return _read_zarr_zip(path, key)
    if tarfile.is_tarfile(path):
        if not key:
            raise ValueError(f"archive_key is required for {path}")
        return _read_tar(path, key)
    if key:
        raise ValueError(f"archive_key was provided for direct audio file {path}")
    return path.read_bytes()


def materialize_external_audio(
    train_unit: Any,
    references: list[ExternalAudioReference],
    audio_root: Optional[str],
) -> Any:
    """Replace referenced AudioContent placeholders after rank/row selection."""

    conversations = getattr(train_unit, "conversations", None)
    if conversations is None:
        raise TypeError(
            f"external audio requires a train unit with conversations, got {type(train_unit)}"
        )
    for reference in references:
        try:
            content = conversations[reference.conversation_index].content[
                reference.content_index
            ]
        except (IndexError, AttributeError) as exc:
            raise IndexError(f"invalid external audio position: {reference}") from exc
        if getattr(content, "type", None) != "audio":
            raise TypeError(f"external audio position does not point to AudioContent: {reference}")
        content.audio_buffer = read_external_audio(reference, audio_root)
    return train_unit

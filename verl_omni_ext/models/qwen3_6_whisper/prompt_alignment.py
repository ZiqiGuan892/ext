"""Route pre-expanded images through vLLM's native multimodal updates."""
from .geometry import IMAGE_PLACEHOLDER, IMAGE_TOKEN_ID


def find_preexpanded_placeholders(processor, prompt_ids, mm_prompt_updates):
    """Retain native metadata when every media item is already expanded."""
    if not mm_prompt_updates or not hasattr(processor, "_find_mm_placeholders"):
        return None
    spans = processor._find_mm_placeholders(prompt_ids, mm_prompt_updates)
    if not all(len(spans.get(modality, [])) == len(items)
               for modality, items in mm_prompt_updates.items()):
        return None
    if "image" in mm_prompt_updates:
        if sum(p.length for p in spans.get("image", [])) != prompt_ids.count(IMAGE_TOKEN_ID):
            return None
    return spans


def compact_image_spans(processor, prompt_ids, mm_prompt_updates):
    """Use the engine's per-item lengths, including for adjacent images.

    Replacing each N-pad span by its compact template placeholder lets the
    original update code expand images and compact audio in the same request.
    Its PlaceholderFeaturesInfo (including embedding masks) remains authoritative.
    """
    updates = mm_prompt_updates.get("image") if hasattr(mm_prompt_updates, "get") else None
    if not updates or not hasattr(processor, "_find_mm_placeholders"):
        return prompt_ids
    spans = processor._find_mm_placeholders(prompt_ids, {"image": updates}).get("image", [])
    if len(spans) != len(updates):
        return prompt_ids
    if sum(p.length for p in spans) != prompt_ids.count(IMAGE_TOKEN_ID):
        return prompt_ids
    for span in spans:
        if any(t != IMAGE_TOKEN_ID for t in prompt_ids[span.start_idx:span.start_idx + span.length]):
            return prompt_ids
    compact = processor.info.get_tokenizer().encode(IMAGE_PLACEHOLDER, add_special_tokens=False)
    result = list(prompt_ids)
    for span in sorted(spans, key=lambda p: p.start_idx, reverse=True):
        result[span.start_idx:span.start_idx + span.length] = compact
    return result

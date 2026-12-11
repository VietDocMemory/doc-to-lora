from math import ceil


def chunk_counts(length, limit, max_chunks, prefix_len, suffix_len):
    """Return feasible chunk counts for an already chat-templated context."""
    affix_len = prefix_len + suffix_len
    payload = length - affix_len
    capacity = limit - affix_len
    if payload <= 0 or capacity <= 0:
        return [1] if 0 < length <= limit else []
    minimum = max(1, ceil(payload / capacity))
    return list(range(minimum, min(max_chunks, payload) + 1))


def split_context(ids, count, prefix, suffix):
    if count == 1:
        return [ids]
    if ids[:len(prefix)] != prefix or ids[-len(suffix):] != suffix:
        raise ValueError("Unexpected context chat template affixes")
    payload = ids[len(prefix):-len(suffix)]
    width, extra = divmod(len(payload), count)
    chunks = []
    start = 0
    for index in range(count):
        end = start + width + (index < extra)
        chunks.append(prefix + payload[start:end] + suffix)
        start = end
    return chunks

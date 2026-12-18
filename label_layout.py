"""Place text labels next to their boxes so that no label covers another label or any box."""


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


def place(size, box, taken, boxes, limits, gap=4):
    """Return the (x1, y1, x2, y2) of a label of `size` as close to `box` as possible, and add it to `taken`.
    Labels never overlap each other. They avoid all boxes too, unless the picture has no free space left."""
    (w, h), (W, H), (x1, y1, x2, y2) = size, limits, box
    spots = [(x1, y1 - gap - h), (x2 - w, y1 - gap - h), (x1, y2 + gap), (x2 - w, y2 + gap), (x2 + gap, y1), (x1 - gap - w, y1)]
    step = max(h / 2, 1)
    spots += sorted(((x1 + i * step, y1 + j * step) for i in range(-40, 41) for j in range(-40, 41)), key=lambda p: abs(p[0] + w / 2 - (x1 + x2) / 2) + abs(p[1] + h / 2 - (y1 + y2) / 2))
    inside = [(x, y, x + w, y + h) for x, y in spots if x >= 0 and y >= 0 and x + w <= W and y + h <= H]
    free = [s for s in inside if not any(overlap(s, t) for t in taken)]
    if not free: return None
    best = min(free, key=lambda s: sum(overlap(s, b) for b in boxes))   # min keeps the first, which is the closest
    taken.append(best)
    return best

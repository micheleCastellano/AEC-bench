"""Overlay of a predicted graph on its floor plan (PNG), for visual inspection of the predictions.

Rooms are drawn as semi-transparent filled boxes, items as outlined boxes, edges as lines between the box
centers (one color per edge class); every node is labelled with its class and confidence.
"""
import colorsys
import os

from PIL import Image, ImageDraw, ImageFont

from .preprocess import load_rgb

EDGE_COLORS = {'connected_to': (0, 120, 255), 'contains': (0, 170, 60)}
DEFAULT_EDGE_COLOR = (255, 0, 255)


def class_color(k, n):
    """Distinct saturated color of the 1-based class ``k`` out of ``n``."""
    r, g, b = colorsys.hsv_to_rgb(((k - 1) * 0.618034) % 1.0, 0.85, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_graph(image, graph, node_classes, room_classes, edge_classes, show_scores=True):
    """Return ``image`` (PIL) with ``graph`` drawn on top; the graph is in pixels of ``image``
    (``boxes`` xyxy, ``labels`` 1-based, ``edges`` (i, j, cls), optional ``scores``/``edge_scores``)."""
    base = image.convert('RGBA')
    w, h = base.size
    lw = max(2, round(max(w, h) / 600))
    font = _font(max(10, round(max(w, h) / 110)))
    boxes, labels = graph['boxes'], graph['labels']
    scores = graph.get('scores')
    is_room = [node_classes[int(c) - 1] in room_classes for c in labels]

    fill = Image.new('RGBA', base.size, (0, 0, 0, 0))
    fd = ImageDraw.Draw(fill)
    for box, c, room in zip(boxes, labels, is_room):
        if room:
            fd.rectangle([float(v) for v in box], fill=class_color(int(c), len(node_classes)) + (50,))
    out = Image.alpha_composite(base, fill)

    d = ImageDraw.Draw(out)
    for box, c, room in zip(boxes, labels, is_room):
        d.rectangle([float(v) for v in box], outline=class_color(int(c), len(node_classes)) + (255,),
                    width=lw * (2 if room else 1))
    centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
    for i, j, c in graph['edges']:
        color = EDGE_COLORS.get(edge_classes[int(c) - 1], DEFAULT_EDGE_COLOR)
        d.line([centers[int(i)], centers[int(j)]], fill=color + (255,), width=lw)
    for (cx, cy) in centers:
        r = lw * 1.5
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(0, 0, 0, 255))
    for n, (box, c, room) in enumerate(zip(boxes, labels, is_room)):
        text = node_classes[int(c) - 1] + (f' {float(scores[n]):.2f}' if show_scores and scores is not None else '')
        x, y = float(box[0]) + lw, float(box[1]) + lw
        if not room:  # items: label above the box, so that small boxes stay visible
            y = max(0.0, float(box[1]) - font.size - 2 * lw)
        tb = d.textbbox((x, y), text, font=font)
        d.rectangle(tb, fill=(255, 255, 255, 200))
        d.text((x, y), text, fill=class_color(int(c), len(node_classes)) + (255,), font=font)

    legend = [(name, color) for name, color in EDGE_COLORS.items() if name in edge_classes]
    y = lw
    for name, color in legend:
        tb = d.textbbox((w - lw, y), name, font=font, anchor='ra')
        d.rectangle((tb[0] - 4 * lw - 20, tb[1] - lw, tb[2] + lw, tb[3] + lw), fill=(255, 255, 255, 220))
        d.line([(tb[0] - 4 * lw - 16, (tb[1] + tb[3]) / 2), (tb[0] - 2 * lw, (tb[1] + tb[3]) / 2)],
               fill=color + (255,), width=lw)
        d.text((w - lw, y), name, fill=color + (255,), font=font, anchor='ra')
        y = tb[3] + 2 * lw
    return out.convert('RGB')


def sample_image(dataset, sample):
    """Original image of a sample (``meta['images']``) or, if missing, the stored letterboxed image cropped
    and resized back to the original size."""
    path = os.path.join(dataset.meta.get('images', ''), sample['image'])
    if os.path.exists(path):
        return load_rgb(path)
    w, h = sample['size']
    s = sample['scale']
    with Image.open(os.path.join(dataset.root, sample['file'])) as stored:
        return stored.convert('RGB').crop((0, 0, round(w * s), round(h * s))).resize((w, h), Image.Resampling.BILINEAR)

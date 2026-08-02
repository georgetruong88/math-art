"""Persist rendered pieces (PNG + JSON metadata) to a gallery/exports dir."""

import datetime
import itertools
import json
import os

import pygame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GALLERY_DIR = os.path.join(BASE_DIR, "gallery")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")

_counter = itertools.count()


def _timestamp():
    # microseconds + a per-process counter guarantee uniqueness even when two
    # pieces are saved within the same millisecond.
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-{next(_counter):04d}"


def ensure_dirs():
    os.makedirs(GALLERY_DIR, exist_ok=True)
    os.makedirs(EXPORTS_DIR, exist_ok=True)


def save_to_gallery(surface, metadata):
    """Save a pygame Surface + its generating metadata dict to the gallery.
    Returns (png_path, json_path)."""
    ensure_dirs()
    stamp = _timestamp()
    png_path = os.path.join(GALLERY_DIR, f"{stamp}.png")
    json_path = os.path.join(GALLERY_DIR, f"{stamp}.json")
    pygame.image.save(surface, png_path)
    meta = dict(metadata)
    meta["timestamp"] = stamp
    meta["png"] = os.path.basename(png_path)
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    return png_path, json_path


def export_image(surface, prefix="export"):
    ensure_dirs()
    stamp = _timestamp()
    path = os.path.join(EXPORTS_DIR, f"{prefix}-{stamp}.png")
    pygame.image.save(surface, path)
    return path


def list_gallery():
    """Return metadata dicts (newest first), each with a resolved 'png_path'."""
    ensure_dirs()
    entries = []
    for name in os.listdir(GALLERY_DIR):
        if not name.endswith(".json"):
            continue
        json_path = os.path.join(GALLERY_DIR, name)
        try:
            with open(json_path) as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        meta["json_path"] = json_path
        meta["png_path"] = os.path.join(GALLERY_DIR, meta.get("png", ""))
        entries.append(meta)
    entries.sort(key=lambda m: m.get("timestamp", ""), reverse=True)
    return entries


def delete_entry(meta):
    for key in ("json_path", "png_path"):
        path = meta.get(key)
        if path and os.path.exists(path):
            os.remove(path)

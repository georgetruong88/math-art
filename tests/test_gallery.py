import os

import pygame
import pytest

import gallery


@pytest.fixture()
def temp_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(gallery, "GALLERY_DIR", str(tmp_path / "gallery"))
    monkeypatch.setattr(gallery, "EXPORTS_DIR", str(tmp_path / "exports"))
    pygame.init()
    yield
    pygame.quit()


def _surface():
    return pygame.Surface((16, 12))


def test_save_and_list_round_trip(temp_gallery):
    png_path, json_path = gallery.save_to_gallery(_surface(), {"engine": "curve", "preset": "rose"})
    assert os.path.exists(png_path)
    assert os.path.exists(json_path)

    entries = gallery.list_gallery()
    assert len(entries) == 1
    assert entries[0]["engine"] == "curve"
    assert entries[0]["preset"] == "rose"
    assert os.path.exists(entries[0]["png_path"])


def test_list_gallery_newest_first(temp_gallery):
    gallery.save_to_gallery(_surface(), {"engine": "curve", "preset": "a"})
    gallery.save_to_gallery(_surface(), {"engine": "curve", "preset": "b"})
    entries = gallery.list_gallery()
    assert len(entries) == 2
    assert entries[0]["timestamp"] >= entries[1]["timestamp"]


def test_delete_entry_removes_files(temp_gallery):
    gallery.save_to_gallery(_surface(), {"engine": "fractal", "preset": "mandelbrot"})
    entries = gallery.list_gallery()
    gallery.delete_entry(entries[0])
    assert gallery.list_gallery() == []


def test_export_image(temp_gallery):
    path = gallery.export_image(_surface(), prefix="curve-rose")
    assert os.path.exists(path)
    assert "curve-rose" in os.path.basename(path)

import pygame
import pytest

from main import App


@pytest.fixture()
def app():
    return App()


def test_formula_caption_none_for_curve_engine(app):
    app.switch_engine(0)  # curve
    app.step(1 / 60)
    assert app._formula_caption() is None


def test_formula_caption_none_for_photo_with_no_image_loaded(app):
    from main import ENGINES
    app.switch_engine(ENGINES.index("photo"))
    app.step(1 / 60)
    assert app._formula_caption() is None


def test_formula_caption_present_for_identity(app):
    from main import ENGINES
    app.switch_engine(ENGINES.index("identity"))
    app.step(1 / 60)
    caption = app._formula_caption()
    assert caption is not None
    title, text = caption
    assert "Math Art Generator" in title
    assert len(text) > 0


def test_wrap_text_respects_max_width(app):
    font = pygame.font.SysFont("monospace", 14)
    long_text = "word " * 40
    wrapped = app._wrap_text(long_text.strip(), font, max_width=200)
    assert len(wrapped) > 1
    for line in wrapped:
        assert font.size(line)[0] <= 200 or len(line.split()) <= 1


def test_wrap_text_preserves_newlines_as_separate_lines():
    app = App()
    font = pygame.font.SysFont("monospace", 14)
    wrapped = app._wrap_text("line one\nline two", font, max_width=1000)
    assert wrapped == ["line one", "line two"]


def test_compose_with_caption_is_taller_than_artwork(app):
    artwork = pygame.Surface((200, 150))
    artwork.fill((10, 10, 10))
    combined = app._compose_with_caption(artwork, "Test Title", "some formula text\nmore detail")
    assert combined.get_width() == 200
    assert combined.get_height() > 150


def test_compose_with_caption_preserves_artwork_pixels(app):
    artwork = pygame.Surface((100, 80))
    artwork.fill((200, 30, 30))
    combined = app._compose_with_caption(artwork, "T", "formula")
    assert tuple(combined.get_at((5, 5)))[:3] == (200, 30, 30)


def test_export_current_composes_caption_for_identity(app, monkeypatch, tmp_path):
    import gallery
    from main import ENGINES
    monkeypatch.setattr(gallery, "GALLERY_DIR", str(tmp_path / "gallery"))
    monkeypatch.setattr(gallery, "EXPORTS_DIR", str(tmp_path / "exports"))

    app.switch_engine(ENGINES.index("identity"))
    app.step(1 / 60)
    app.export_current()

    exported = list((tmp_path / "exports").glob("*.png"))
    assert len(exported) == 1
    img = pygame.image.load(str(exported[0]))
    assert img.get_height() > app.render_high_quality().get_height()

    formula_files = list((tmp_path / "exports").glob("*.formula.txt"))
    assert len(formula_files) == 1

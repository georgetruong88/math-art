import pytest

from main import App


@pytest.fixture()
def app():
    return App()


def _to_custom(app):
    state = app.state
    state.preset_idx = state.preset_list.index("custom")
    return state


def test_default_custom_has_one_equation(app):
    app.switch_engine(0)
    _to_custom(app)
    assert len(app.custom_exprs["curve"]["equations"]) == 1
    app.mark_dirty()
    app.step(1 / 60)
    raw = app.compute_raw()
    assert raw["kind"] == "curve_multi"
    assert len(raw["series"]) == 1


def test_add_equation_appends_and_selects_it(app):
    app.switch_engine(0)
    _to_custom(app)
    app.add_curve_equation()
    assert app.editing
    app.edit_fields[0][1].text = "2*cos(t)"
    app.edit_fields[1][1].text = "sin(3*t)"
    app.submit_edit()
    eqs = app.custom_exprs["curve"]["equations"]
    assert len(eqs) == 2
    assert app.custom_exprs["curve"]["selected"] == 1
    assert eqs[1]["x_expr"] == "2*cos(t)"


def test_invalid_equation_is_rejected_and_not_added(app):
    app.switch_engine(0)
    _to_custom(app)
    before = len(app.custom_exprs["curve"]["equations"])
    app.add_curve_equation()
    app.edit_fields[0][1].text = "import os"
    app.edit_fields[1][1].text = "sin(t)"
    app.submit_edit()
    assert app.editing, "should still be editing after a rejected expression"
    assert app.edit_fields[0][1].error
    app.cancel_edit()
    assert len(app.custom_exprs["curve"]["equations"]) == before


def test_visibility_toggle_excludes_from_render(app):
    app.switch_engine(0)
    _to_custom(app)
    app.toggle_curve_equation_visibility()
    assert app.custom_exprs["curve"]["equations"][0]["visible"] is False
    app.mark_dirty()
    app.step(1 / 60)
    assert app.compute_raw()["series"] == []


def test_editing_selected_updates_in_place(app):
    app.switch_engine(0)
    _to_custom(app)
    app.start_edit()
    assert app._editing_eq_index == 0
    app.edit_fields[0][1].text = "9*cos(t)"
    app.edit_fields[1][1].text = "9*sin(t)"
    app.submit_edit()
    eqs = app.custom_exprs["curve"]["equations"]
    assert len(eqs) == 1
    assert eqs[0]["x_expr"] == "9*cos(t)"


def test_delete_shrinks_list_and_clamps_selection(app):
    app.switch_engine(0)
    _to_custom(app)
    app.add_curve_equation()
    app.edit_fields[0][1].text = "cos(t)"
    app.edit_fields[1][1].text = "sin(t)"
    app.submit_edit()
    assert len(app.custom_exprs["curve"]["equations"]) == 2
    app.delete_curve_equation()
    assert len(app.custom_exprs["curve"]["equations"]) == 1
    assert app.custom_exprs["curve"]["selected"] == 0
    app.delete_curve_equation()
    assert app.custom_exprs["curve"]["equations"] == []
    app.mark_dirty()
    app.step(1 / 60)
    assert app.compute_raw()["series"] == []
    assert app.rendered_surface is not None  # empty-state message, not a crash


def test_gallery_round_trip_preserves_equation_list(app, monkeypatch, tmp_path):
    import gallery
    monkeypatch.setattr(gallery, "GALLERY_DIR", str(tmp_path / "gallery"))
    monkeypatch.setattr(gallery, "EXPORTS_DIR", str(tmp_path / "exports"))

    app.switch_engine(0)
    _to_custom(app)
    app.custom_exprs["curve"]["equations"][0] = {
        "x_expr": "cos(t)", "y_expr": "sin(2*t)", "visible": True,
    }
    app.mark_dirty()
    app.step(1 / 60)
    app.save_current()

    app.open_gallery()
    entry = app.gallery_entries[0]
    app.custom_exprs["curve"] = {"equations": [], "selected": 0}
    app.load_gallery_entry(entry)
    restored = app.custom_exprs["curve"]["equations"]
    assert len(restored) == 1
    assert restored[0]["x_expr"] == "cos(t)"

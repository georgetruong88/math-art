import time

import pytest

from main import App


@pytest.fixture()
def app():
    return App()


def test_first_dirty_recompute_fires_immediately(app):
    calls = []
    orig = app.compute_raw
    app.compute_raw = lambda: (calls.append(1), orig())[1]
    app.mark_dirty()
    app.step(1 / 60)
    assert len(calls) == 1


def test_rapid_dirty_changes_are_debounced(app):
    calls = []
    orig = app.compute_raw
    app.compute_raw = lambda: (calls.append(1), orig())[1]

    app.mark_dirty()
    app.step(1 / 60)
    assert len(calls) == 1  # first call always fires (throttle window starts at 0)

    # simulate rapid repeated key presses well within the throttle window
    for _ in range(5):
        app.mark_dirty()
        app.step(1 / 60)
    assert len(calls) == 1, "recompute should be debounced, not fired on every tick"
    assert app.dirty, "the pending change should still be marked dirty"


def test_debounced_change_eventually_applies(app):
    calls = []
    orig = app.compute_raw
    app.compute_raw = lambda: (calls.append(1), orig())[1]

    app.mark_dirty()
    app.step(1 / 60)
    assert len(calls) == 1

    app.mark_dirty()
    app.step(1 / 60)
    assert len(calls) == 1  # throttled

    time.sleep(0.12)
    app.step(1 / 60)
    assert len(calls) == 2, "once the throttle window passes, the pending change should apply"
    assert not app.dirty

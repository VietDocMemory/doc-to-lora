from types import SimpleNamespace
import sys

import pytest

STATE = SimpleNamespace(global_step=3, is_world_process_zero=True)


@pytest.mark.parametrize("logs", [{"grad_norm": float("nan")}, {"loss": float("inf")}])
def test_guard_stops_on_non_finite_values(logs):
    from scripts.vi_meta.reporting import FiniteGuard
    FiniteGuard().on_log(None, STATE, None, logs={"loss": 1., "grad_norm": 2.})
    with pytest.raises(RuntimeError, match="step 3"):
        FiniteGuard().on_log(None, STATE, None, logs=logs)


def test_trackio_is_private_and_receives_metrics(monkeypatch):
    from scripts.vi_meta.reporting import TrackioCallback
    calls = []
    fake = SimpleNamespace(init=lambda **k: calls.append(k), finish=lambda: calls.append("end"),
                           log=lambda m, step: calls.append((m, step)))
    monkeypatch.setitem(sys.modules, "trackio", fake)
    monkeypatch.delenv("TRACKIO_SPACE_ID", raising=False)
    cb = TrackioCallback("run", dict(lr=1e-5, hub_token="secret", output_dir="C:/x", _n_gpu=1))
    cb.on_train_begin(None, STATE, None)
    cb.on_log(None, STATE, None, logs={"loss": 1., "note": "x"})
    cb.on_train_end(None, STATE, None)
    assert calls[0]["private"] and calls[0]["space_id"] is None and calls[0]["config"] == {"lr": 1e-5}
    assert calls[1:] == [({"loss": 1.}, 3), "end"]


def test_other_ranks_do_not_log():
    from scripts.vi_meta.reporting import TrackioCallback
    cb = TrackioCallback("run", {})
    cb.on_train_begin(None, SimpleNamespace(global_step=0, is_world_process_zero=False), None)
    cb.on_log(None, STATE, None, logs={"loss": 1.})
    assert cb.run is None

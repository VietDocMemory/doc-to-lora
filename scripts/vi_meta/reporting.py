"""Trackio logging and a stop on non-finite training values."""
import math
import os

from transformers import TrainerCallback


def pop_trackio(report_to):
    names = [report_to] if isinstance(report_to, str) else list(report_to or [])
    return [n for n in names if n != "trackio"], "trackio" in names


class FiniteGuard(TrainerCallback):
    """Gradients can be NaN while the loss of the same step still looks normal."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "grad_norm", "kl_loss", "eval_loss"):
            value = (logs or {}).get(key)
            if value is not None and not math.isfinite(value):
                raise RuntimeError(f"Non-finite {key} at step {state.global_step}")


class TrackioCallback(TrainerCallback):
    def __init__(self, name, config):
        self.name = name
        # Paths, tokens and enum objects stay out of the dashboard. Trackio rejects "_" keys.
        self.config = {k: v for k, v in config.items()
                       if isinstance(v, (int, float, str, bool)) and "token" not in k and "dir" not in k
                       and not k.startswith("_")}
        self.run = None

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        import trackio
        self.run = trackio
        trackio.init(project=os.getenv("TRACKIO_PROJECT") or "d2l-vietnamese", name=self.name,
                     space_id=os.getenv("TRACKIO_SPACE_ID") or None, private=True,
                     config=self.config, resume="allow")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.run:
            values = {k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))}
            self.run.log(values, step=state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        if self.run:
            self.run.finish()
            self.run = None

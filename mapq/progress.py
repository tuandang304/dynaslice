"""Minimal progress reporting for run_experiment.py: phase/step lines on stdout, no external service."""

import contextlib
import json
import time

_T0 = time.time()


def plan(phases):
    print("[plan] " + json.dumps(phases), flush=True)


class _Phase:
    def __init__(self, name, total, unit):
        self.name, self.total, self.unit = name, total, unit

    def step(self, n, **metrics):
        print(f"[progress] {self.name} {n}/{self.total} {self.unit} t={time.time() - _T0:.0f}s "
              + json.dumps({k: v for k, v in metrics.items()}), flush=True)

    def row(self, table, **fields):  # result rows are also in summary.json
        pass


class _Run:
    @contextlib.contextmanager
    def phase(self, name, total=1, unit="steps"):
        yield _Phase(name, total, unit)

    def flush(self):
        pass


def progress(phase=None, **_):
    return _Run()

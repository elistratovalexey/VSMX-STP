"""Индикатор прогресса конвертации: проценты, прошедшее время и оценка оставшегося (ETA).

Работает через существующий callback log(). Обновления не чаще, чем раз в
min_interval секунд, чтобы не засорять лог GUI. ETA сглаживается (EMA),
чтобы не «прыгать» на кэшированных деталях.
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional, Tuple


def _fmt_time(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class Progress:
    def __init__(self, log: Callable[[str], None],
                 phases: List[Tuple[str, float]],
                 min_interval: float = 0.5,
                 callback: Optional[Callable[[float, Optional[float], str], None]] = None):
        self.log = log
        self.phases = phases                 # [(имя, вес), ...], сумма весов = 100
        self.min_interval = min_interval
        self.callback = callback             # для GUI-прогрессбара: (percent, eta_sec, text)
        self._idx = -1
        self._done_weight = 0.0
        self._total = 0
        self._done = 0
        self._label = ""
        self._t0 = time.time()
        self._last_emit = 0.0
        self._eta: Optional[float] = None
        self._finished = False

    def begin(self):
        self._t0 = time.time()
        self.enter(self.phases[0][0])

    def enter(self, name: str):
        if self._finished:
            return
        new_idx = None
        for i, (n, _w) in enumerate(self.phases):
            if n == name:
                new_idx = i
                break
        if new_idx is None:
            return
        if self._idx >= 0:
            self._done_weight += self.phases[self._idx][1]
        self._idx = new_idx
        self._total = 0
        self._done = 0
        self._label = ""
        self._emit(force=True)

    def set_total(self, n: int, label: str = ""):
        self._total = max(0, int(n))
        self._label = label
        self._done = 0

    def step(self, k: int = 1):
        if self._finished:
            return
        self._done += k
        if self._total and self._done > self._total:
            self._done = self._total
        self._emit()

    def finish(self):
        if self._finished:
            return
        self._finished = True
        self._emit(force=True, final=True)

    def _fraction(self) -> float:
        w = self._done_weight
        if 0 <= self._idx:
            pw = self.phases[self._idx][1]
            if self._total > 0:
                w += pw * min(1.0, self._done / self._total)
        total = sum(w for _, w in self.phases) or 1.0
        return min(1.0, w / total)

    def _emit(self, force: bool = False, final: bool = False):
        now = time.time()
        if not force and (now - self._last_emit) < self.min_interval:
            return
        self._last_emit = now
        elapsed = now - self._t0
        f = 1.0 if final else self._fraction()
        pct = int(f * 100)
        if final:
            eta = 0.0
        elif f > 0.02:
            raw = elapsed * (1.0 - f) / f
            self._eta = raw if self._eta is None else 0.7 * self._eta + 0.3 * raw
            eta = self._eta
        else:
            eta = None
        name = self.phases[self._idx][0] if 0 <= self._idx else ""
        if final:
            text = f"[100%] Готово за {_fmt_time(elapsed)}"
        else:
            pos = f"{self._done}/{self._total}" if self._total else ""
            if pos and self._label:
                pos += f" {self._label}"
            eta_s = f"осталось ~{_fmt_time(eta)}" if eta is not None else "осталось: расчёт…"
            text = (f"[{pct:3d}%] {name}" + (f": {pos}" if pos else "")
                    + f" | прошло {_fmt_time(elapsed)} | {eta_s}")
        self.log(text)
        if self.callback:
            try:
                self.callback(f * 100.0, eta, text)
            except Exception:
                pass
"""Composable guitar pedalboard chain (`pre_pedals -> amp -> cab -> post_pedals`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np


class AudioEffect(Protocol):
    def process(self, x: np.ndarray) -> np.ndarray: ...


@dataclass
class PedalSlot:
    name: str
    effect: AudioEffect
    enabled: bool = True


@dataclass
class Pedalboard:
    """Ordered guitar rig signal chain supporting pre-amp WDF pedals, neural amp, cab IR, and post-amp FX."""

    pre_pedals: list[PedalSlot] = field(default_factory=list)
    amp_fn: Callable[[np.ndarray], np.ndarray] | None = None
    post_pedals: list[PedalSlot] = field(default_factory=list)

    def add_pre(self, name: str, effect: AudioEffect, enabled: bool = True) -> Pedalboard:
        self.pre_pedals.append(PedalSlot(name=name, effect=effect, enabled=enabled))
        return self

    def add_post(self, name: str, effect: AudioEffect, enabled: bool = True) -> Pedalboard:
        self.post_pedals.append(PedalSlot(name=name, effect=effect, enabled=enabled))
        return self

    def process(self, di_audio: np.ndarray) -> np.ndarray:
        y = np.asarray(di_audio, dtype=np.float32)
        for slot in self.pre_pedals:
            if slot.enabled:
                y = slot.effect.process(y)
        if self.amp_fn is not None:
            y = np.asarray(self.amp_fn(y), dtype=np.float32)
        for slot in self.post_pedals:
            if slot.enabled:
                y = slot.effect.process(y)
        return y

"""
How sure the transformer was of a note, for whoever puts this reading together with another one.

It is written into the comment which says where the note is, e.g.
`there: 0.98 more: 0.31 pitch: 0.71 D5 0.25 lift: 0.99 stops: 0.64`: the note is there with 98 %,
the chord has another note, which wasn't read, with 31 %, the pitch is right with 71 %, or else D5,
and a curve ends at the note with 64 %.
"""

import math

from homr.transformer.vocabulary import EncodedSymbol, empty, nonote, transpose_octaves

# What is less likely is left out
_LEAST = 0.02


def _probabilities(symbol: EncodedSymbol, head: int) -> dict[str, float]:
    return {} if symbol.options is None else {k: math.exp(p) for k, p in symbol.options[head]}


def _of_notes(symbol: EncodedSymbol) -> float:
    return sum(p for k, p in _probabilities(symbol, 0).items() if k.startswith("note"))


def remember_chords(symbols: list[EncodedSymbol]) -> None:
    """
    A note of a chord is there if the chord goes on before it, and if it is a note. After the
    last one the transformer may have hesitated whether the chord goes on.
    """
    before: EncodedSymbol | None = None
    joins = 1.0
    for symbol in symbols:
        if symbol.options is None:
            before, joins = None, 1.0
            continue
        chord = _probabilities(symbol, 0).get("chord", 0.0)
        if symbol.rhythm == "chord":
            joins = chord
            continue
        if before is not None and joins == 1.0:
            before.more = chord
        symbol.there = _of_notes(symbol) * joins
        before, joins = symbol, 1.0


def describe(symbol: EncodedSymbol, octaves: int) -> str:
    if symbol.options is None or symbol.pitch in (empty, nonote):
        return ""
    result = []
    if symbol.there is not None:
        result.append(f"there: {symbol.there:.2f}")
    if symbol.more is not None and symbol.more >= _LEAST:
        result.append(f"more: {symbol.more:.2f}")
    of_notes = _of_notes(symbol)
    if of_notes > 0:
        value = _probabilities(symbol, 0).get(symbol.rhythm, 0.0) / of_notes
        result.append(f"value: {value:.2f}")
    for name, head, read in (("pitch", 1, symbol.pitch), ("lift", 2, symbol.lift)):
        found = _probabilities(symbol, head)
        text = f"{name}: {found.get(read, 0.0):.2f}"
        for other, p in found.items():
            if other != read and p >= _LEAST and other != nonote:
                played = (
                    transpose_octaves(other, octaves) if other != empty and head == 1 else other
                )
                text += f" {played} {p:.2f}"
        result.append(text)
    for name, end in (("starts", "slurStart"), ("stops", "slurStop")):
        p = sum(p for k, p in _probabilities(symbol, 5).items() if end in k)
        if p >= _LEAST:
            result.append(f"{name}: {p:.2f}")
    return " ".join(result) + " "

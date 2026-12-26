"""
A dotted eighth and a sixteenth over a triplet: in many editions, as in Chopin's own hand, the
sixteenth is printed right above the last note of the triplet, but sounds after it.

The transformer takes notes in the same place for a chord. Then neither the dotted eighth nor
the triplet carries on where it ended, and nothing in the measure adds up any more.
"""

from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords

_EIGHTHS = ("note_8", "note_12")


def separate_sixteenths(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Takes the symbols of one voice of a page. Three eighths of one staff don't fit under a dotted
    eighth and a sixteenth of the other one, so they are a triplet, and the sixteenth comes after
    their last one.
    """
    chords = sort_token_chords(symbols)
    result: list[list[EncodedSymbol]] = []
    is_changed = False
    for index, chord in enumerate(chords):
        late = _find_late(chords[index - 2], chords[index - 1], chord) if index > 1 else []
        if late:
            is_changed = True
            result.append([s for s in chord if not any(s is other for other in late)])
            result.append(late)
        else:
            result.append(chord)
    if not is_changed:
        return symbols
    joined: list[EncodedSymbol] = []
    for chord in result:
        for index, symbol in enumerate(chord):
            if index > 0:
                joined.append(EncodedSymbol("chord"))
            joined.append(symbol)
    return joined


def _find_late(
    first: list[EncodedSymbol], second: list[EncodedSymbol], third: list[EncodedSymbol]
) -> list[EncodedSymbol]:
    """The sixteenths of the third chord, if the three are a triplet below or above them."""
    dotted = {s.position[:5] for s in first if s.rhythm == "note_8."}
    late = [s for s in third if s.rhythm == "note_16" and s.position[:5] in dotted]
    others = [s for s in third if not any(s is other for other in late)]
    if not late or not others or any(s.position[:5] in dotted for s in [*second, *others]):
        return []
    beside = [s for s in first if s.position[:5] not in dotted]
    if not beside or not all(s.rhythm in _EIGHTHS for s in [*beside, *second, *others]):
        return []
    return late

"""
A dotted eighth and a sixteenth over a triplet: in many editions, as in Chopin's own hand, the
sixteenth is printed right above the last note of the triplet, but sounds after it.

In four sixteenths over a triplet the last notes are also very close, and so are the second ones.

The transformer takes notes in the same place for a chord. Then neither of the two carries on
where it ended, and nothing in the measure adds up any more.
"""

from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords

_EIGHTHS = ("note_8", "note_12")

_FOUR, _THREE = 4, 3
# The chords of four sixteenths (h) over a triplet (l) when some of them were taken for one
_TOO_CLOSE = ("hl h l h hl", "hl hl h l h", "hl hl h hl")


def separate_sixteenths(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Takes the symbols of one voice of a page. Three eighths of one staff don't fit under a dotted
    eighth and a sixteenth of the other one, so they are a triplet, and the sixteenth comes after
    their last one. Nor do they fit under four sixteenths.
    """
    chords = sort_token_chords(symbols)
    result: list[list[EncodedSymbol]] = []
    is_changed = False
    index = 0
    while index < len(chords):
        beat = _find_four_over_three(chords[index : index + 5])
        if beat is not None:
            count, in_order = beat
            is_changed = True
            result.extend(in_order)
            index += count
            continue
        chord = chords[index]
        late = _find_late(chords[index - 2], chords[index - 1], chord) if index > 1 else []
        if late:
            is_changed = True
            result.append([s for s in chord if not any(s is other for other in late)])
            result.append(late)
        else:
            result.append(chord)
        index += 1
    if not is_changed:
        return symbols
    joined: list[EncodedSymbol] = []
    for chord in result:
        for index, symbol in enumerate(chord):
            if index > 0:
                joined.append(EncodedSymbol("chord"))
            joined.append(symbol)
    return joined


def _find_four_over_three(
    chords: list[list[EncodedSymbol]],
) -> tuple[int, list[list[EncodedSymbol]]] | None:
    """
    A beat of four sixteenths over a triplet at the start of the chords, of which the second or
    the last notes were taken for a chord. Returns how many chords it has, and its notes in the
    order in which they sound.
    """
    sixteenths = {s.position for s in chords[0] if s.rhythm == "note_16"}
    eighths = {s.position for s in chords[0] if s.rhythm in _EIGHTHS}
    if len(sixteenths) != 1 or len(eighths) != 1 or sixteenths == eighths:
        return None
    four: list[list[EncodedSymbol]] = []
    three: list[list[EncodedSymbol]] = []
    order: list[str] = []
    for chord in chords:
        high = [s for s in chord if s.rhythm == "note_16" and s.position in sixteenths]
        low = [s for s in chord if s.rhythm in _EIGHTHS and s.position in eighths]
        if len(high) + len(low) != len(chord):
            return None
        four += [high] if high else []
        three += [low] if low else []
        order.append(("h" if high else "") + ("l" if low else ""))
        if len(four) == _FOUR and len(three) == _THREE:
            break
    if " ".join(order) not in _TOO_CLOSE:
        return None
    first = [*four[0], *three[0]]
    return len(order), [first, four[1], three[1], four[2], three[2], four[3]]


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

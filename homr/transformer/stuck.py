from homr.transformer.vocabulary import EncodedSymbol

# No hand, and no two, strike more notes at once, and none a note more than twice
_MOST_AT_ONCE = 16
_SAME_AT_ONCE = 4
# No bar has more
_MOST_IN_A_BAR = 220


class StuckDetector:
    """Tells from the symbols as they come whether the transformer repeats itself without end."""

    def __init__(self) -> None:
        self.at_once: list[tuple[str, str, str]] = []
        self.joined = False
        self.since_bar_line = 0

    def add(self, symbol: EncodedSymbol) -> bool:
        """Whether it is stuck"""
        self.since_bar_line += 1
        if "barline" in symbol.rhythm or symbol.rhythm.startswith("repeat"):
            self.since_bar_line = 0
        if symbol.rhythm == "chord":
            self.joined = True
            return self.since_bar_line > _MOST_IN_A_BAR
        note = (symbol.rhythm, symbol.pitch, symbol.position)
        self.at_once = [*self.at_once, note] if self.joined else [note]
        self.joined = False
        return (
            len(self.at_once) > _MOST_AT_ONCE
            or self.at_once.count(note) >= _SAME_AT_ONCE
            or self.since_bar_line > _MOST_IN_A_BAR
        )


def is_stuck(symbols: list[EncodedSymbol]) -> bool:
    detector = StuckDetector()
    return any(detector.add(s) for s in symbols)

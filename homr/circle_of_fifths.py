from homr.transformer.vocabulary import EncodedSymbol, empty


def key_signature_alters(fifths: int) -> dict[str, int]:
    """The letters which a key signature raises (1) or lowers (-1)"""
    if fifths > 0:
        return dict.fromkeys("FCGDAEB"[:fifths], 1)
    if fifths < 0:
        return dict.fromkeys("BEADGCF"[:-fifths], -1)
    return {}


def strip_naturals(
    symbols: list[EncodedSymbol],
) -> list[EncodedSymbol]:
    results = []
    for symbol in symbols:
        if symbol.lift == "N":
            results.append(symbol.change_lift(empty))
        else:
            results.append(symbol)

    return results

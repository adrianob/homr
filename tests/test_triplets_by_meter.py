# ruff: noqa: S101, PLR2004
from homr.transformer.vocabulary import EncodedSymbol
from homr.triplet_restoration import restore_unmarked_triplets
from training.transformer.training_vocabulary import read_token_lines

NO_METER = "\n".join(("clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower", "keySignature_0 . . . . ."))
HEADER = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature{} . . . . ."""
BOTH_HANDS = "note_{0} C5 _ _ _ upper&note_{0} C3 _ _ _ lower"
BARLINE = "barline . . . . ."


def _bar(value: int, count: int) -> str:
    return "\n".join([BOTH_HANDS.format(value)] * count + [BARLINE])


def _values(meter: str | None, *bars: str) -> list[list[str]]:
    header = HEADER.format(meter) if meter else NO_METER
    lines = "\n".join((header, *bars)).split("\n")
    result: list[list[str]] = [[]]
    for symbol in restore_unmarked_triplets(read_token_lines(lines)):
        if symbol.rhythm == "barline":
            result.append([])
        elif symbol.rhythm.startswith("note") and symbol.position == "upper":
            result[-1].append(symbol.rhythm)
    return result[:-1]


def test_both_hands_in_triplets_fill_the_meter() -> None:
    bars = [_bar(8, 12)] * 3
    assert _values("2/2", *bars) == [["note_12"] * 12] * 3


def test_bars_which_fit_the_meter_stay() -> None:
    bars = [_bar(8, 12)] * 3
    assert _values("12/8", *bars) == [["note_8"] * 12] * 3


def test_a_long_bar_which_triplets_do_not_explain_stays() -> None:
    bars = [_bar(8, 11)] * 3
    assert _values("2/2", *bars) == [["note_8"] * 11] * 3


def test_one_long_bar_is_a_misreading_not_triplets() -> None:
    bars = [_bar(8, 12), _bar(4, 4), _bar(4, 4)]
    assert _values("4/4", *bars)[0] == ["note_8"] * 12


def test_without_a_time_signature_nothing_changes() -> None:
    lines = "\n".join([_bar(8, 12)] * 3).split("\n")
    symbols = read_token_lines(lines)
    result = restore_unmarked_triplets(symbols)
    assert [s.rhythm for s in result] == [s.rhythm for s in symbols]


def test_the_meter_can_change() -> None:
    change = EncodedSymbol("timeSignature6/8")
    lines = [_bar(8, 12)] * 3
    symbols = read_token_lines("\n".join((HEADER.format("4/4"), *lines)).split("\n"))
    symbols += [change, *read_token_lines(_bar(8, 6).split("\n"))]
    result = [s.rhythm for s in restore_unmarked_triplets(symbols) if s.rhythm.startswith("note")]
    assert result == ["note_12"] * 72 + ["note_8"] * 12


def test_without_a_time_signature_most_bars_tell_the_length() -> None:
    bars = [_bar(4, 4)] * 5 + [_bar(8, 12)] * 3
    assert _values(None, *bars)[5:] == [["note_12"] * 12] * 3


def test_a_signature_which_most_bars_contradict_was_misread() -> None:
    bars = [_bar(2, 4)] * 5 + [_bar(8, 24)] * 3
    assert _values("4/4", *bars) == [["note_2"] * 4] * 5 + [["note_12"] * 24] * 3


def test_triplets_which_fill_the_bar_come_before_those_which_only_help() -> None:
    # The left hand shows with its quarters that one beat is a triplet, but all of them are
    left = "note_8 C5 _ _ _ upper&note_4 C3 _ _ _ lower\n" + "\n".join(["note_8 C5 _ _ _ upper"] * 2)
    bar = "\n".join([left, *[BOTH_HANDS.format(8)] * 9, BARLINE])
    assert _values("4/4", *[bar] * 3) == [["note_12"] * 12] * 3


BASS_UNDER_TRIPLET = """note_12 C4 _ _ _ upper&note_{} C3 _ _ _ upper2
note_12 E4 _ _ _ upper
rest_8 _ _ _ _ upper2
note_12 G4 _ _ _ upper"""


def _rhythms(meter: str, *beats: str) -> list[str]:
    lines = "\n".join((HEADER.format(meter), *beats, BARLINE)).split("\n")
    symbols = restore_unmarked_triplets(read_token_lines(lines))
    return [s.rhythm for s in symbols if s.position == "upper2"]


def test_a_plain_bass_note_under_a_triplet_is_not_part_of_it() -> None:
    assert _rhythms("2/4", *[BASS_UNDER_TRIPLET.format(12)] * 2) == ["note_8", "rest_8"] * 2


def test_a_measure_which_fits_keeps_its_triplets() -> None:
    assert _rhythms("2/4", *[BASS_UNDER_TRIPLET.format(8)] * 2) == ["note_8", "rest_8"] * 2
    lines = "\n".join(["note_12 C4 _ _ _ upper"] * 3 + ["note_8 C4 _ _ _ upper"] * 2)
    symbols = read_token_lines("\n".join((HEADER.format("2/4"), lines, BARLINE)).split("\n"))
    assert [s.rhythm for s in restore_unmarked_triplets(symbols)] == [s.rhythm for s in symbols]


def test_plain_notes_which_do_not_make_the_measure_fit_stay() -> None:
    assert _rhythms("3/4", *[BASS_UNDER_TRIPLET.format(12)] * 2) == ["note_12", "rest_8"] * 2


def test_without_a_time_signature_bars_vote_with_all_lengths_they_can_have() -> None:
    odd = [_bar(8, 9), _bar(8, 7)]
    bars = [_bar(4, 4)] * 2 + [_bar(8, 12)] * 3 + odd
    expected = [["note_4"] * 4] * 2 + [["note_12"] * 12] * 3 + [["note_8"] * 9, ["note_8"] * 7]
    assert _values(None, *bars) == expected


def test_bars_which_can_all_have_two_lengths_stay_as_read() -> None:
    assert _values(None, *[_bar(8, 12)] * 5) == [["note_8"] * 12] * 5


ACROSS_STAFFS = """note_4 B4 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 B3 _ _ _ lower
note_8 E4 _ _ _ upper"""


def _read(meter: str, *bars: list[str]) -> list[str]:
    lines = [HEADER.format(meter), *(line for bar in bars for line in [*bar, BARLINE])]
    symbols = restore_unmarked_triplets(read_token_lines("\n".join(lines).split("\n")))
    return [s.rhythm for s in symbols if s.rhythm.startswith("note")]


def test_triplets_which_move_from_one_staff_to_the_other() -> None:
    bars = [[ACROSS_STAFFS] * 2] * 3
    assert _read("2/4", *bars) == ["note_4", *["note_12"] * 3] * 6
    assert _read("6/8", *bars) == ["note_4", *["note_8"] * 3] * 6


def test_a_long_note_which_nothing_follows_speaks_against_triplets() -> None:
    first = ACROSS_STAFFS.replace("note_4", "note_8.")
    values = _read("2/4", *[[first, ACROSS_STAFFS]] * 3)
    assert values[:4] != ["note_8.", *["note_12"] * 3]


def _four_against_three(*left: int) -> str:
    """Four sixteenths of the right hand against a triplet of the left"""
    beats = []
    for i in range(0, len(left), 3):
        first, second, third = left[i : i + 3]
        beats.append(
            f"""note_16 C5 _ _ _ upper&note_{first} C3 _ _ _ lower
note_16 D5 _ _ _ upper
note_{second} E3 _ _ _ lower
note_16 E5 _ _ _ upper
note_{third} G3 _ _ _ lower
note_16 F5 _ _ _ upper"""
        )
    return "\n".join([*beats, BARLINE])


def _left_hand(*bars: str) -> list[str]:
    lines = "\n".join((HEADER.format("4/4"), *bars)).split("\n")
    result = restore_unmarked_triplets(read_token_lines(lines))
    return [s.rhythm for s in result if s.position == "lower" and s.rhythm.startswith("note")]


def test_a_misread_note_among_triplets_which_fill_the_bar() -> None:
    bar = _four_against_three(8, 8, 8, 8, 16, 8, 8, 8, 16, 8, 8, 8)
    assert _left_hand(*[bar] * 3) == ["note_12"] * 36


def test_a_longer_note_of_a_second_voice_above_the_triplets_stays() -> None:
    bar = _four_against_three(8, 8, 8, 8, 16, 8, 8, 8, 16, 8, 8, 8)
    bar = bar.replace("note_8 C3 _ _ _ lower", "note_8 C3 _ _ _ lower&note_4 C4 _ _ _ lower", 1)
    expected = ["note_12", "note_4", *["note_12"] * 11]
    assert _left_hand(*[bar] * 3) == expected * 3


def test_a_hand_of_triplets_in_a_bar_of_two_whole_notes() -> None:
    """Schubert, Impromptu in G flat: read as eighths the triplets take three whole notes."""
    under = "note_{} C3 _ _ _ lower&note_{} C2 _ _ _ lower2"
    plain = "note_8 E3 _ _ _ lower"
    run = "note_16 {} _ _ _ lower2"
    long = [plain] * 5
    bar = "\n".join(
        [
            f"note_1 C5 _ _ _ upper&{under.format(8, '2.')}",
            *[plain] * 8,
            f"{plain}&{run.format('D2')}",
            run.format("E2"),
            plain,
            run.format("F2"),
            plain,
            run.format("G2"),
            f"note_2 C5 _ _ _ upper&{under.format(8, 2)}",
            *long,
            f"note_2 B4 _ _ _ upper&{under.format(8, 2)}",
            *long,
            BARLINE,
        ]
    )
    lines = "\n".join((HEADER.format("4/2"), *[bar] * 3)).split("\n")
    result = restore_unmarked_triplets(read_token_lines(lines))
    left = [s.rhythm for s in result if s.position == "lower" and s.rhythm.startswith("note")]
    assert left == ["note_12"] * 72


def test_too_many_misread_notes_are_no_evidence() -> None:
    values = [8, 8, 16, 8, 16, 4, 8, 4, 16, 8, 16, 8]
    assert _left_hand(*[_four_against_three(*values)] * 3) != ["note_12"] * 36


def test_a_hand_which_fills_the_bar_stays() -> None:
    left = "\n".join(["note_8 C3 _ _ _ lower"] * 8)
    assert _left_hand(left + "\n" + BARLINE) == ["note_8"] * 8


def test_without_a_time_signature_full_left_hands_tell_the_length() -> None:
    """Fantaisie-Impromptu: something else is misread in every measure, but never the number."""
    bars = [
        _four_against_three(*(16 if i in misread else 8 for i in range(12)))
        for misread in ((4,), (1, 8), (7,), (2, 10))
    ]
    lines = "\n".join((NO_METER, *bars)).split("\n")
    result = restore_unmarked_triplets(read_token_lines(lines))
    left = [s.rhythm for s in result if s.position == "lower" and s.rhythm.startswith("note")]
    assert set(left) == {"note_12"}


def test_a_barline_read_as_part_of_a_chord_does_not_stop_the_reading() -> None:
    chord = BOTH_HANDS.format(4)
    bars = [_bar(4, 4), "\n".join([chord] * 3 + [f"{chord}&{BARLINE}"]), _bar(4, 4)]
    assert _values("4/4", *bars)[0] == ["note_4"] * 4


def test_bars_before_the_first_time_signature_of_a_page_vote_by_themselves() -> None:
    """Debussy, Arabesque no. 1: the page starts within the piece, and changes its meter later"""
    lines = "\n".join(
        (NO_METER, *[_bar(4, 4), _bar(8, 12)] * 3, "timeSignature2/4 . . . . .", _bar(4, 2))
    ).split("\n")
    symbols = restore_unmarked_triplets(read_token_lines(lines))
    assert [s.rhythm for s in symbols].count("note_12") == 3 * 24


def _bass(*chords: str) -> list[str]:
    """What is restored of the voice of the bass notes"""
    lines = "\n".join((HEADER.format("2/4"), *chords, BARLINE)).split("\n")
    symbols = restore_unmarked_triplets(read_token_lines(lines))
    return [s.rhythm for s in symbols if s.position == "lower" and s.rhythm.startswith("note")]


def test_a_bass_note_which_would_leave_a_gap_before_the_next_beat_is_plain() -> None:
    """Debussy, Arabesque no. 1, measures 103 to 105"""
    beat = (
        "rest_12 _ _ _ _ upper&note_6 E3 _ _ _ lower",
        "note_12 B4 _ _ _ upper",
        "note_12 E4 _ _ _ upper",
    )
    assert _bass(*beat, *beat) == ["note_4", "note_4"]


def test_a_bass_note_under_other_notes_of_its_staff_is_plain() -> None:
    beat = (
        "rest_12 _ _ _ _ upper&note_6 E2 _ _ _ lower",
        "note_12 B3 _ _ _ lower2",
        "note_12 E3 _ _ _ lower2",
    )
    assert _bass(*beat, *beat) == ["note_4", "note_4"]


def test_a_long_and_a_short_note_of_a_triplet_stay() -> None:
    """Also if the short one was read as another voice"""
    beat = (
        "note_12 C5 _ _ _ upper&note_6 E3 _ _ _ lower",
        "note_12 B4 _ _ _ upper",
        "note_12 E4 _ _ _ upper&note_12 G3 _ _ _ {}",
    )
    same = [line.format("lower") for line in beat]
    other = [line.format("lower2") for line in beat]
    assert _bass(*same, *same) == ["note_6", "note_12"] * 2
    assert _bass(*other, *other) == ["note_6", "note_6"]

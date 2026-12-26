"""
Restores triplets which are printed without their "3".

Many editions print the 3 only on the first triplets of a passage, or not at all. The
transformer reads such a triplet as three plain notes, e.g. three eighths which take a
beat and a half instead of one beat.

The symbols of a measure tell which notes start together, and the MusicXML generator
derives the timing from that: a chord starts when the earliest note which is still
sounding ends. This makes it possible to check a measure without knowing the answer:
in music a voice carries on where its previous note ended. If three triplet eighths
are read as plain eighths while the other hand plays a quarter, then the quarter ends
before the notes it should lead to have started.

So for every measure which does not make sense in this way, three notes in a row with
the same plain note value are taken as a triplet if that leaves fewer places in the
measure where a voice does not carry on.

Where both hands play the same unmarked triplets no voice breaks off, but the measure is
longer than its time signature. There the notes of one note value are taken as triplets
if the measure then has exactly the length of its time signature.

Triplets can also move from one staff to the other. Then no staff carries on by itself, but
something starts in one of them wherever a note ends.

A single note of a triplet which was read with a wrong value hides all this. But a staff which
has exactly as many notes as triplets need to fill the measure shows it by their number.

The other way round, a plain bass note printed under the first note of a triplet is often
read as part of it.

A plain note printed under a whole triplet can also be read as its first two thirds. It leaves
a gap before the next beat, which no one would write without a rest.

After all this some triplets may still be read only in part, e.g. as a triplet eighth and two
plain ones. If a measure doesn't work out, the fewest notes are changed from one to the other
which make it exactly as long as its time signature, with something starting wherever a note
ends.
"""

import copy
import itertools
import re
from collections import Counter
from collections.abc import Iterator
from fractions import Fraction

from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords

# A note or rest of a measure: its voice, its duration and its index in the list of symbols
Note = tuple[str, Fraction, int]
Measure = list[list[Note]]
# The indices of the notes of three chords in a row, and if the three start off the beat
Three = tuple[frozenset[int], bool]
# Threes are known by the places of their chords in the measure and their note value
ThreesByPlace = dict[tuple[tuple[int, ...], str], Three]

# Six eighths against a half note only meet it if both threes are triplets, so threes
# which follow each other directly are also tried together, up to this many
_MAX_THREES_IN_A_ROW = 4

# One or two measures which make more sense with a triplet are usually misread in some
# other way: music which has triplets has several. A page (one voice of it) which shows
# triplets of a note value in fewer places than this shows none. Threes which were taken
# together count as one place.
_MIN_TRIPLETS_ON_A_PAGE = 3

# A "measure" which is longer than this many whole notes is music without barlines, or
# with barlines which were not recognized. There is no measure to make sense of.
_MAX_MEASURE_LENGTH = 2

# So many measures must have the same length to outweigh the time signature
_MIN_USUAL = 3

# A staff shows by the number of its notes that they are triplets if it has at least so many,
# and at least this share of them was read with the same value
_MIN_NOTES_IN_STAFF = 6
_MIN_SHARE_OF_STAFF = 0.75

# With more notes of a value than this in a measure there are too many ways to try
_MAX_NOTES_TO_COMPLETE = 14

_METER = re.compile(r"timeSignature(\d+)/(\d+)$")
_TRIPLET = re.compile(r"note_(6|12|24|48|96)$")
_PLAIN = re.compile(r"(note|rest)_(4|8|16|32|64)$")


def _as_triplet(symbol: EncodedSymbol) -> EncodedSymbol:
    match = _PLAIN.match(symbol.rhythm)
    if match is None:
        return symbol
    result = copy.copy(symbol)
    result.rhythm = f"{match[1]}_{int(match[2]) * 3 // 2}"
    result._duration = None
    return result


def _as_triplet_of(symbol: EncodedSymbol, value: str) -> EncodedSymbol:
    result = copy.copy(symbol)
    result.rhythm = f"{symbol.rhythm.split('_')[0]}_{int(value) * 3 // 2}"
    result._duration = None
    return result


def _as_plain(symbol: EncodedSymbol) -> EncodedSymbol:
    match = _TRIPLET.match(symbol.rhythm)
    if match is None:
        return symbol
    result = copy.copy(symbol)
    result.rhythm = f"note_{int(match[1]) * 2 // 3}"
    result._duration = None
    return result


def _ends_measure(chord: list[EncodedSymbol]) -> bool:
    return "barline" in chord[0].rhythm or "repeat" in chord[0].rhythm


def _split_into_measures(symbols: list[EncodedSymbol]) -> list[Measure]:
    index_of = {id(symbol): i for i, symbol in enumerate(symbols)}
    measures: list[Measure] = [[]]
    for chord in sort_token_chords(symbols):
        rhythm = chord[0].rhythm
        if _ends_measure(chord):
            measures.append([])
        elif rhythm.startswith(("note", "rest")) and not rhythm.endswith("m"):
            measures[-1].append(
                [
                    (symbol.position, symbol.get_duration().fraction, index_of[id(symbol)])
                    for symbol in chord
                    if symbol.rhythm.startswith(("note", "rest"))
                ]
            )
    return measures


def _play(
    measure: Measure, triplets: frozenset[int] = frozenset()
) -> Iterator[tuple[Fraction, list[tuple[str, Fraction]]]]:
    """
    Times the measure the way the MusicXML generator does it: a chord starts when the
    earliest note which is still sounding ends. The notes in triplets are played as
    members of a triplet.

    Yields the start of every chord together with the voice and the end of each of its notes.
    """
    clock = Fraction(0)
    sounding: list[Fraction] = []
    for chord in measure:
        notes = []
        for voice, duration, index in chord:
            played = duration * 2 / 3 if index in triplets else duration
            if played > 0:
                notes.append((voice, clock + played))
        yield clock, notes
        if notes:
            sounding.extend(end for _, end in notes)
            clock = min(end for end in sounding if end > clock)
            sounding = [end for end in sounding if end > clock]


def _count_breaks(measure: Measure, triplets: frozenset[int] = frozenset()) -> tuple[int, Fraction]:
    """
    Counts the places where a voice does not carry on exactly where its previous note
    ended, and the voices which end before the measure does.

    Returns the number of such places and their total size.
    """
    end_of_voice: dict[str, Fraction] = {}
    breaks = 0
    size = Fraction(0)
    for start, notes in _play(measure, triplets):
        ends: dict[str, Fraction] = {}
        for voice, end in notes:
            ends[voice] = max(ends.get(voice, end), end)
        for voice in ends:
            if voice in end_of_voice and end_of_voice[voice] != start:
                breaks += 1
                size += abs(start - end_of_voice[voice])
        end_of_voice.update(ends)
    if end_of_voice:
        end_of_measure = max(end_of_voice.values())
        for end in end_of_voice.values():
            if end != end_of_measure:
                breaks += 1
                size += end_of_measure - end
    return breaks, size


def _find_plain_notes(measure: Measure, meter: Fraction | None) -> frozenset[int]:
    """
    A bass note under the first note of a triplet is often read as a member of it. It isn't if
    a plain rest or note of the same value follows it in its voice, and the measure then has
    the length of its time signature.
    """
    if meter is None or _get_length(measure) == meter:
        return frozenset()
    voices: dict[str, list[tuple[Fraction, int]]] = {}
    for chord in measure:
        for voice, duration, index in chord:
            voices.setdefault(voice, []).append((duration, index))
    plain = frozenset(
        index
        for notes in voices.values()
        for (duration, index), (following, _) in itertools.pairwise(notes)
        if duration.denominator % 3 == 0 and following == duration * 3 / 2
    )
    as_plain = _with_plain_notes(measure, plain)
    fits = _get_length(as_plain) == meter and _count_breaks(as_plain) < _count_breaks(measure)
    return plain if fits else frozenset()


def _with_plain_notes(measure: Measure, plain: frozenset[int]) -> Measure:
    return [
        [(v, duration * 3 / 2 if index in plain else duration, index) for v, duration, index in c]
        for c in measure
    ]


def _get_length(measure: Measure, triplets: frozenset[int] = frozenset()) -> Fraction:
    ends = (end for _, notes in _play(measure, triplets) for _, end in notes)
    return max(ends, default=Fraction(0))


def _find_single_threes(measure: Measure, symbols: list[EncodedSymbol]) -> ThreesByPlace:
    """
    Finds three chords in a row in one voice which all have the same plain note value.
    Voices which go through the same three chords with the same value form one three.

    A three is off the beat if it does not start a whole number of threes into its run
    of equal notes. Taking any three notes of a run as a triplet closes the same gap, so
    the caller needs this to tell them apart.
    """
    found: dict[tuple[tuple[int, ...], str], tuple[set[int], bool]] = {}
    for voice in sorted({voice for chord in measure for voice, _, _ in chord}):
        chords = [
            (place, [index for v, _, index in chord if v == voice])
            for place, chord in enumerate(measure)
        ]
        chords = [(place, notes) for place, notes in chords if notes]
        values = []
        for _, notes in chords:
            matches = [_PLAIN.match(symbols[index].rhythm) for index in notes]
            plain = {match[2] for match in matches if match is not None}
            values.append(plain.pop() if all(matches) and len(plain) == 1 else None)
        start_of_run = 0
        for i, value in enumerate(values):
            if i > 0 and (value is None or value != values[i - 1]):
                start_of_run = i
            if value is None or values[i : i + 3] != [value] * 3:
                continue
            in_voice = [index for _, notes in chords[i : i + 3] for index in notes]
            if not any(symbols[index].rhythm.startswith("note") for index in in_voice):
                continue
            key = (tuple(place for place, _ in chords[i : i + 3]), value)
            in_all_voices, off_beat = found.get(key, (set(), False))
            in_all_voices.update(in_voice)
            found[key] = (in_all_voices, off_beat or (i - start_of_run) % 3 != 0)
    return {key: (frozenset(indices), off_beat) for key, (indices, off_beat) in found.items()}


def _find_threes(measure: Measure, symbols: list[EncodedSymbol]) -> list[Three]:
    """
    Finds the threes of a measure, and the threes which follow each other directly as one.
    """
    single = _find_single_threes(measure, symbols)
    threes = dict(single.values())
    in_a_row = single
    for _ in range(_MAX_THREES_IN_A_ROW - 1):
        in_a_row = _add_following_three(in_a_row, single, measure, symbols)
        for indices, off_beat in in_a_row.values():
            threes.setdefault(indices, off_beat)
    return sorted(threes.items(), key=lambda three: sorted(three[0]))


def _add_following_three(
    in_a_row: ThreesByPlace, single: ThreesByPlace, measure: Measure, symbols: list[EncodedSymbol]
) -> ThreesByPlace:
    """
    Extends each run of threes by the three which follows it directly in the same voices.
    """
    longer: ThreesByPlace = {}
    for (places, value), (indices, off_beat) in in_a_row.items():
        voices = {symbols[index].position for index in indices}
        next_place = next(
            (
                place
                for place in range(places[-1] + 1, len(measure))
                if any(voice in voices for voice, _, _ in measure[place])
            ),
            None,
        )
        for (next_places, next_value), (next_indices, _) in single.items():
            if (
                next_value == value
                and next_places[0] == next_place
                and not indices & next_indices
                and {symbols[index].position for index in next_indices} == voices
            ):
                longer[(places + next_places, value)] = (indices | next_indices, off_beat)
    return longer


def _choose_triplets(measure: Measure, symbols: list[EncodedSymbol]) -> list[frozenset[int]]:
    """
    Takes threes as triplets, the most helpful first, as long as each of them
    leaves fewer places in the measure where a voice does not carry on.
    """
    chosen: list[frozenset[int]] = []
    triplets: frozenset[int] = frozenset()
    breaks = _count_breaks(measure)
    if breaks[0] == 0 or _get_length(measure) > _MAX_MEASURE_LENGTH:
        return []
    threes = _find_threes(measure, symbols)
    while True:
        trials = [
            (_count_breaks(measure, triplets | indices), off_beat, sorted(indices), indices)
            for indices, off_beat in threes
            if not indices & triplets
        ]
        if not trials:
            break
        best_breaks, _, _, best = min(trials, key=lambda trial: trial[:3])
        if best_breaks[0] >= breaks[0]:
            break
        chosen.append(best)
        triplets, breaks = triplets | best, best_breaks
    return chosen


def _find_meters(symbols: list[EncodedSymbol]) -> list[Fraction | None]:
    """The length of a measure by the time signature in force, for every measure."""
    meters: list[Fraction | None] = [None]
    for chord in sort_token_chords(symbols):
        for match in filter(None, (_METER.match(symbol.rhythm) for symbol in chord)):
            meters[-1] = Fraction(int(match[1]), int(match[2]))
        if _ends_measure(chord):
            meters.append(meters[-1])
    return meters


def estimate_meters(
    measures: list[Measure], symbols: list[EncodedSymbol]
) -> list[Fraction | None]:
    """The length of every measure by its time signature, or by what the measures before the
    first one can have: a page can start within a piece, and change its meter later."""
    meters = _find_meters(symbols)
    unknown = sum(1 for meter in meters if meter is None)
    return [_estimate_meter(measures[:unknown], symbols)] * unknown + meters[unknown:]


def _correct_meters(
    meters: list[Fraction | None], lengths: list[Fraction]
) -> list[Fraction | None]:
    """
    Where there is no time signature, or most of its measures agree on another length, the
    usual length of the measures counts.
    """
    result: list[Fraction | None] = []
    for meter, group in itertools.groupby(zip(meters, lengths, strict=True), key=lambda x: x[0]):
        in_force = [length for _, length in group]
        usual = Counter(length for length in in_force if length > 0).most_common(1)
        if usual and usual[0][1] >= _MIN_USUAL and 2 * usual[0][1] > len(in_force):
            result.extend([usual[0][0]] * len(in_force))
        else:
            result.extend([meter] * len(in_force))
    return result


def _carries_on(measure: Measure, triplets: frozenset[int]) -> bool:
    """
    If something starts, in either staff, wherever one of the notes ends. This is how it is
    in triplets which move between the staffs, where no staff carries on by itself.
    """
    played = list(_play(measure, triplets))
    ends = {end for _, notes in played for _, end in notes}
    return ends <= {start for start, _ in played} | {max(ends, default=Fraction(0))}


def _find_uniform_triplets(
    measure: Measure, symbols: list[EncodedSymbol]
) -> list[tuple[Fraction, frozenset[int]]]:
    """
    Takes all notes of one note value as triplets, where this doesn't break off more voices
    or where they move between the staffs without a gap.
    Returns the length the measure then has together with those notes.
    """
    by_value: dict[str, set[int]] = {}
    for chord in measure:
        for _, _, index in chord:
            match = _PLAIN.match(symbols[index].rhythm)
            if match is not None:
                by_value.setdefault(match[2], set()).add(index)
    breaks = _count_breaks(measure)[0]
    return [
        (_get_length(measure, indices), indices)
        for indices in map(frozenset, by_value.values())
        if _count_breaks(measure, indices)[0] <= breaks or _carries_on(measure, indices)
    ]


def _choose_triplets_by_meter(
    measure: Measure, symbols: list[EncodedSymbol], meter: Fraction | None
) -> list[frozenset[int]]:
    """
    Takes all notes of one note value as triplets if a measure which is too long
    then has the length of its time signature.
    """
    if meter is None or _get_length(measure) <= meter:
        return []
    fitting = [t for length, t in _find_uniform_triplets(measure, symbols) if length == meter]
    return fitting[:1]


def _find_staff_of_triplets(
    measure: Measure, symbols: list[EncodedSymbol], meter: Fraction | None
) -> tuple[str, frozenset[int]] | None:
    """
    One staff alone can show that all of its notes are triplets: there are exactly as many as
    triplets need to fill the measure. A few of them may have been read with another value.
    Returns their note value and the notes.
    """
    if meter is None:
        return None
    before = _count_breaks(measure)
    # Triplets read as plain notes take half as long again
    if before[0] == 0 or _get_length(measure) > max(_MAX_MEASURE_LENGTH, meter * 3 / 2):
        return None
    for staff in sorted({voice for chord in measure for voice, _, _ in chord}):
        chords = [[index for v, _, index in chord if v == staff] for chord in measure]
        chords = [chord for chord in chords if chord]
        values = Counter(
            value for chord in chords for value in {_printed_value(symbols[i]) for i in chord}
        )
        value, count = values.most_common(1)[0]
        if value is None or len(chords) < _MIN_NOTES_IN_STAFF:
            continue
        if len(chords) * Fraction(2, 3 * int(value)) != meter:
            continue
        if count < _MIN_SHARE_OF_STAFF * len(chords):
            continue
        # A longer note in a chord belongs to another voice, unless the whole chord was misread
        indices = frozenset(
            index
            for chord in chords
            for index in ([i for i in chord if _printed_value(symbols[i]) == value] or chord)
        )
        length = Fraction(2, 3 * int(value))
        as_triplets = [
            [(v, length if index in indices else duration, index) for v, duration, index in chord]
            for chord in measure
        ]
        if _count_breaks(as_triplets) < before:
            return value, indices
    return None


def _printed_value(symbol: EncodedSymbol) -> str | None:
    """The note value as it is printed, the same for a plain note and one of a triplet"""
    match = _PLAIN.match(symbol.rhythm)
    if match is not None:
        return match[2]
    match = _TRIPLET.match(symbol.rhythm)
    return None if match is None else str(int(match[1]) * 2 // 3)


def _estimate_meter(measures: list[Measure], symbols: list[EncodedSymbol]) -> Fraction | None:
    """The length which most measures of a page without a time signature have or can have."""
    measures = [measure for measure in measures if measure]
    votes: Counter[Fraction] = Counter()
    for measure in measures:
        by_breaks = frozenset().union(*_choose_triplets(measure, symbols))
        lengths = {_get_length(measure), _get_length(measure, by_breaks)}
        lengths |= {length for length, _ in _find_uniform_triplets(measure, symbols)}
        votes.update(lengths | _find_lengths_by_staff(measure, symbols))
    best = votes.most_common(2)
    if not best or best[0][1] < _MIN_USUAL or 2 * best[0][1] <= len(measures):
        return None
    is_tie = len(best) > 1 and best[1][1] == best[0][1]
    return None if is_tie else best[0][0]


def _find_lengths_by_staff(measure: Measure, symbols: list[EncodedSymbol]) -> set[Fraction]:
    """The lengths of the measure at which one staff alone shows that it is all triplets."""
    counts = Counter(voice for chord in measure for voice in {voice for voice, _, _ in chord})
    values = {_printed_value(symbols[index]) for chord in measure for _, _, index in chord}
    lengths = {
        count * Fraction(2, 3 * int(value))
        for count in counts.values()
        for value in values
        if value is not None
    }
    return {n for n in lengths if _find_staff_of_triplets(measure, symbols, n) is not None}


def _choose_by_breaks_or_meter(
    measures: list[Measure], symbols: list[EncodedSymbol], meters: list[Fraction | None]
) -> list[list[frozenset[int]]]:
    """Triplets which fill the measure come before those which only make the hands meet."""
    result = []
    for measure, meter in zip(measures, meters, strict=True):
        triplets = _choose_triplets(measure, symbols)
        if _get_length(measure, frozenset().union(*triplets)) != meter:
            triplets = _choose_triplets_by_meter(measure, symbols, meter) or triplets
        result.append(triplets)
    return result


def _note_value(symbols: list[EncodedSymbol], indices: frozenset[int]) -> str:
    return symbols[min(indices)].rhythm.split("_")[1]


def _count_by_note_value(
    symbols: list[EncodedSymbol], chosen: list[list[frozenset[int]]]
) -> Counter[str]:
    return Counter(_note_value(symbols, indices) for in_measure in chosen for indices in in_measure)


def _count_recognized(symbols: list[EncodedSymbol]) -> Counter[str]:
    """Triplets which were read as such, by the note value they are printed with."""
    values = (_TRIPLET.match(symbol.rhythm) for symbol in symbols)
    notes = Counter(str(int(match[1]) * 2 // 3) for match in values if match is not None)
    return Counter({value: count // 3 for value, count in notes.items()})


def _complete_triplets(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Completes triplets of which only some notes were read as such, on a page which has several.
    """
    measures = _split_into_measures(symbols)
    meters = _correct_meters(_find_meters(symbols), [_get_length(m) for m in measures])
    shown = _count_recognized(symbols)
    values = [value for value in shown if shown[value] >= _MIN_TRIPLETS_ON_A_PAGE]
    result = list(symbols)
    for measure, meter in zip(measures, meters, strict=True):
        if meter is None or works_out(measure, meter):
            continue
        found = (_find_misread_members(measure, symbols, meter, value) for value in values)
        for index in next((indices for indices in found if indices), frozenset()):
            is_member = _TRIPLET.match(symbols[index].rhythm) is not None
            result[index] = (_as_plain if is_member else _as_triplet)(symbols[index])
    return result


def works_out(measure: Measure, meter: Fraction) -> bool:
    """
    The measure has the right length without gaps, the notes of triplets are on the thirds
    of a beat, and no others are.
    """
    if _get_length(measure) != meter or not _carries_on(measure, frozenset()):
        return False
    for start, notes in _play(measure):
        for _, end in notes:
            duration = end - start
            in_triplet = duration.denominator % 3 == 0
            if (start % (duration / 2) != 0) if in_triplet else (start.denominator % 3 == 0):
                return False
    return True


def _find_misread_members(
    measure: Measure, symbols: list[EncodedSymbol], meter: Fraction, value: str
) -> frozenset[int]:
    """
    The fewest notes of a value which have to change between plain and triplet for the measure
    to work out. None if there are several ways which are equally good.
    """
    notes = [
        index
        for chord in measure
        for _, _, index in chord
        if symbols[index].rhythm.startswith("note") and _printed_value(symbols[index]) == value
    ]
    if len(notes) > _MAX_NOTES_TO_COMPLETE:
        return frozenset()
    changed = {
        index: _as_plain(symbol) if _TRIPLET.match(symbol.rhythm) else _as_triplet(symbol)
        for index, symbol in ((index, symbols[index]) for index in notes)
    }
    durations = {index: symbol.get_duration().fraction for index, symbol in changed.items()}
    for count in range(1, len(notes) + 1):
        ways = []
        for indices in map(frozenset, itertools.combinations(notes, count)):
            trial = [
                [(v, durations[index] if index in indices else d, index) for v, d, index in chord]
                for chord in measure
            ]
            if works_out(trial, meter):
                ways.append((_count_breaks(trial), indices))
        if ways:
            fewest = min(breaks for breaks, _ in ways)
            best = [indices for breaks, indices in ways if breaks == fewest]
            return best[0] if len(best) == 1 else frozenset()
    return frozenset()


def restore_unmarked_triplets(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Takes the symbols of one voice of a page and returns them with the triplets
    which were read as plain notes restored.
    """
    measures = _split_into_measures(symbols)
    meters = estimate_meters(measures, symbols)
    usual = _correct_meters(meters, [_get_length(measure) for measure in measures])
    plain = [
        _find_plain_notes(measure, meter or length)
        for measure, meter, length in zip(measures, meters, usual, strict=True)
    ]
    measures = [_with_plain_notes(m, notes) for m, notes in zip(measures, plain, strict=True)]
    chosen = _choose_by_breaks_or_meter(measures, symbols, meters)
    lengths = [
        _get_length(measure, frozenset().union(*triplets))
        for measure, triplets in zip(measures, chosen, strict=True)
    ]
    chosen = _choose_by_breaks_or_meter(measures, symbols, _correct_meters(meters, lengths))
    shown = _count_by_note_value(symbols, chosen) + _count_recognized(symbols)
    triplets = {
        index
        for in_measure in chosen
        for indices in in_measure
        if shown[_note_value(symbols, indices)] >= _MIN_TRIPLETS_ON_A_PAGE
        for index in indices
    }
    staffs = []
    for measure, in_measure, meter in zip(
        measures, chosen, _correct_meters(meters, lengths), strict=True
    ):
        found = frozenset().union(*in_measure) & triplets
        restored = [
            [(v, d * 2 / 3 if index in found else d, index) for v, d, index in chord]
            for chord in measure
        ]
        staffs.append(_find_staff_of_triplets(restored, symbols, meter))
    shown += Counter(
        staff[0]
        for staff, in_measure in zip(staffs, chosen, strict=True)
        if staff is not None and not in_measure  # otherwise it is counted already
    )
    by_staff = {
        index: staff[0]
        for staff in staffs
        if staff is not None and shown[staff[0]] >= _MIN_TRIPLETS_ON_A_PAGE
        for index in staff[1]
    }
    not_in_triplet = frozenset().union(*plain)
    restored = [
        _as_triplet_of(symbol, by_staff[i])
        if i in by_staff
        else _as_triplet(symbol)
        if i in triplets
        else _as_plain(symbol)
        if i in not_in_triplet
        else symbol
        for i, symbol in enumerate(symbols)
    ]
    return _lengthen_to_the_beat(_complete_triplets(restored))


def _lengthen_to_the_beat(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    A plain note printed under a whole triplet is often read as its first two thirds, e.g. a
    quarter as a triplet quarter. Its voice then falls silent just before the next beat.
    """
    plain: set[int] = set()
    for measure in _split_into_measures(symbols):
        for chord, voice, duration, index in [
            (i, *note) for i, chord in enumerate(measure) for note in chord
        ]:
            if _TRIPLET.match(symbols[index].rhythm) is None:
                continue
            starts = [start for start, _ in _play(measure)]
            start, end, beat = (starts[chord] + duration * n / 2 for n in (0, 2, 3))
            in_voice = {t for t, c in zip(starts, measure, strict=True) if voice in {n[0] for n in c}}
            following = min((t for t in in_voice if t > start), default=_get_length(measure))
            if following != beat or (start / (beat - start)).denominator != 1:
                continue
            staff = voice.rstrip("2")
            in_staff = {
                t for t, c in zip(starts, measure, strict=True) if staff in {n[0].rstrip("2") for n in c}
            }
            # The last third can be there, read as another voice of the staff
            if end in in_staff and not any(start < t < end for t in in_staff):
                continue
            longer = _with_plain_notes(measure, frozenset({index}))
            if [t for t, _ in _play(longer)] == starts and _get_length(longer) == _get_length(
                measure
            ):
                plain.add(index)
    return [_as_plain(symbol) if i in plain else symbol for i, symbol in enumerate(symbols)]

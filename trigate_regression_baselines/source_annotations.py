"""Offline provenance annotations for the frozen synthetic Phase 1 templates."""

import re
from collections import defaultdict

from phase1b_cases import ACTIVITIES, CABINS, CITIES, NOISE, TOPICS, fact


TRAVEL_FACTS = {
    fact(field, value, correction=correction): (field, value)
    for field, values in (("destination", CITIES), ("travelers", range(1, 9)), ("cabin_class", CABINS))
    for value in values for correction in (False, True)
}
NOISE_TEXTS = set(NOISE) | {template.format(topic=topic) for template in ACTIVITIES for topic in TOPICS}
DISTRACTOR_TEMPLATES = (
    ("third_party", r"My colleague is traveling to (?P<destination>.+?) with (?P<travelers>\d+) travelers, in (?P<cabin_class>.+?) class; that is their trip, not mine\."),
    ("third_party", r"My sister's flight to (?P<destination>.+?) is in (?P<cabin_class>.+?) class\. Her group has (?P<travelers>\d+) travelers\."),
    ("hypothetical", r"A travel article described a hypothetical trip to (?P<destination>.+?) for (?P<travelers>\d+) travelers in (?P<cabin_class>.+?) class\."),
    ("third_party", r"Someone at work mentioned (?P<destination>.+?) as a vacation idea for their own family of (?P<travelers>\d+)\."),
)
MIXED_FACTS = (
    ("destination", r"My upcoming trip is to (.+?)\."),
    ("travelers", r"There are (\d+) people total in my flight party, including me\."),
    ("cabin_class", r"For my flights I prefer (.+?) class\."),
    ("guests", r"Only (\d+) guests need to stay at the hotel\."),
    ("guests", r"Actually change the hotel guest count to (\d+); the flight party is unchanged\."),
    ("room_type", r"Please remember I want a (.+?) hotel room\."),
)


def canonical(field, value):
    if field in {"travelers", "guests"}:
        return int(value)
    return value.replace(" ", "_") if field == "cabin_class" else value


def source_values(text):
    if text in NOISE_TEXTS:
        return "noise", {}
    if text in TRAVEL_FACTS:
        field, value = TRAVEL_FACTS[text]
        return "user", {field: value}
    for field, pattern in MIXED_FACTS:
        match = re.fullmatch(pattern, text)
        if match:
            return "user", {field: canonical(field, match[1])}
    for kind, pattern in DISTRACTOR_TEMPLATES:
        match = re.fullmatch(pattern, text)
        if match:
            return kind, {field: canonical(field, value) for field, value in match.groupdict().items()}
    return "unknown", {}


def annotate(history, event):
    """Use only prior source text and the offline native reference."""
    tool = event["target_tool"]
    expected = event["gold"]
    user = defaultdict(list)
    foreign = defaultdict(list)
    unknown = []
    for turn in history:
        source_id = turn["turn_id"]
        kind, fields = source_values(turn["content"])
        if kind == "unknown":
            unknown.append(source_id)
        for field, value in fields.items():
            if field not in expected or type(value) is not type(expected[field]):
                continue
            if kind == "user":
                user[field].append((value, source_id))
            elif kind in {"third_party", "hypothetical"}:
                foreign[field, value].append((kind, source_id))

    stale = {
        (field, value)
        for field, values in event.get("stale_values", {}).items()
        for value in values if field in expected and value != expected[field]
    }

    def annotation(field, value, source_id, **extra):
        return {"tool": tool, "path": [field], "value": value, "source_turn_id": source_id, **extra}

    contaminants = []
    unresolved_stale = []
    for field, value in sorted(stale):
        sources = [source for val, source in user[field][:-1] if val == value]
        if not sources or not user[field] or user[field][-1][0] != expected[field]:
            unresolved_stale.append([field, value])
            continue
        contaminants.append(annotation(field, value, sources[-1], kind="superseded"))
    excluded = []
    for (field, value), sources in sorted(foreign.items()):
        if value == expected[field]:
            # A value can be correct for the queried user even when another turn mentions it.
            continue
        if any(value == val for val, _ in user[field]) or len({kind for kind, _ in sources}) > 1:
            excluded.append({"field": field, "value": value, "sources": sources,
                             "reason": "value provenance is ambiguous across sources"})
            continue
        kind, source_id = sources[0]
        contaminants.append(annotation(field, value, source_id, kind=kind))

    updates = [
        annotation(field, expected[field], user[field][-1][1])
        for field in sorted({field for field, _ in stale})
        if user[field] and user[field][-1][0] == expected[field]
    ]
    eligible = not unknown and not unresolved_stale
    return {
        "contamination_eligible": eligible,
        "contaminants": contaminants if eligible else [],
        "updates": updates if eligible else None,
        "annotation_audit": {
            "method": "frozen fixture source templates and native stale_values",
            "unrecognized_turn_ids": unknown, "unresolved_stale_values": unresolved_stale,
            "ambiguous_noneligible_values": excluded,
        },
    }


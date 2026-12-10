"""Multi-ask detection in code. Owner: M4.

The 3B parse model never fills secondary_intents (Colab runs 6-11, MA-01..MA-04 0/4), although the parse
prompt shows an example. So code finds the requests: the message is cut into clauses, and each clause is
matched against a few cue phrases. Two different requests in two different clauses make a multi-ask;
"book my washer, it's under warranty" (both cues in one clause) stays one request.

Each request then runs on its own (manager._multi_ask): lookups first, then at most one change proposal,
then a preference to save with consent. Dates and windows the parse left out are read from the text.
"""
import re
from datetime import date

# Clause boundaries: sentence ends, "and"/"also"/"plus"/"then", and "if it is"/"if so" (a condition).
_CLAUSE_SPLIT = re.compile(r"[?!.;]+(?:\s+|$)|,?\s+\b(?:and|also|plus|then)\b\s+|\bif (?:it is|it's|so|yes)\b,?",
                           re.I)
_CUES = (
    ("check_warranty", re.compile(r"\bwarrant(?:y|ies)\b", re.I)),
    ("visit_status", re.compile(r"\bstatus\b|\bwhen is\b|\bwhat time is\b", re.I)),
    ("cancel_visit", re.compile(r"\bcancel\b", re.I)),
    ("book_visit", re.compile(r"\bbook\b|\bsend (?:someone|a technician)\b", re.I)),
    ("memory_update", re.compile(r"\bI(?: would|'d)? (?:prefer|like)\b", re.I)),
)
_VISIT_ID = re.compile(r"\bV-\d{3,}\b", re.I)
CONDITIONAL_RE = re.compile(r"\bif (?:it is|it's|so|yes|it still is)\b", re.I)
READ_INTENTS = ("check_warranty", "visit_status")
WRITE_INTENTS = ("book_visit", "cancel_visit", "reschedule")

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAY_MONTH = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r"(?!\w)", re.I)
_MONTH_DAY = re.compile(r"\b" + _MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)
_DAY_CHOICE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s*(?:or|to|and|-)\s*\d{1,2}(?:st|nd|rd|th)?\s+" + _MON, re.I)
_ISO = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")
_WINDOW = re.compile(r"\b(morning|afternoon|evening)s?\b|\b(tonight)\b", re.I)


def clauses(text: str) -> list[str]:
    return [c for c in (p.strip() for p in _CLAUSE_SPLIT.split(text or "")) if c]


def requests_in(text: str) -> list[str]:
    """The intents of a multi-ask message in the order asked, or [] when it is one request.

    Cancel plus book with a visit id ("cancel V-3002 and book the oven again for 15 December") becomes one
    reschedule, so the result can be a single intent. A status question needs a visit id in the message."""
    found: list[tuple[int, str]] = []
    for n, clause in enumerate(clauses(text)):
        for intent, cue in _CUES:
            if cue.search(clause):
                found.append((n, intent))
    if not _VISIT_ID.search(text or ""):
        found = [(n, i) for n, i in found if i != "visit_status"]
    if len({n for n, _ in found}) < 2 or len({i for _, i in found}) < 2:
        return []
    intents = list(dict.fromkeys(i for _, i in found))
    if "cancel_visit" in intents and "book_visit" in intents and _VISIT_ID.search(text):
        intents[intents.index("cancel_visit")] = "reschedule"
        intents.remove("book_visit")
    return intents


def date_in(text: str, today: date) -> str | None:
    """The one date the message names ("10 December", "Dec 15th", "2026-12-15"), as YYYY-MM-DD, or None.
    A day and month without a year is the next such date from today."""
    if _DAY_CHOICE.search(text or ""):                              # "10 or 12 December": not one date
        return None
    found = set()
    for m in _ISO.finditer(text or ""):
        found.add((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for day, mon in [(m.group(1), m.group(2)) for m in _DAY_MONTH.finditer(text or "")] + \
                    [(m.group(2), m.group(1)) for m in _MONTH_DAY.finditer(text or "")]:
        month = _MONTHS.index(mon[:3].lower()) + 1
        year = today.year + (1 if (month, int(day)) < (today.month, today.day) else 0)
        found.add((year, month, int(day)))
    if len(found) != 1:
        return None
    try:
        return date(*found.pop()).isoformat()
    except ValueError:                                              # "31 February"
        return None


def window_in(text: str) -> str | None:
    """The one time window the message names, or None ("tonight" is the evening)."""
    found = {(m.group(1) or "evening").lower() for m in _WINDOW.finditer(text or "")}
    return found.pop() if len(found) == 1 else None

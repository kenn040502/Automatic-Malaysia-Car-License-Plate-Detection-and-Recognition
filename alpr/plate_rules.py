"""Malaysian number-plate rules: OCR post-correction and validity checking (Extension 1).

Standard Malaysian plates follow   PREFIX  NUMBER  [SUFFIX]
    PREFIX  1-3 letters; the first letter is the state/territory code (W = Kuala Lumpur, Q = Sarawak, ...)
    NUMBER  1-9999, no leading zero
    SUFFIX  optional single letter (e.g. WD 4567 C)
Letters I and O are not issued in the series (they look like 1 and 0), and Z is reserved for the military.

Sources: JPJ plate registration guide linked from the assignment brief, and the summary in
https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_Malaysia . JPJ does not publish the full
rule text, so treat the result as "format check", not a legal ruling. Special/vanity series are listed in
SPECIAL_PREFIXES and can be extended.
"""
import re
from dataclasses import dataclass, field
from itertools import product

# First letter of a standard plate -> where it is registered.
STATE_CODES = {
    "A": "Perak", "B": "Selangor", "C": "Pahang", "D": "Kelantan", "F": "Putrajaya", "H": "Taxi",
    "J": "Johor", "K": "Kedah", "L": "Labuan", "M": "Melaka", "N": "Negeri Sembilan", "P": "Penang",
    "Q": "Sarawak", "R": "Perlis", "S": "Sabah", "T": "Terengganu", "V": "Kuala Lumpur", "W": "Kuala Lumpur",
    "Z": "Military",
}
# Known special-issue (vanity) series that do not follow the standard pattern.
SPECIAL_PREFIXES = ("PUTRAJAYA", "MALAYSIA", "PATRIOT", "1M4U", "G1M", "VIP", "SUKOM")

STANDARD = re.compile(r"^([A-Z]{1,3})([1-9][0-9]{0,3})([A-Z]?)$")

# Characters OCR commonly confuses, used to repair a reading so it fits the plate pattern.
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "T": "1", "Z": "2",
            "S": "5", "B": "8", "G": "6", "A": "4"}
TO_LETTER = {"0": "D", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A", "7": "T"}


@dataclass
class PlateCheck:
    text: str                 # corrected text
    status: str               # "valid", "special" or "invalid"
    region: str = ""
    reasons: list = field(default_factory=list)

    @property
    def label(self) -> str:
        return {"valid": "✅ Valid", "special": "⭐ Special series", "invalid": "⚠️ Invalid"}[self.status]

    def describe(self) -> str:
        return "; ".join(self.reasons) if self.reasons else (self.region or "")


def clean(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def correct(text: str, max_changes: int = 2) -> str:
    """Repair common OCR confusions so the reading fits PREFIX-NUMBER-SUFFIX.

    Tries every split of the string into prefix / number / suffix and swaps look-alike characters
    (O->0 in the number, 8->B in the letters, ...). Picks the split needing the fewest swaps.
    Readings that already fit, special series, and readings that need too many swaps are returned unchanged.
    """
    text = clean(text)
    if not text or STANDARD.match(text) or text.startswith(SPECIAL_PREFIXES):
        return text

    best, best_cost = text, max_changes + 1
    n = len(text)
    for p, s in product(range(1, 4), range(0, 2)):
        m = n - p - s
        if not 1 <= m <= 4:
            continue
        parts, cost, ok = [], 0, True
        for chunk, want_digit in ((text[:p], False), (text[p:p + m], True), (text[p + m:], False)):
            out = []
            for ch in chunk:
                if ch.isdigit() != want_digit:
                    table = TO_DIGIT if want_digit else TO_LETTER
                    if ch not in table:
                        ok = False
                        break
                    ch, cost = table[ch], cost + 1
                out.append(ch)
            if not ok:
                break
            parts.append("".join(out))
        candidate = "".join(parts) if ok else ""
        if ok and cost < best_cost and STANDARD.match(candidate):
            best, best_cost = candidate, cost
    return best


def check(text: str) -> PlateCheck:
    """Classify a (corrected) plate reading and explain why."""
    text = clean(text)
    if len(text) < 2:
        return PlateCheck(text, "invalid", reasons=["too short to be a plate (or unreadable)"])

    for special in SPECIAL_PREFIXES:
        if text.startswith(special):
            rest = text[len(special):]
            if rest and not re.fullmatch(r"[1-9][0-9]{0,3}[A-Z]?", rest):
                return PlateCheck(text, "invalid", reasons=[f"'{special}' series must be followed by 1-9999"])
            return PlateCheck(text, "special", region=f"{special} special series")

    reasons = []
    m = re.fullmatch(r"([A-Z]+)([0-9]+)([A-Z]*)", text)
    if not m:
        return PlateCheck(text, "invalid",
                          reasons=["does not follow letters-numbers-letter layout (e.g. WXY 1234 or WD 4567 C)"])
    prefix, number, suffix = m.groups()

    if len(prefix) > 3:
        reasons.append(f"prefix '{prefix}' has more than 3 letters")
    if number.startswith("0"):
        reasons.append("number has a leading zero")
    if len(number) > 4:
        reasons.append("number is longer than 4 digits (max 9999)")
    if len(suffix) > 1:
        reasons.append(f"suffix '{suffix}' has more than 1 letter")

    first = prefix[0]
    region = STATE_CODES.get(first, "")
    if prefix.startswith("KV"):
        region = "Langkawi"
    if not region:
        reasons.append(f"'{first}' is not a state/territory code")

    series = prefix[1:] + suffix
    for bad, why in (("I", "looks like 1"), ("O", "looks like 0")):
        if bad in series:
            reasons.append(f"letter {bad} is not issued in plate series ({why})")
    if "Z" in series and first != "Z":
        reasons.append("letter Z is reserved for military plates")

    return PlateCheck(text, "invalid" if reasons else "valid", region=region, reasons=reasons)


def read_and_check(raw: str) -> PlateCheck:
    """OCR text -> corrected text + validity."""
    return check(correct(raw))

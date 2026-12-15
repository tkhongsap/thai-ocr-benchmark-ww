"""Fixed UC012.1 assembly for the optimized UC012.9 accuracy arm."""
import json
from pathlib import Path
import re

from . import scoring

SETTINGS = json.loads((Path(__file__).resolve().parents[1] / "configs/merge.json").read_text(encoding="utf-8"))
ORDER = SETTINGS["order"]
DIGIT = re.compile(r"\d")
SPLIT = re.compile(r"\n|<br\s*/?>|</t[dh]>|</tr>|\|")


def numbers(text):
    """The numbers of a whole reading, as the rules were tuned. Known limit: the clean-up removes spaces and
    line breaks first, so numbers with nothing but space between them count as one token (a column of chart
    values is one number here). The score does not share this limit; it counts key line by key line. Counting
    line by line here triggers more pages and needs its own tuning run."""
    return scoring.critical(scoring.canonical(text))


def lines(text):
    """Cleaned lines of a reply; table cells and rows count as lines."""
    return [c for c in (scoring.canonical(raw) for raw in SPLIT.split(text)) if c]


def usable(text, fields):
    """A reading counts when the reply finished normally and holds text."""
    return isinstance(text, str) and bool(text.strip()) and fields.get("finish_reason") == "stop"


def triggered(readings):
    first, second = readings["typhoon"], readings.get("qwen")
    if second is None:
        return True
    a, b = numbers(first), numbers(second)
    return sum(((a - b) + (b - a)).values()) >= SETTINGS["trigger"]["numbers_differ_at_least"]


def plain_pick(readings):
    second = readings.get("qwen")
    if second is None:
        return "typhoon"
    first_count, second_count = sum(numbers(readings["typhoon"]).values()), sum(numbers(second).values())
    more = second_count - first_count >= SETTINGS["plain_pick"]["qwen_when_numbers_more_by"]
    return "qwen" if more and second_count >= first_count else "typhoon"


def confirmed_pick(readings):
    """The reading with the most numbers that another reading also holds. Ties: the configured order."""
    have = [name for name in ORDER if readings.get(name) is not None]
    if len(have) < 2:
        return plain_pick(readings)
    counts = {name: numbers(readings[name]) for name in have}

    def support(name):
        return sum(min(count, max(counts[other][token] for other in have if other != name))
                   for token, count in counts[name].items())
    return max(have, key=lambda name: (support(name), -have.index(name)))


def merged(readings, base):
    """(text, lines added): the base reading, cleaned, plus the donor lines with a digit that it lacks."""
    rule = SETTINGS["merge"]
    text, added = scoring.canonical(readings[base]), []
    for donor in rule["donors"]:
        if donor == base or readings.get(donor) is None:
            continue
        for line in lines(readings[donor]):
            if len(line) < rule["min_line_characters"] or (rule["digits_only"] and not DIGIT.search(line)):
                continue
            grid = list(text + "".join(added))
            distance = scoring.find(line, grid)[0] if grid else len(line)
            if 2 * distance > len(line):
                added.append(line)
    return "\n".join([text] + added), len(added)


def assemble(readings):
    """(page text, record) from {reader: usable text}. typhoon must be present. Reads no key."""
    if readings.get("typhoon") is None:
        raise ValueError("No usable first reading.")
    if not triggered(readings):
        base = plain_pick(readings)
        return readings[base], {"triggered": False, "base": base, "lines_added": 0}
    base = confirmed_pick(readings)
    text, added = merged(readings, base)
    return text, {"triggered": True, "base": base, "lines_added": added}

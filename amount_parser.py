import re
from decimal import Decimal

import regex_baseline as base


SPACE = r"[ \t\u00a0\u202f]"
MILLION = r"(?:миллион(?:а|ов)?|милион(?:а|ов)?|мильон|млн|мил|мл|лям(?:а|ов)?|кк|м)"
THOUSAND = r"(?:тысяч(?:а|и|у)?|тысч|тыс|тыщ|тыч|тис|тыр|[ткk])"
MONEY = r"(?:рублей|рубля|рубль|руб|рэ|р|₽|\$|€)"
NUMBER = rf"(?:\d+(?:[.,]\d+)?(?:{SPACE}+\d{{3}}(?!\d))+|\d+(?:['’]\d{{3}})+|\d{{1,3}}(?:[.,]{SPACE}*\d{{3}}){{2,}}|\d+(?:[.,]\d+)?)"
START = r"(?:(?<![\w#:/])|(?<=\bза))"
END = r"(?:(?!\w)|(?=забер|отдад|продад|готов|могу|куп|договор|рассматр|налич|сниму|можно))"
BASIC = re.compile(
    rf"{START}(?P<number>{NUMBER})(?:{SPACE}*(?P<scale>{MILLION}|{THOUSAND}))?"
    rf"(?:\.?{SPACE}*(?P<currency>{MONEY}))?{END}", re.I
)
TAIL_WORD = "(?:" + "|".join(sorted(base.VALUES, key=len, reverse=True)) + ")"
COMPOUND = re.compile(
    rf"{START}(?:(?P<head>\d+){SPACE}*)?(?P<million>{MILLION})"
    rf"{SPACE}*(?P<tail>\d+(?:[.]\d{{3}})?|{TAIL_WORD}(?:{SPACE}+{TAIL_WORD})?)"
    rf"(?:{SPACE}*(?P<thousand>{THOUSAND}))?(?:\.?{SPACE}*(?P<currency>{MONEY}))?(?!\w)", re.I
)
REVERSE = re.compile(rf"{START}(?:тысяч[аи]?|тыс){SPACE}+(?:за{SPACE}+)?(?P<tail>\d+|{TAIL_WORD})(?!\w)", re.I)
PERIOD = re.compile(r"(?:руб|тыс|млн|мил|т\. *р)$", re.I)
RATE = re.compile(r"(?:\s*/\s*(?:месяц|мес|час|м2)|[ \t]+в[ \t]+(?:месяц|сутки)|[ \t]+за[ \t]+(?:квадрат|куб|человека))\b", re.I)


def legacy_amounts(text):
    end = 0
    for start in base.AMOUNT_START.finditer(text):
        pos = start.start()
        if pos < end:
            continue
        match = base.AMOUNT.match(text, pos)
        if not match or not match.group().strip():
            continue
        end = match.end()
        value = base.numeric_value(match)
        if value is None:
            continue
        if re.search(r"т\. *р$", match.group(), re.I) and text[end:end + 1] == ".":
            end += 1
        yield pos, end, value, bool(match["scale"]), bool(match["currency"])


def number_value(raw):
    if not raw[0].isdigit():
        return Decimal(sum(base.VALUES[word] for word in raw.lower().split()))
    groups = raw.split()
    if len(groups) > 1 and len(groups[-1]) == 3 and groups[-1].isdigit():
        compact = re.sub(r"\D", "", raw)
    else:
        compact = re.sub(r"[\s'’]", "", raw)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+|\d{1,3}(?:[.,]\d{3}){2,}", compact):
            compact = re.sub(r"[.,]", "", compact)
    return Decimal(compact.replace(",", "."))


def expanded_amounts(text):
    amounts = {(i, j): (v, s, c) for i, j, v, s, c in legacy_amounts(text)}
    for match in BASIC.finditer(text):
        value = number_value(match["number"])
        scale = match["scale"]
        if scale:
            value *= 1000000 if re.fullmatch(MILLION, scale, re.I) else 1000
        amounts.setdefault(match.span(), (value, bool(scale), bool(match["currency"])))
    for match in COMPOUND.finditer(text):
        tail = number_value(match["tail"])
        if tail < 1000 or match["thousand"]:
            tail *= 1000
        value = Decimal(match["head"] or 1) * 1000000 + tail
        amounts[match.span()] = value, True, bool(match["currency"])
    for match in REVERSE.finditer(text):
        amounts[match.span()] = number_value(match["tail"]) * 1000, True, False
    for (start, end), details in list(amounts.items()):
        if text[end:end + 1] == "." and PERIOD.search(text[start:end]):
            amounts[start, end + 1] = details
        rate = RATE.match(text, end)
        if rate:
            amounts[start, rate.end()] = details
    for (start, end), details in sorted(amounts.items()):
        yield start, end, *details

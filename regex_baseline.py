import argparse
import csv
import json
import re
from decimal import Decimal


def pattern(expression):
    return re.compile(expression, re.IGNORECASE)


UNITS = {
    "один": 1, "одну": 1, "одна": 1, "два": 2, "две": 2, "три": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8,
    "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
    "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
}
TENS = dict(zip("двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(), range(20, 100, 10)))
HUNDREDS = dict(zip("сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(), range(100, 1000, 100)))
VALUES = UNITS | TENS | HUNDREDS
SPACE = r"[ \t\u00a0\u202f]"
MILLION = r"(?:миллион(?:а|ов)?|млн|лям(?:а|ов)?)"
THOUSAND = r"(?:тысяч(?:а|и|у)?|тыс|тыщ|[ткk])"
SCALE = rf"(?:{MILLION}|{THOUSAND})"
CURRENCY = r"(?:₽|руб(?:лей|ля|ль)?|р)"
DIGITS = rf"(?:\d{{1,3}}(?:{SPACE}\d{{3}})+(?:[.,]\d+)?|\d+(?:[.,]\d+)*)"
WORD = "(?:" + "|".join(sorted(VALUES, key=len, reverse=True)) + ")"
NUMBER = rf"(?:{DIGITS}|{WORD}(?:{SPACE}+{WORD}){{0,2}})"
AMOUNT = pattern(
    rf"(?<![\w#:/])(?P<number>{NUMBER})?"
    rf"(?P<scale>{SPACE}*{SCALE}(?![а-яёa-z])|{SPACE}*т(?=[р₽]))?"
    rf"(?P<currency>(?:\.?{SPACE}*){CURRENCY}(?!\w))?"
    rf"(?!\w)"
)
AMOUNT_START = pattern(rf"(?<![\w#:/])(?=\d|{WORD}\b|{MILLION}\b|тысяч[ау]\b)")
BEFORE = pattern(
    r"\b(?:бюджет(?:ом)?|на руках|максимум|предел|потолок|рассчитыва[юл]|"
    r"(?:могу|готов[аы]?) (?:дать|предложить|заплатить)|можем предложить|лимит|по цене до|у меня (?:только|есть)|предлагаю|предложу|уложиться в)"
    r"\s*(?:(?:примерно|только|до|около|в пределах)\s+)?[:—-]?\s*$"
)
AFTER = pattern(
    r"^[\s.,!?—-]*(?:(?:сегодня|завтра|наличными|наличкой|сразу|сейчас|готов[аы]?|"
    r"могу|сможете|можете|не)\s+){0,3}(?:забер[уыём]|беру|возьм[уё]|купл[юя]|купить|"
    r"забрать|взять|отда(?:дите|шь|те)|уступи|продадите|продашь|продайте|"
    r"договоримся|устроит|интересно|интересует|возможно|предложить|продать|наличными|рассмотрите|сдадите|пойд[её]т)"
)
BAD_LEFT = pattern(
    r"(?:\b(?:доставк\w*|скидк\w*|доплат\w*|пересыл\w*|предоплат\w*|залог\w*|"
    r"продают|продаю|купил[аи]?|покупал[аи]?|видел[аи]?|брали|брал[аи]?|"
    r"из|не|довезли|продал[аи]?|на сайте|в магазине|на авито|в объявлении)\s*(?:\w+\s+){0,2}(?:за|до|в|на)?\s*)$"
)
BAD_RIGHT = pattern(
    r"^\s*(?:[-:/]\s*\d|[.,]\d|\s*(?:дн\w*|день|сут\w*|недел\w*|час\w*|минут\w*|"
    r"лет|год\w*|месяц\w*|кг|км|см|мм|метр\w*|кв|размер\w*|класс\w*|штук\w*|"
    r"человек\w*|досок|гб|gb|процент\w*|скидк\w*|доплат\w*|доставк\w*)\b|%|"
    r"не\s+(?:забер\w*|куплю|возьму|готов\w*|подходит|устраивает)|(?:дорого|дороговато)\b)"
)
PRICE_QUESTION = pattern(r"\b(?:бюджет|цен[ауеы]|предлагаете|предложите|торг|готовы (?:дать|предложить|заплатить))\b")
SHORT = pattern(r"^\s*(?:(?:добрый (?:день|вечер)|здравствуй(?:те)?|привет|а|ну|до|максимум|торг)\b[\s!?,.:]*)*$")
OFFER_PREFIX = pattern(
    r"\b(?:готов[аы]?|купить|куплю|купил[аи]? бы|взял[аи]? бы|взять|возьму|забрать|"
    r"заберу|отдадите|продадите|договоримся|рассмотрите|предложить|предлагаю|можно)"
    r"(?:\s+\w+){0,4}\s+за\s*$"
)
SHORT_FOR = pattern(r"(?:^|[.!?\n])\s*(?:(?:а|ну|хотя бы|может|здравствуйте|добрый день)[\s,]+)*за\s*$")
RANGE = pattern(r"(?:[-–—]|\bдо)\s*$")


def numeric_value(match):
    raw = (match["number"] or "").lower()
    if raw and raw[0].isdigit():
        compact = re.sub(SPACE, "", raw)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", compact):
            compact = compact.replace(".", "")
        if compact.count(".") + compact.count(",") > 1:
            return None
        value = Decimal(compact.replace(",", "."))
    else:
        value = Decimal(sum(VALUES[word] for word in raw.split()) if raw else 1)
    scale = (match["scale"] or "").strip().lower()
    if not scale:
        return value
    return value * (1000000 if re.fullmatch(MILLION, scale) else 1000)


def mentions(text, previous):
    prior = None
    consumed = 0
    for start in AMOUNT_START.finditer(text):
        pos = start.start()
        if pos < consumed:
            continue
        match = AMOUNT.match(text, pos)
        if not match or not match.group().strip():
            continue
        consumed = match.end()
        left, right = text[:pos], text[consumed:]
        value = numeric_value(match)
        if value is None:
            continue
        explicit = BEFORE.search(left) or AFTER.search(right) or OFFER_PREFIX.search(left)
        if SHORT_FOR.search(left) and (
            re.fullmatch(r"[\s?.!,]*", right) or re.search(r"\?", right[:60])
            or RANGE.match(right.lstrip()) or re.match(r"\s*(?:готов|сегодня|налич|заб|можно|смож|сдела)", right, re.I)
        ):
            explicit = True
        short = SHORT.fullmatch(left) and re.fullmatch(r"[\s.!?,]*", right)
        qualified = match["scale"] or match["currency"]
        in_range = prior and RANGE.fullmatch(text[prior[0]:pos].strip()) and (
            prior[1] or explicit or SHORT.fullmatch(text[:prior[2]]) or re.search(r"\bот\s*$", text[:prior[2]], re.I)
        )
        prior = consumed, bool(explicit), pos
        if BAD_LEFT.search(left) or BAD_RIGHT.search(right) or re.search(r"\d[.:/]$", left):
            continue
        if not (explicit or in_range or short and (qualified or "?" in right or PRICE_QUESTION.search(previous) or (value >= 100 and not previous))):
            continue
        end = consumed
        if re.search(r"т\. *р$", match.group(), re.I) and right.startswith("."):
            end += 1
        yield value, text[pos:end]


def predict(messages):
    best_value = None
    best_text = "NONE"
    previous = ""
    for message in messages:
        text = message["text"]
        if not message["side"]:
            for value, span in mentions(text, previous):
                if best_value is None or value > best_value:
                    best_value, best_text = value, span
        previous = text
    return best_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--output")
    args = parser.parse_args()
    with open(args.input, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        labeled = "target" in reader.fieldnames
        if not labeled and not args.output:
            parser.error("Укажите --output для файла без target")
        results = []
        total = correct = positives = extracted = exact_prices = 0
        for row in reader:
            answer = predict(json.loads(row["payload"]))
            if args.output:
                results.append((row["chat_id"], answer))
            if labeled:
                target = row["target"]
                total += 1
                correct += answer == target
                positives += target != "NONE"
                extracted += answer != "NONE"
                exact_prices += answer == target and target != "NONE"
        if labeled:
            for label, hits, count in [
                ("Exact match", correct, total),
                ("Price precision", exact_prices, extracted),
                ("Price recall", exact_prices, positives),
            ]:
                score = f"{hits / count:.2%}" if count else "n/a"
                print(f"{label}: {hits}/{count} ({score})")
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("chat_id", "target"))
            writer.writerows(results)


if __name__ == "__main__":
    main()

"""Deterministic revenue scenarios using the observed counts and revenue in cents."""

from fractions import Fraction
import re


FACTORS = {
    "visits": r"traffic|visits|sessions|трафик\w*|визит\w*",
    "conversion": r"conversion(?: rate)?|конверси\w*",
    "orders": r"orders|order volume|order count|(?:количество |число )?заказ\w*",
    "order_value": r"average order value|aov|средн\w+ чек\w*",
    "basket_size": r"units per order|basket size|размер\w* корзин\w*|товар\w* в заказе",
    "units": r"units sold|quantity|проданн\w* единиц\w*|объ[её]м\w* продаж",
    "unit_revenue": r"revenue per unit|unit price|price|цен[аыуеой]*|выручк\w* за единицу",
}
_FACTOR = re.compile(r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in FACTORS.items()) + r")\b", re.I)
_WHAT_IF = re.compile(r"\b(?:what[ -]if|what (?:would|will|happens) .{0,60}\bif|how much .{0,60}\bif|"
                      r"что (?:будет|произойдёт).{0,50}если|что,? если|как изменится .{0,40}если|"
                      r"сколько .{0,50}(?:если|при))\b", re.I)
_GOAL = re.compile(
    r"(?:what (?:average order value|aov) (?:is needed|is required|do (?:we|i) need) (?:to (?:reach|hit)|for) "
    r"(?:a )?(?:revenue (?:of )?)?|какой средний чек (?:нужен|необходим) (?:для (?:достижения )?выручки|"
    r"чтобы получить выручку) (?:в )?)([\d ,]+(?:\.\d{1,2})?)(?: in revenue)?", re.I)
_PREFIX = re.compile(
    r"(?:what[ -]if|what happens to (?:our )?revenue if|what (?:would|will) (?:happen to (?:our )?revenue|(?:our )?revenue be) if|"
    r"how much (?:revenue )?(?:would|will) we (?:earn|make|generate) if|"
    r"что,? если|что будет(?: с выручкой)?,? если|как изменится выручка,? если|сколько мы заработаем(?:,? если| при)) ", re.I)
_MOVE = re.compile(r"(?:we |мы )?(?:(?P<up>increases?|rises?|grows?|raise|boost|увелич\w*|выраст\w*|"
                   r"повыс\w*|восстанов\w*|росте)|(?P<down>falls?|drops?|decreases?|reduce|сниз\w*|упад\w*|"
                   r"уменьш\w*)|(?P<set>is|reaches|hits|будет|составит))", re.I)
_VALUE = re.compile(r"(?:(by|to|на|до)\s*)?([+-]?\d{1,12}(?:[.,]\d{1,4})?)\s*(%)?", re.I)


def is_scenario(question):
    text = " ".join(question.split()).rstrip("?.!")
    return bool(_GOAL.fullmatch(text) or (_WHAT_IF.search(text) and
                (_FACTOR.search(text) or re.search(r"\b(?:revenue|выручк\w*)\b", text, re.I))))


def parse_scenario(question):
    """Return {factor: [mode, decimal string]}. Reject unconsumed qualifiers or units."""
    text = " ".join(question.split()).rstrip("?.!")
    goal = _GOAL.fullmatch(text)
    if goal:
        value = goal[1].strip()
        if re.fullmatch(r"(?:\d{1,12}|\d{1,3}(?:[ ,]\d{3}){1,3})(?:\.\d{1,2})?", value):
            return {"order_value": ["goal", re.sub("[ ,]", "", value)]}
        return None
    prefix = _PREFIX.match(text)
    if not prefix:
        return None
    plan = {}
    for clause in re.split(r"\s+(?:and|и)\s+", text[prefix.end():], flags=re.I):
        match = _FACTOR.search(clause)
        if not match or match.lastgroup in plan:
            return None
        key = match.lastgroup
        rest = (clause[:match.start()] + clause[match.end():]).strip()
        move = _MOVE.match(rest)
        number = _VALUE.fullmatch(rest[move.end():].strip() if move else rest)
        if not number:
            return None
        qualifier, raw, percent = number.groups()
        mode = (qualifier or "").lower()
        value = raw.replace(",", ".")
        if mode in {"to", "до"} or (not mode and move and move.lastgroup == "set"):
            if bool(percent) != (key == "conversion") or value.startswith(("-", "+")):
                return None
            plan[key] = ["to", value]
        elif percent and ((move and move.lastgroup in {"up", "down"}) or value.startswith(("+", "-"))):
            if move and raw.startswith(("-", "+")):
                return None
            plan[key] = ["by", ("-" if move and move.lastgroup == "down" else "") + value.lstrip("+")]
        else:
            return None
    return plan


def factor_values(base):
    """Conversion is displayed in percent. Money inputs are in major currency units."""
    revenue = Fraction(base["cents"], 100)
    values = {}
    if orders := base.get("orders"):
        values.update(orders=Fraction(orders), order_value=revenue / orders)
        if visits := base.get("visits"):
            values.update(visits=Fraction(visits), conversion=Fraction(100 * orders, visits))
    if units := base.get("units"):
        values.update(units=Fraction(units), unit_revenue=revenue / units)
        if orders:
            values["basket_size"] = Fraction(units, orders)
    return values


def compatible(keys):
    return not (("orders" in keys and {"visits", "conversion"} & keys)
                or ("order_value" in keys and {"basket_size", "unit_revenue"} & keys)
                or ("units" in keys and keys - {"units", "unit_revenue"}))


def simulate(base, plan):
    """Each change applies independently to the same base. Joint changes multiply."""
    values = factor_values(base)
    if not plan.keys() <= values.keys():
        raise ValueError("scenario_missing")
    if not compatible(plan.keys()):
        raise ValueError("scenario_overlap")
    combined = Fraction(base["cents"])
    impacts = {}
    for key, (mode, raw) in plan.items():
        value = Fraction(raw)
        if mode == "goal":
            if key != "order_value" or len(plan) != 1 or value <= 0:
                raise ValueError("scenario_range")
            # Minimum whole-cent basket that reaches the target with unchanged orders.
            value = Fraction(-(-value * 100 // base["orders"]), 100)
        elif mode == "by":
            value = values[key] * (1 + value / 100)
        elif mode != "to":
            raise ValueError("scenario_range")
        if value < 0 or (key == "conversion" and value > 100):
            raise ValueError("scenario_range")
        ratio = value / values[key]
        combined *= ratio
        standalone = round(base["cents"] * ratio)
        if standalone > 2**52:
            raise ValueError("scenario_range")
        impacts[key] = {"value": float(value), "delta": standalone - base["cents"]}
    if combined > 2**52:
        raise ValueError("scenario_range")
    return {"cents": round(combined), "delta": round(combined) - base["cents"], "impacts": impacts}

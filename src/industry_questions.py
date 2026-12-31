"""Resolve common industry terms into the existing, verified calculation grammar.

Only vocabulary and tokens from the request enter the grammar. Uploaded column
names are evidence for an interpretation, never snippets of question text.
"""

from dataclasses import dataclass
import re

from src.answer_filters import _SYMBOL
from src.column_semantics import business_columns, named_columns
from src.event_aggregates import COMPARISON, NUMBER


@dataclass(frozen=True)
class Request:
    text: str
    observation: str = ""


class Unresolved(ValueError):
    """The request is recognizable but the schema does not justify an answer."""


def _require(condition):
    if not condition:
        raise Unresolved()


def _one(columns, *names):
    # Include spelling variants even if there is also a literal match.
    def token(value):
        return re.sub(r"[\s_-]+", "", value.casefold())

    vocabulary = {token(name): name for name in names}
    choices = [vocabulary[token(column)] for column in columns if token(column) in vocabulary]
    _require(len(choices) == 1)
    return choices[0]


def _key(columns, noun):
    stem = {"presses": "press", "facilities": "facility", "classes": "class",
            "судов": "ship", "играх": "game"}.get(noun, noun.removesuffix("s"))
    _require(not named_columns(stem, columns))
    return _one(columns, *(stem + suffix for suffix in ("ID", "Key", "Number")))


def _observation(columns, noun):
    # A record could be one line of an order or one leg of a trip.
    if noun and noun not in {"record", "row"}:
        for stem in (noun, "Line", "LineItem", "Job", "Order", "Transaction"):
            _require(not any(named_columns(stem + suffix, columns)
                             for suffix in ("ID", "Key", "Number", "Count")))
    return noun


def _op(word):
    symbol = _SYMBOL.get(word, word)
    _require(symbol in {">", "<", ">=", "<=", "="})
    return symbol


def _volume(columns, phrase):
    if phrase == "kg of fish":
        _one(columns, "Fish")
        return _one(columns, "CatchKg", "FishKg", "FishWeightKg")
    _require(phrase in {"sheets", "tonnes", "liters", "litres", "logs", "units", "items",
                        "parcels", "packages", "copies", "words", "images", "pages", "bottles"})
    return _one(columns, phrase)


def _production(text, columns):
    # An explicit total is essential. A threshold on one job is a different test.
    if m := re.fullmatch(
            rf"how many ([a-z]+s) (supplied|produced|printed|yielded|delivered|processed) "
            rf"({COMPARISON}) ({NUMBER}) ([a-z]+|kg of fish)(?: each| apiece)? "
            r"(?:in total|across all (?:jobs|orders|records|shipments))(?: per ([a-z]+))?"
            r"((?: (?:in|during) (?:[a-z]+ )?\d{4})?)(?: by ([\w-]+))?", text):
        noun, verb, comparison, threshold, quantity, repeated, period, group = m.groups()
        key = _key(columns, noun)
        if repeated:
            _require(key == _key(columns, repeated))
        field = _volume(columns, quantity)
        _require(not any(named_columns(name, columns) for name in
                         (verb + quantity, quantity + verb, "total" + quantity)))
        suffix = f" by {group}" if group else ""
        return Request(f"count {key} with sum {field} {_op(comparison)} {threshold}{period}{suffix}")

    unique = r"(?:how many|count(?: the)?) (?:unique|distinct|different|separate) ([a-z]+s)"
    if m := re.fullmatch(unique + r" (?:calling|stopping|operating|working) (?:in|at) each ([\w-]+)", text):
        return Request(f"count distinct {_key(columns, m[1])} by {m[2]}")
    if m := re.fullmatch(unique + r" (produced|handled|processed|printed) ([\w-]+)( orders| jobs)?", text):
        # Bind a product label to its dimension rather than matching a location with the same name.
        names = ("Format", "OrderType", "Product") if m[4] else ("Ore", "Product", "Material", "Fish")
        category = _one(columns, *names)
        return Request(f"count distinct {_key(columns, m[1])} where {category} = {m[3]}")
    if m := re.fullmatch(r"how many ([a-z]+s) did we (?:get|receive|buy) ([\w-]+) from,? "
                         r"counting each ([a-z]+) once", text):
        key = _key(columns, m[1])
        _require(key == _key(columns, m[3]))
        category = _one(columns, "Fish", "Ore", "Product", "Material")
        return Request(f"count distinct {key} where {category} = {m[2]}")
    if m := re.fullmatch(r"(?:give me |show me )?(?:the )?(?:number|total) of ([a-z]+) printed "
                         r"(?:at|by|in) each ([\w-]+),? summed (?:over|across) (?:orders|jobs|records)", text):
        if not named_columns("printed" + m[1], columns) and not named_columns(m[1] + "printed", columns):
            _one(columns, "PrintDate")
            return Request(f"total {_volume(columns, m[1])} by {m[2]}")
    return None


# The same pair supports a weighted rate, a threshold on an entity total,
# or a comparison on a single observation. Never average row percentages.
_PAIRS = {
    "seats": (("SoldSeats", "SeatsSold"), ("Seats", "AvailableSeats", "TotalSeats"), "sold"),
    "cabins": (("BookedCabins", "CabinsBooked"), ("Cabins", "AvailableCabins", "TotalCabins"), "booked"),
    "units": (("LeasedUnits", "UnitsLeased"), ("Units", "AvailableUnits", "TotalUnits"), "leased"),
    "rooms": (("OccupiedRooms",), ("Rooms", "TotalRooms", "AvailableRooms"), "occupied"),
    "places": (("Attendance",), ("Places", "AvailablePlaces"), "filled"),
    "matches": (("Wins",), ("Matches",), "won"),
}


def _pair(columns, noun, verb=None):
    _require(noun in _PAIRS)
    used, offered, action = _PAIRS[noun]
    _require(not verb or verb == action)
    return _one(columns, *used), _one(columns, *offered)


def _capacity(text, columns):
    if m := re.fullmatch(r"(?:across (performances|records|rows|sailings), )?what (?:percentage|percent|share) "
                         r"of (?:available |all )?"
                         r"([a-z]+) (?:were )?([a-z]+) (?:on|at|in|for) each ([\w-]+)"
                         r"(?:[?.] weight by capacity|, weighted by capacity)", text):
        if m[1] == "performances":
            _require(m[2] == "seats")
        if m[1] == "sailings":
            _require(m[2] == "cabins")
        left, right = _pair(columns, m[2], m[3])
        return Request(f"overall {left} / {right} as a percentage by {m[4]}")
    if m := re.fullmatch(r"(?:в|у) скольких (играх|судов) (?:по итогам всех матчей|за все рейсы вместе|"
                         r"за весь период) (доля побед|забронировали) (превысила|больше|выше|не менее) "
                         r"(\d{1,3}(?:\.\d+)?%|половины)( доступных кают)?", text):
        games = m[1] == "играх"
        _require(games == (m[2] == "доля побед") and games != bool(m[5]))
        _require(not (games and "рейсы" in text or not games and "матчей" in text))
        left, right = _pair(columns, "matches" if games else "cabins")
        op = ">" if m[3] == "превысила" else _op(m[3])
        level = "50%" if m[4] == "половины" else m[4]
        return Request(f"count {_key(columns, m[1])} with overall {left} / {right} {op} {level}")

    record = ""
    if m := re.fullmatch(r"how many ([a-z]+s)(?: (?:for|at|in) ([\w-]+))? had "
                         r"(over|more than|at least|under|less than) (half|\d{1,3}(?:\.\d+)?%) "
                         r"of (?:their |the )?([a-z]+) ([a-z]+)( overall| in total)?", text):
        left, right = _pair(columns, m[5], m[6])
        op, level = _op(m[3]), "50%" if m[4] == "half" else m[4]
        if m[1] not in {"records", "rows"}:
            _require(m[7])
            suffix = f" for {m[2]}" if m[2] else ""
            return Request(f"count {_key(columns, m[1])} with overall {left} / {right} {op} {level}{suffix}")
        _require(not m[7])
        scope = f"where {m[2]}" if m[2] else ""
    elif m := re.fullmatch(r"(?:on |in )?how many (class days|records|rows) at ([\w-]+) did attendance "
                           r"(exceed|reach) (half|\d{1,3}%) (?:of )?the (?:available )?places", text):
        if m[1] == "class days":
            _one(columns, "ClassID")
            _one(columns, "Date", "ClassDate")
            record = "class day"
        left, right = _pair(columns, "places")
        op, level = ">" if m[3] == "exceed" else ">=", "50%" if m[4] == "half" else m[4]
        scope = f"where {m[2]}"
    elif m := re.fullmatch(r"на скольких (?:представлениях|спектаклях) на сцене ([\w-]+) "
                           r"продали (больше|меньше|не менее) (половины|\d{1,3}%) мест", text):
        left, right = _pair(columns, "seats")
        op, level = _op(m[2]), "50%" if m[3] == "половины" else m[3]
        scope, record = f"where Stage = {m[1]}", "performance"
    else:
        return None
    prefix = scope + " and" if scope else "where"
    return Request(f"count rows {prefix} {left} {op} {level} of {right}", _observation(columns, record))


def _financial(text, columns):
    # A service's billed amount is not necessarily its cost, revenue or payment.
    if m := re.fullmatch(r"how many ([a-z]+s) (?:worked|handled|completed|had) at least "
                         r"(\d{1,6}|one|two|three|four|five) (patrols|jobs|shoots|tows|invoices) "
                         rf"(?:billed|invoiced) ({COMPARISON}) (\$?{NUMBER}) each", text):
        record = m[3][:-1]
        return Request(f"count {_key(columns, m[1])} with at least {m[2]} rows where Billings "
                       f"{_op(m[4])} {m[5].replace(',', '')}",
                       record if record == "invoice" else _observation(columns, record))
    if m := re.fullmatch(r"сколько (переводчиков|охранников|клиентов) получили "
                         r"(?:как минимум|не менее|хотя бы) (два|три|\d{1,6}) задания со сч[её]том "
                         rf"(свыше|больше|не менее) ({NUMBER}) долларов за каждое", text):
        entity = {"переводчиков": "translators", "охранников": "guards", "клиентов": "customers"}[m[1]]
        count = {"два": "2", "три": "3"}.get(m[2], m[2])
        op = ">" if m[3] == "свыше" else _op(m[3])
        return Request(f"count {_key(columns, entity)} with at least {count} rows where Billings "
                       f"{op} $" + m[4].replace(",", ""), _observation(columns, "job"))
    if m := re.fullmatch(r"сколько осталось по (филиалу|региону|каналу) ([\w-]+) после вычета затрат "
                         r"из (выставленных счетов|полученных платежей)", text):
        group = {"филиалу": "Branch", "региону": "Region", "каналу": "Channel"}[m[1]]
        field = "Billings" if m[3].startswith("выставленных") else "PaymentsReceived"
        return Request(f"total {field} minus Cost where {group} = {m[2]}")
    if m := re.fullmatch(rf"for how many ([a-z]+s) did the (sum|average) of "
                         rf"(billed amounts|payments received) exceed (\$?{NUMBER})(?: per person)?", text):
        field = "Billings" if m[3] == "billed amounts" else "PaymentsReceived"
        return Request(f"count {_key(columns, m[1])} with {m[2]} {field} > {m[4]}")
    if m := re.fullmatch(r"(?:за работу скольких|для скольких) (охранников|переводчиков|клиентов) "
                         rf"(?:суммарно|в сумме) выставили (больше|меньше|не менее) ({NUMBER}) "
                         r"долларов(?: на человека)?", text):
        entity = {"охранников": "guards", "переводчиков": "translators", "клиентов": "customers"}[m[1]]
        return Request(f"count {_key(columns, entity)} with sum Billings {_op(m[2])} {m[3]} USD")
    if m := re.fullmatch(rf"how many ([a-z]+s) (billed|invoiced|averaged) ({COMPARISON}) (\$?{NUMBER})"
                         r"( in billings)? per (job|shoot|tow|patrol|record)( on average)?", text):
        _require((m[2] == "averaged") == bool(m[5]) and bool(m[5]) != bool(m[7]))
        return Request(f"count {_key(columns, m[1])} with average Billings {_op(m[3])} {m[4]}",
                       _observation(columns, m[6]))
    if m := re.fullmatch(r"(?:at |for )?how many ([a-z]+s) (?:had an|was the) average invoice "
                         rf"({COMPARISON}) (\$?{NUMBER})", text):
        return Request(f"count {_key(columns, m[1])} with average Billings {_op(m[2])} {m[3]}", "invoice")
    if m := re.fullmatch(r"(?:for ([\w-]+), )?how much (?:was left|remained) of (?:the )?"
                         r"(?:total )?(?:billed|billings|amount billed) after costs?", text):
        return Request("total Billings minus Cost" + (f" for {m[1]}" if m[1] else ""))
    if m := re.fullmatch(r"(?:at |for )?how many ([a-z]+s) (?:had|with|was the) "
                         rf"(average|total) (?:billings|billed amount|amount billed) ({COMPARISON}) "
                         rf"(\$?{NUMBER})( usd| dollars?)?", text):
        return Request(f"count {_key(columns, m[1])} with {m[2]} Billings {_op(m[3])} {m[4]}{m[5] or ''}")
    if m := re.fullmatch(r"(?:break down |show |give me )?(?:the )?(?:total )?revenue "
                         r"(?:net of|less|after deducting) costs? by (?:each )?([\w-]+(?: [\w-]+)?)", text):
        group = m[1]
        if group == "beer style" and not named_columns(group, columns):
            _one(columns, "Brewery")
            group = "Style"
        return Request(f"total Revenue minus Cost by {_one(columns, group)}")
    if m := re.fullmatch(r"(?:сколько осталось от|остаток от) выручки после вычета затрат "
                         r"по (?:каждой |каждому )?(породе дерева|филиалу|региону|каналу|категории)", text):
        dimension = {"породе дерева": "Species", "филиалу": "Branch", "региону": "Region",
                     "каналу": "Channel", "категории": "Category"}[m[1]]
        if dimension == "Species":
            _one(columns, "Forest")
        return Request(f"total Revenue minus Cost by {_one(columns, dimension)}")
    if m := re.fullmatch(r"какой процент (?:всей |общей )?выручки (?:обеспечил|прин[её]с) "
                         r"(питомник|филиал|регион|завод|порт) ([\w-]+)", text):
        group = {"питомник": "Hatchery", "филиал": "Branch", "регион": "Region",
                 "завод": "Plant", "порт": "Port"}[m[1]]
        return Request(f"percent of Revenue where {group} = {m[2]}")
    if m := re.fullmatch(r"(?:what (?:were|was|are|is) )?(?:the )?combined (receipts|revenue) "
                         r"from ([a-z]+) and ([a-z]+) (?:at|in|by|for) each ([\w-]+)", text):
        if m[1] == "receipts":
            _require(not any(named_columns(noun + "Receipts", columns)
                             for n in (m[2], m[3]) for noun in (n, n.removesuffix("s"))))
        _require(m[2] != m[3])
        return Request(f"total {m[2]} revenue plus {m[3]} revenue by {m[4]}")
    if m := re.fullmatch(r"по каждому (центру|филиалу|региону) (?:сложи|суммируй) выручку "
                         r"за ([а-яё]+) и ([а-яё]+)(?: за весь период)?", text):
        groups = {"центру": "Center", "филиалу": "Branch", "региону": "Region"}
        parts = {"питание": "Meal", "присмотр": "Care", "аренду": "Rent", "туры": "Tour", "каюты": "Cabin"}
        _require(m[2] in parts and m[3] in parts)
        return Request(f"total {parts[m[2]]}Revenue plus {parts[m[3]]}Revenue by {groups[m[1]]}")
    if m := re.fullmatch(r"how much did (in-game )?([a-z]+) (?:earn|generate) on average per "
                         r"(?:record|row) (?:on|at|in) each ([\w-]+)", text):
        if m[1]:
            _key(columns, "games")
            _require(not any(named_columns("InGame" + noun + "Revenue", columns)
                             for noun in (m[2], m[2].removesuffix("s"))))
        _require(len(business_columns(m[2] + " revenue", columns)) == 1)
        return Request(f"average {m[2]} revenue by {m[3]}")
    if m := re.fullmatch(r"(?:what was |what is )?([\w-]+)['’]s total ([a-z]+) revenue excluding ([a-z]+)"
                         r"( (?:during|in) (?:[a-z]+ )?\d{4})?", text):
        # Exclusion only makes sense when both streams have their own columns.
        subject, requested, excluded, period = m.groups()
        _require(requested not in {"net", "gross", "all", "sales", "total"})
        if requested == "childcare" and not business_columns("childcare revenue", columns):
            _key(columns, "classes")
            requested = "care"
        left = business_columns(requested + " revenue", columns)
        right = business_columns(excluded + " revenue", columns)
        _require(len(left) == len(right) == 1 and left != right)
        return Request(f"total {requested} revenue for {subject}{period or ''}")
    return None


def _statistics(text, columns):
    if m := re.fullmatch(r"(?:in ([\w-]+), )?(?:what was |what is |what's )?(?:the )?(\d{1,3})"
                         r"(?:st|nd|rd|th)? percentile (?:of|for) ([\w-]+|tickets sold) per "
                         r"(record|row|shipment|performance|job|batch|order)(?: at ([\w-]+))?", text):
        front, level, measure, noun, tail = m.groups()
        _require(not (front and tail))
        if measure == "tickets sold":
            if noun == "performance" and not named_columns("TicketsSold", columns):
                _key(columns, "shows")
                measure = _one(columns, "SoldSeats", "SeatsSold")
            else:
                measure = _one(columns, "TicketsSold")
        if noun == "shipment":
            _one(columns, "ShipDate")
        if noun == "performance":
            _key(columns, "shows")
        scope = f" for {front or tail}" if front or tail else ""
        return Request(f"P{level} {measure}{scope}", _observation(columns, noun))
    if m := re.fullmatch(r"(?:(?:на каком уровне находится|чему равен) )?(\d{1,3})-й "
                         r"(?:перцентиль|процентиль) размера тиража в листах (?:у|для) ([\w-]+)", text):
        _one(columns, "PrintDate")
        return Request(f"P{m[1]} {_one(columns, 'Sheets', 'PrintRunSheets')} for {m[2]}",
                       _observation(columns, "print run"))
    if m := re.fullmatch(r"(?:what was |what is |what's )?(?:the )?(longest|shortest) (tow|trip|delivery|ride) "
                         r"in (?:km|kilometres|kilometers) (?:on|at|in|for) each ([\w-]+)", text):
        measure = _one(columns, "DistanceKm", m[2] + "DistanceKm")
        op = "maximum" if m[1] == "longest" else "minimum"
        return Request(f"{op} {measure} by {m[3]}", _observation(columns, m[2]))
    if m := re.fullmatch(r"(?:in|at|for) each ([\w-]+), what (?:percent|share|percentage) of "
                         r"(jobs|assignments|records|trips|tows) (?:ran |were )?(longer|shorter) than "
                         r"(\d+(?:\.\d+)?) (words|km|kilometers)", text):
        measure = "Words" if m[5] == "words" else "DistanceKm"
        op = ">" if m[3] == "longer" else "<"
        return Request(f"percent of rows where {measure} {op} {m[4]} by {m[1]}", _observation(columns, m[2][:-1]))
    if m := re.fullmatch(r"какая доля (выездов|поездок) в каждом (депо|филиале|регионе) была "
                         r"(длиннее|короче) (\d+(?:\.\d+)?) км(?:, в процентах)?", text):
        group = {"депо": "Depot", "филиале": "Branch", "регионе": "Region"}[m[2]]
        op = ">" if m[3] == "длиннее" else "<"
        return Request(f"percent of rows where DistanceKm {op} {m[4]} by {group}", _observation(columns, "trip"))
    return None


def _services(text, columns):
    if m := re.fullmatch(r"(?:what was |what is |what's )?(?:the )?(median|average|total) cost of "
                         r"patrolling (?:the )?([\w-]+)", text):
        _one(columns, "Patrol")
        return Request(f"{m[1]} Cost where Patrol = {m[2]}", _observation(columns, "patrol"))
    if m := re.fullmatch(r"how much did (?:a |an )?([\w-]+) (shoot|job|trip) cost us "
                         r"(?:at the (median|mean)|on (average))", text):
        group = _one(columns, "Package", "Service", m[2] + "Type")
        return Request(f"{m[3] or m[4]} Cost where {group} = {m[1]}", _observation(columns, m[2]))
    if m := re.fullmatch(r"(?:какова )?(медианная|средняя) себестоимость "
                         r"(банкета|пикника|свадьбы) \(([\w-]+)\)", text):
        _require(m[2] == {"banquet": "банкета", "picnic": "пикника", "wedding": "свадьбы"}.get(m[3]))
        _require(not business_columns("COGS", columns))
        group = _one(columns, "Menu", "Package", "Service")
        return Request(f"{'median' if m[1] == 'медианная' else 'average'} Cost where {group} = {m[3]}",
                       _observation(columns, "job"))
    if m := re.fullmatch(r"сколько стоила (минута|секунда|час) (патрулирования|работы),? "
                         r"если поделить все расходы на все (минуты|секунды|часы)", text):
        unit, plural = {"минута": ("Minutes", "минуты"), "секунда": ("Seconds", "секунды"),
                        "час": ("Hours", "часы")}[m[1]]
        _require(m[3] == plural)
        prefix = "Patrol" if m[2] == "патрулирования" else "Duration"
        return Request(f"unit cost Cost / {_one(columns, prefix + unit)}")
    if m := re.fullmatch(r"(?:what's |what is |what was )?(?:the )?cost per delivered ([a-z]+) "
                         r"using all costs and all \1s", text):
        units = m[1] + "s"
        _require(not any(named_columns(name, columns) for name in
                         ("Delivered" + units, units + "Delivered", "Status", "Delivered", "DeliveryStatus")))
        return Request(f"unit cost Cost / {_volume(columns, units)}", "delivery")
    return None


def industry_request(text, columns):
    if len(text) > 700 or not columns:
        return None
    text = re.sub(r"^(?:please |could you |can you |пожалуйста,? )", "", text.lower())
    for resolve in (_production, _capacity, _financial, _statistics, _services):
        if request := resolve(text, columns):
            return request
    return None

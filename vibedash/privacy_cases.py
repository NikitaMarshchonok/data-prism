"""Columns with a known answer, for measuring how well personal data is found.

Each table mixes personal data in the shapes people really store it
(``+7 (916) 123-45-67``, ``89161234567`` in a column called ``телефон``,
card numbers with spaces, valid IBANs, ``Иванов Иван Иванович``,
``Braund, Mr. Owen Harris``) with columns that look alike and are not
personal (16-digit order ids, 9-digit transaction ids, postcodes, product
names, version numbers, dates). ``expected`` names the kind of every
personal column; every other column must be left alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
import pandas as pd

FIRST = ["Anna", "Boris", "Chen", "Dana", "Eli", "Fatima", "George", "Hana", "Igor", "Julia", "Karim", "Lea",
         "Maria", "Noam", "Olga", "Pavel", "Rina", "Sam", "Tamar", "Yusuf"]
LAST = ["Smith", "Cohen", "Ivanov", "Levi", "Garcia", "Petrova", "Khan", "Miller", "Mizrahi", "Novak"]
RU_FIRST = ["Иван", "Мария", "Пётр", "Анна", "Сергей", "Ольга", "Дмитрий", "Елена"]
RU_LAST = ["Иванов", "Петрова", "Сидоров", "Кузнецова", "Смирнов", "Попова"]
RU_MIDDLE = ["Иванович", "Петровна", "Сергеевич", "Андреевна"]
PRODUCTS = ["Blue Cotton Shirt", "Green Garden Chair", "Classic Leather Belt", "Wooden Desk Lamp", "Silver Ring",
            "Linen Table Cloth", "Ceramic Coffee Mug", "Wool Winter Hat"]


def _luhn_complete(digits: str) -> str:
    for last in "0123456789":
        number, total = digits + last, 0
        for position, char in enumerate(reversed(number)):
            value = int(char)
            if position % 2:
                value = value * 2 - 9 if value > 4 else value * 2
            total += value
        if total % 10 == 0:
            return number
    raise AssertionError("unreachable")


def _card(rng) -> str:
    number = _luhn_complete("4" + "".join(map(str, rng.integers(0, 10, 14))))
    return " ".join(number[index:index + 4] for index in range(0, 16, 4))


def _iban(rng) -> str:
    country, bban = rng.choice([("DE", 18), ("IL", 19), ("GB", 18)])
    body = "".join(map(str, rng.integers(0, 10, int(bban))))
    if country == "GB":
        body = "NWBK" + body[4:]
    moved = body + country + "00"
    check = 98 - int("".join(str(int(char, 36)) for char in moved)) % 97
    return f"{country}{check:02d}{body}"


def _snils(rng) -> str:
    digits = "".join(map(str, rng.integers(0, 10, 9)))
    total = sum(int(digit) * weight for digit, weight in zip(digits, range(9, 0, -1)))
    check = total % 101 if total > 100 else total
    check = 0 if check in (100, 101) else check
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]} {check:02d}"


def _phone(rng) -> str:
    style = rng.integers(0, 3)
    if style == 0:
        return f"+7 ({rng.integers(900, 999)}) {rng.integers(100, 999)}-{rng.integers(10, 99)}-{rng.integers(10, 99)}"
    if style == 1:
        return f"+972 5{rng.integers(0, 9)}-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}"
    return f"+1-{rng.integers(200, 999)}-{rng.integers(200, 999)}-{rng.integers(1000, 9999)}"


def _people(rng, rows: int) -> pd.DataFrame:
    first = rng.choice(FIRST, rows)
    last = rng.choice(LAST, rows)
    numbers = rng.integers(1, 999, rows)
    return pd.DataFrame({
        "customer_id": [f"C{index:05d}" for index in rng.integers(0, 5000, rows)],
        "first_name": first, "last_name": last,
        "contact": [f"{a.lower()}.{b.lower()}{n}@{d}" for a, b, n, d in
                    zip(first, last, numbers, rng.choice(["gmail.com", "mail.ru", "corp.example"], rows))],
        "Mobile": [_phone(rng) for _ in range(rows)],
        "date_of_birth": pd.to_datetime(rng.integers(-9000, 12000, rows), unit="D").strftime("%Y-%m-%d"),
        "gender": rng.choice(["F", "M"], rows), "zip": rng.choice(["10001", "10002", "94110", "60601"], rows),
        "order_id": ["".join(map(str, rng.integers(0, 10, 16))) for _ in range(rows)],
        "amount": np.round(rng.lognormal(3.5, 0.6, rows), 2),
        "order_date": pd.date_range("2025-01-01", periods=rows, freq="h").strftime("%Y-%m-%d %H:%M"),
    })


def _payments(rng, rows: int) -> pd.DataFrame:
    return pd.DataFrame({
        "payment_card": [_card(rng) for _ in range(rows)],
        "account": [_iban(rng) for _ in range(rows)],
        "client_ip": [".".join(map(str, rng.integers(1, 255, 4))) for _ in range(rows)],
        "transaction_id": rng.integers(100_000_000, 999_999_999, rows),
        "amount": np.round(rng.normal(80, 30, rows), 2),
        "merchant": rng.choice(["Shop A", "Shop B", "Cafe C"], rows),
        "app_version": rng.choice(["1.2.3", "2.0.1", "2.1.0"], rows),
        "note": rng.choice(["", "refund requested", "card 4111 1111 1111 1111 declined, retried",
                            "customer asked to write to help.desk@example.org"], rows),
    })


def _russian_clients(rng, rows: int) -> pd.DataFrame:
    return pd.DataFrame({
        "ФИО": [f"{rng.choice(RU_LAST)} {rng.choice(RU_FIRST)} {rng.choice(RU_MIDDLE)}" for _ in range(rows)],
        "телефон": [f"89{rng.integers(100000000, 999999999)}" for _ in range(rows)],
        "СНИЛС": [_snils(rng) for _ in range(rows)],
        "адрес": [f"ул. Ленина, д. {rng.integers(1, 200)}, кв. {rng.integers(1, 300)}" for _ in range(rows)],
        "город": rng.choice(["Москва", "Казань", "Тула"], rows),
        "сумма": np.round(rng.lognormal(7, 0.5, rows), 2),
        "дата": pd.date_range("2025-01-01", periods=rows, freq="D").strftime("%d.%m.%Y"),
    })


def _passengers(rng, rows: int) -> pd.DataFrame:
    titles = rng.choice(["Mr.", "Mrs.", "Miss.", "Master."], rows)
    return pd.DataFrame({
        "Name": [f"{last}, {title} {first}" for last, title, first in
                 zip(rng.choice(LAST, rows), titles, rng.choice(FIRST, rows))],
        "Sex": np.where(np.isin(titles, ["Mrs.", "Miss."]), "female", "male"),
        "Age": rng.integers(1, 80, rows), "Fare": np.round(rng.lognormal(3, 1, rows), 2),
        "Survived": rng.integers(0, 2, rows),
    })


def _patients(rng, rows: int) -> pd.DataFrame:
    return pd.DataFrame({
        "patient_name": [f"{a} {b}" for a, b in zip(rng.choice(FIRST, rows), rng.choice(LAST, rows))],
        "ssn": [f"{rng.integers(100, 899)}-{rng.integers(10, 99)}-{rng.integers(1000, 9999)}" for _ in range(rows)],
        "dob": pd.to_datetime(rng.integers(-15000, 5000, rows), unit="D").strftime("%d/%m/%Y"),
        "sex": rng.choice(["F", "M"], rows), "postcode": rng.choice(["E1 6AN", "N1 9GU", "SW1A 1AA"], rows),
        "systolic_bp": rng.normal(125, 15, rows).round(), "diagnosis_code": rng.choice(["I10", "E11", "J45"], rows),
    })


def _catalogue(rng, rows: int) -> pd.DataFrame:  # nothing personal, built to look close to it
    return pd.DataFrame({
        "name": rng.choice(PRODUCTS, rows), "sku": [f"SKU-{index:06d}" for index in rng.integers(0, 10**6, rows)],
        "barcode": ["".join(map(str, rng.integers(0, 10, 13))) for _ in range(rows)],
        "price": np.round(rng.uniform(5, 200, rows), 2), "category": rng.choice(["home", "clothes"], rows),
        "store_phone_extension": rng.integers(100, 999, rows),
        "release": rng.choice(["2024-03-01", "2025-07-15"], rows), "firmware": rng.choice(["10.0.0.1", "3.4"], rows),
    })


@dataclass(frozen=True)
class PrivacyCase:
    name: str
    build: Callable[[np.random.Generator, int], pd.DataFrame]
    expected: Dict[str, str]  # column -> kind; every other column holds nothing personal
    redacted: Dict[str, str] = None  # free-text column -> a kind cut out of it


PRIVACY_CASES = (
    PrivacyCase("shop_customers", _people,
                {"first_name": "name", "last_name": "name", "contact": "email", "Mobile": "phone",
                 "date_of_birth": "birth_date"}),
    PrivacyCase("card_payments", _payments, {"payment_card": "card", "account": "iban", "client_ip": "ip"},
                redacted={"note": "card"}),
    PrivacyCase("russian_clients", _russian_clients,
                {"ФИО": "name", "телефон": "phone", "СНИЛС": "national_id", "адрес": "address"}),
    PrivacyCase("ship_passengers", _passengers, {"Name": "name"}),
    PrivacyCase("clinic_patients", _patients, {"patient_name": "name", "ssn": "national_id", "dob": "birth_date"}),
    PrivacyCase("product_catalogue", _catalogue, {}),
)

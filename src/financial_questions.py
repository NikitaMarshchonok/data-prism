"""Bind monetary questions to a measure, time axis and eligible ledger entries."""

import re

import pandas as pd

from src.answer_filters import FilterIssue, filter_rows, resolve_filters
from src.column_semantics import (
    column_terms, conflicting_currencies, currency_columns, financial_concept, named_columns,
)
from src.semantic_contract import infer_column_unit


_TAIL = r"((?: (?:in|during|for|where|by|from|between|за|в|для|по|где|с) .+)?)"
_REQUESTS = {
    "Revenue": (
        r"what (?:was|is) (?:our|the) revenue",
        r"как(?:ая|ова) (?:у нас |наша )?выручка",
    ),
    "Billings": (
        r"total (?:invoiced|billed)",
        r"what (?:were|are) (?:our |the )?(?:total )?billings",
        r"how much (?:did we (?:bill|invoice)(?: (?:our )?(?:clients|customers))?|"
        r"was (?:billed|invoiced)(?: to (?:clients|customers))?)",
        r"на какую сумму (?:мы )?выставили сч[её]т(?:а|ов)?",
        r"сколько (?:мы )?выставили (?:по счетам|к оплате)",
    ),
    "PaymentsReceived": (
        r"how much did we (?:actually )?get paid",
        r"сколько (?:денег )?клиенты (?:фактически |реально )?заплатили",
        r"how much (?:cash |money )?did we (?:actually )?(?:receive|collect) from (?:our )?(?:customers|clients)",
        r"how much (?:cash |money )?(?:did we (?:actually )?(?:collect|receive)(?: in payments)?|"
        r"did (?:our )?(?:customers|clients) (?:actually )?pay|was (?:actually )?(?:paid|collected|received))",
        r"сколько (?:денег )?(?:мы )?(?:фактически|реально) получили",
        r"сколько (?:денег )?(?:мы )?(?:(?:фактически|реально) )?(?:получили (?:от клиентов|по оплатам)|"
        r"поступило(?: на сч[её]т)?|заплатили клиенты)",
    ),
    "RecognizedRevenue": (
        r"how much revenue (?:did we recogni[sz]e|was recogni[sz]ed)",
        r"сколько выручки (?:мы )?признали",
    ),
}


def financial_request(text, columns):
    if not named_columns("payments", columns) and (match := re.fullmatch(r"total payments" + _TAIL, text, re.I)):
        return f"total PaymentsReceived{match[1]}"
    if match := re.fullmatch(r"(?:what was |what is |what's )?(?:the )?"
                             r"(amount paid|amount billed|amount invoiced|payments received|billings)"
                             + _TAIL, text, re.I):
        return f"total {match[1]}{match[2]}"
    for measure, patterns in _REQUESTS.items():
        for pattern in patterns:
            if match := re.fullmatch(pattern + _TAIL, text, re.I):
                return f"total {measure}{match[1]}"
    return None


_DATES = {
    "revenue": ("RevenueDate", "RecognitionDate", "RevenueRecognitionDate", "RecognizedDate"),
    "billings": ("InvoiceDate", "BillingDate", "BilledDate", "InvoicedDate", "InvoiceIssueDate"),
    "payments received": ("PaymentDate", "PaidDate", "ReceivedDate", "CollectionDate", "SettlementDate"),
}
_DATES["recognized revenue"] = _DATES["revenue"]
_EVENTS = {
    "revenue": {"revenue", "revenuerecognized", "recognizedrevenue", "выручка"},
    "recognized revenue": {"revenuerecognized", "recognizedrevenue"},
    "billings": {"invoice", "invoiced", "invoiceissued", "billed", "billing", "счет", "счёт"},
    "payments received": {"payment", "paymentreceived", "paid", "cashreceived", "оплата", "платеж", "платёж"},
}
_SETTLED = {"paid", "success", "successful", "succeeded", "completed", "settled", "received", "captured",
            "оплачен", "оплачено", "завершен", "завершён"}
_NOT_SETTLED = {"pending", "failed", "declined", "cancelled", "canceled", "void", "voided", "unpaid",
                "processing", "authorized", "rejected", "ожидает", "отменен", "отменён", "отклонен", "не оплачен"}


def _matches(columns, names):
    return {c for name in names for c in named_columns(name, columns)}


def _axis(roles, concept):
    """An unnamed calendar filter must not borrow the date of another financial event."""
    dates = _matches(roles, _DATES[concept])
    if len(dates) == 1:
        return dates.pop()
    # An empty name makes implicit periods fail, while explicit date predicates still work.
    if dates or _matches(roles, [n for group in _DATES.values() for n in group]):
        return ""
    return None


def _labels(frame, roles, fields):
    if len(fields) != 1 or roles[next(iter(fields))] != "category":
        raise FilterIssue("event_column")
    field = next(iter(fields))
    series = frame[field].astype("string").str.strip()
    if series.isna().any() or series.eq("").any():
        raise FilterIssue("event_column")
    return field, series.unique().tolist()


def _ledger(frame, roles, fields, concept):
    name, labels = _labels(frame, roles, fields)
    selected = [s for s in labels if re.sub(r"[\s_-]", "", s.casefold()) in _EVENTS[concept]]
    if not selected:
        raise FilterIssue("event_column")
    return {"column": name, "op": "in", "values": selected}


def _payments(frame, roles, measure):
    """A payment attempt can fail. Never turn a partially paid invoice into its face value."""
    statuses = _matches(roles, ("PaymentStatus", "TransactionStatus"))
    if not statuses:
        statuses = _matches(roles, ("Status",))
    if not statuses:
        return None
    name, labels = _labels(frame, roles, statuses)
    settled = _SETTLED
    if _matches([measure], ("AmountPaid", "PaidAmount", "PaymentsReceived", "CashCollected")):
        settled = settled | {"partial", "partially paid", "partially_paid"}
    if any(label.casefold() not in settled | _NOT_SETTLED for label in labels):
        raise FilterIssue("payment_status")
    paid = [s for s in labels if s.casefold() in settled]
    if not paid:
        raise FilterIssue("filter_empty")
    return {"column": name, "op": "in", "values": paid}


def _invoices(frame, roles):
    statuses = _matches(roles, ("InvoiceStatus",))
    if not statuses:
        return None
    name, labels = _labels(frame, roles, statuses)
    issued = {"issued", "sent", "open", "unpaid", "paid", "partial", "partially paid", "overdue", "past due"}
    excluded = {"void", "voided", "canceled", "cancelled", "draft"}
    if any(label.casefold() not in issued | excluded for label in labels):
        raise FilterIssue("invoice_status")
    selected = [s for s in labels if s.casefold() in issued]
    if not selected:
        raise FilterIssue("filter_empty")
    return {"column": name, "op": "in", "values": selected}


def _source(plan, frame, roles, phrase, concept, denomination):
    """A generic amount needs a typed event or an explicit user decision."""
    choice = plan.pop("finance_choice", None)
    measures = {c: key for c in roles if (key := financial_concept(c))}
    candidates = [c for c, key in measures.items() if key == (concept, denomination)]
    if not denomination and not candidates:
        qualified = [c for c, key in measures.items() if key[0] == concept]
        if len(qualified) > 1:
            raise FilterIssue("metric_column")
        candidates = qualified
    if len(candidates) > 1 and not choice and concept == "revenue":
        exact = named_columns(phrase, candidates)
        if len(exact) == 1:
            return exact[0], None
        return None, None  # Preserve the existing ambiguous-measure choices.
    if concept == "revenue" and not candidates:
        candidates = [c for c in roles if financial_concept(c) == ("recognized revenue", denomination)]
    if denomination:
        if choice or len(candidates) != 1:
            raise FilterIssue("metric_column")
        return candidates[0], None
    if len(candidates) == 1 and not choice:
        return candidates[0], None
    if not candidates:
        # Existing qualified revenue choices (net, gross, component or cadence)
        # have their own clarification flow.
        if concept == "revenue" and any("revenue" in column_terms(c) and not financial_concept(c) for c in roles):
            if choice:
                raise FilterIssue("metric_column")
            return None, None
        amounts = named_columns("Amount", roles)
        types = _matches(roles, ("EventType", "EventKind", "TransactionType", "EntryType"))
        if len(amounts) != 1:
            raise FilterIssue("metric_column")
        if types:
            if choice:
                raise FilterIssue("event_column")
            return amounts[0], _ledger(frame, roles, types, concept)
        if concept == "recognized revenue":
            raise FilterIssue("metric_column")
        candidates = amounts
    if choice:
        if choice[1] != concept or choice[0] not in candidates:
            raise FilterIssue("metric_column")
        plan["confirmed_finance"] = True
        return choice[0], None
    raise FilterIssue("finance_source", concept=concept, columns=candidates)


def bind_financial(plan, frame, roles, units):
    """Resolve a complete plan before evaluating filters or aggregating values."""
    scope = plan.get("scope", "")
    _bind_operand(plan, frame, roles, units)
    operand = "denominator_column" if "denominator_column" in plan else "other"
    if plan.get(operand) and financial_concept(plan[operand]):
        # Arithmetic over two columns requires the same population on both sides.
        other = dict(measure=plan[operand], operation="sum", scope=scope)
        try:
            _bind_operand(other, frame, roles, units)
        except FilterIssue as issue:
            if issue.code == "finance_source":
                raise FilterIssue("metric_column") from issue
            raise
        if other.get("filters", []) != plan.get("filters", []):
            raise FilterIssue("finance_scope")
        plan[operand] = other["measure"]


def _bind_operand(plan, frame, roles, units):
    metric = plan.get("event_metric", {})
    fields = metric.get("fields", [])
    phrase = fields[0] if len(fields) == 1 else plan["measure"]
    key = financial_concept(phrase)
    if not key or plan["operation"] in {"count", "distinct", "row_share", "row_distribution"}:
        if "finance_choice" in plan:
            raise FilterIssue("metric_column")
        return
    concept, denomination = key
    measure, ledger = _source(plan, frame, roles, phrase, concept, denomination)
    if measure is None:
        return
    if roles[measure] != "measure":
        raise FilterIssue("identifier_measure" if roles[measure] == "identifier" else "column_role",
                          column=measure, role="measure")
    unit = units.get(measure) or infer_column_unit(frame, measure, {"role": "measure", "is_numeric": True})
    if unit != "currency":
        if unit in {"ratio", "percent"} and plan["operation"] == "sum":
            raise FilterIssue("sum_rate")
        raise FilterIssue("business_units")
    if metric:
        plan["event_metric"] = dict(metric, fields=[measure])
    else:
        plan["measure"] = measure
    plan["financial_concept"] = concept
    scope = plan.pop("scope", "")
    axis = plan.pop("date_field", None) or _axis(roles, concept)
    filters = resolve_filters(scope, frame, roles, units, date_field=axis) if scope else []
    if ledger:
        filters.append(ledger)
    selected = filter_rows(frame, filters) if filters else frame
    status = None
    if concept == "payments received":
        status = _payments(selected, roles, measure)
    elif concept == "billings":
        status = _invoices(selected, roles)
    if status and not selected[status["column"]].astype("string").str.strip().isin(status["values"]).all():
        filters.append(status)
        selected = filter_rows(selected, [status])
    if conflicting_currencies(selected, currency_columns(roles), measure, "USD" if plan.get("usd") else None):
        raise FilterIssue("mixed_currency")
    if filters:
        plan["filters"] = filters
    if concept in {"billings", "payments received"}:
        ids = _matches(roles, ("InvoiceID", "InvoiceNumber") if concept == "billings" else ("PaymentID",))
        if ids and plan.get("kind") != "dedup_sum":
            for column in ids:
                values = selected[column].astype("string").str.strip()
                if values.isna().any() or values.eq("").any() or values.duplicated().any():
                    raise FilterIssue("metric_grain")
        values = pd.to_numeric(selected[measure], errors="coerce")
        if not values.abs().lt(float("inf")).fillna(False).all():
            raise FilterIssue("metric_incomplete")

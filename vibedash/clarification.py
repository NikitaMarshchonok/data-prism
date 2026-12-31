"""One stateless clarification turn for a single descriptive calculation."""

import re

from src.column_semantics import profile_dataframe_columns
from src.core.domain_pack import safe_apply_domain
from src.direct_answers import parse_calculation
from src.question_check import language_of
from src.semantic_contract import preview_column_profiles

from .data_profile import safe_profile_data
from .direct_answers import add_calculation, wording
from .question_gate import check_upload, describe, message
from .task_router import safe_route_task


class InvalidReply(ValueError):
    """The supplied reply does not resolve the current question."""


def _options(question, item, plan, language):
    """Only offer rewrites that leave the rest of the calculation intact."""
    code = item["code"]
    values = item.get("values", {})
    if code == "finance_source":
        return [(name, f"{question.rstrip('?.! ')} using {name} as {values['concept']}")
                for name in values["columns"] if re.fullmatch(r"[\w-]+(?: [\w-]+){0,4}", name)]
    if code == "budget_grain":
        ru = language_of(question) == "ru"
        base = question.rstrip("?.! ")
        return [
            ("Один бюджет на ID" if language == "ru" else "One budget per ID",
             base + (" бюджет один на ID" if ru else " using one budget per ID")),
            ("Бюджет на каждую строку" if language == "ru" else "Budget per row",
             base + (" бюджет на каждую строку" if ru else " using a budget per row")),
        ]
    if code in {"filter_date", "filter_ambiguous"}:
        clause = values.get("clause")
        if not clause or question.count(clause) != 1 or clause not in plan.get("scope", ""):
            return []
        return [(col, question.replace(clause, f"{col} = {clause}")) for col in values["columns"]
                if re.fullmatch(r"[\w-]+(?: [\w-]+){0,7}", col)]
    if code in {"ambiguous_measure", "confirm_column", "unknown_measure", "group_column",
                "ambiguous_operation", "rate_operation"}:
        return [(o["label"], o["question"]) for o in item.get("options", [])]
    return []


def _choices(question, check, plan, columns, language):
    if check["status"] != "ask" or not plan or len(check["items"]) != 1:
        return []
    item = check["items"][0]
    code = item["code"]
    choices = []
    for label, revised in _options(question, item, plan, language):
        if revised == question or len(revised) > 700:
            continue
        new = parse_calculation(revised, columns=columns)
        if not new:
            continue
        # A word may occur both in a condition and in the requested measure.
        # Reject a rewrite if parsing it changes anything outside the chosen slot.
        if code == "finance_source":
            valid = new == dict(plan, finance_choice=[label, item["values"]["concept"]])
        elif code == "budget_grain":
            valid = new.get("budget_basis") in {"entity", "row"} and new == dict(plan, budget_basis=new["budget_basis"])
        elif code in {"filter_date", "filter_ambiguous"}:
            scope = plan["scope"].replace(item["values"]["clause"], f'{label} = {item["values"]["clause"]}')
            valid = new == dict(plan, scope=scope)
        elif code in {"ambiguous_operation", "rate_operation"}:
            valid = (new["operation"] in {"sum", "mean", "median"} and
                     new == dict(plan, operation=new["operation"], measure=item["values"]["column"]))
        else:
            field = "group" if code == "group_column" or (
                code == "confirm_column" and item["values"]["phrase"] == plan["group"]) else "measure"
            valid = new == {**plan, field: label}
        if valid:
            choices.append({"label": label, "question": revised})
    return choices


def review(frame, question, language, *, reply=None, contract=None, row_limit):
    """Rebuild the choices from the upload. A client never supplies an executable plan."""
    profiles = (preview_column_profiles(frame, contract) if contract is not None
                else profile_dataframe_columns(frame))

    def inspect(text):
        profile = safe_profile_data(frame, column_profiles=profiles, prompt=text,
                                    confirmed=bool(contract and contract.get("confirmed") is True))
        domain = safe_apply_domain(frame, profile, text)
        route = safe_route_task(profile, text, domain=domain)
        gate = check_upload(frame, text, profile=profile, route=route, domain=domain, profiles=profiles)
        options = _choices(text, gate, route.get("calculation"), frame.columns, language)
        return gate, options, domain

    question = question.strip()
    check, choices, domain = inspect(question)
    if reply is not None:
        if (not isinstance(reply, dict) or set(reply) != {"code", "answer"}
                or not isinstance(reply["answer"], str) or check["codes"] != [reply["code"]]):
            raise InvalidReply()
        matches = [o for o in choices if o["label"].casefold() == reply["answer"].strip().casefold()]
        if len(matches) != 1:
            raise InvalidReply()
        question = matches[0]["question"]
        check, choices, domain = inspect(question)
        if check["status"] == "answer" and check.get("calculation"):
            if len(frame) > row_limit:
                check = dict(status="stop", codes=["partial_table"], items=[dict(
                    code="partial_table", kind="stop", values=dict(used=row_limit, total=len(frame)))])
            else:
                add_calculation(check, frame, profiles, domain)

    result = {"question_check": describe(check, language)}
    if choices:
        item = check["items"][0]
        prompt = message(item, language)
        if item["code"] == "budget_grain":
            prompt = ("Как учитывать повторяющийся бюджет?" if language == "ru" else
                      "Does the repeated budget apply once per ID or separately to each row?")
        elif item["code"] in {"filter_date", "filter_ambiguous"}:
            clause = item["values"]["clause"]
            prompt = (f"По какому столбцу применить условие «{clause}»?" if language == "ru" else
                      f"Which column should filter “{clause}”?")
        result["follow_up"] = dict(code=item["code"], prompt=prompt, choices=choices)
    if reply is not None:
        result["resolved_question"] = question
        if check["status"] == "answer" and check.get("direct_answer"):
            headline, detail = wording(check["direct_answer"], language)
            result["preview"] = dict(headline=headline, detail=detail)
    return result

"""
Мост между VibeDash и существующим генератором дашборда
"""
import ast
import math
import operator
import re
from functools import reduce
from html import escape
from numbers import Number
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.answer_filters import filter_rows
from src.column_semantics import currency_columns, currency_prefix, profile_dataframe_columns, row_currency
from src.analysis_context import build_analysis_context
from src.structural_dependencies import detect_additive_dependencies
from src.semantic_contract import (
    profiles_from_semantic_contract,
    validate_semantic_contract,
)
from .chart_theme import (
    CHART_CONFIG,
    apply_evidence_chart_theme,
    chart_kind_label,
    display_currency,
    semantic_value_kind,
)
from .spec import VizSpec, Metric, Chart, Filter, _metric_column
from .insight_engine import EvidenceBasedInsightEngine
from .statistical_engine import StatisticalValidationEngine
from .temporal_engine import TemporalAnalysisEngine
from .change_effect_engine import ChangeEffectEngine
from .ab_test_engine import ABTestEngine
from .driver_analysis import DriverAnalysisEngine
from .segment_time_engine import SegmentTimeEngine
from .anomaly_segmentation_engine import AnomalySegmentationEngine
from .readiness_engine import DatasetReadinessEngine
from .decision_brief import build_decision_brief
from .data_profile import safe_profile_data
from .findings import collect_findings
from .two_level_report import safe_build_two_level_report
from src.question_check import safe_check_question
from .question_gate import check_upload
from .direct_answers import add_calculation
from .answer_gate import combine as combine_gate, prediction_frame, safe_answer_items
from src.core.domain_pack import safe_apply_domain
from .panel_forecast_task import safe_run_panel_forecast, safe_run_series_forecast
from .prediction_task import safe_run_prediction
from .task_router import safe_route_task


MAX_DSL_LENGTH = 1000
MAX_DSL_NODES = 200


class UnsafeExpressionError(ValueError):
    """Выражение содержит операцию, запрещённую в VibeDash DSL."""


def _parse_dsl_expression(expression: str, columns) -> tuple[ast.Expression, Dict[str, str]]:
    """Разбирает выражение без выполнения Python-кода.

    Колонки с пробелами поддерживаются в обратных кавычках:
    `` `Sales Amount` > 100 ``.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise UnsafeExpressionError("Expression must be a non-empty string")
    if len(expression) > MAX_DSL_LENGTH:
        raise UnsafeExpressionError("Expression is too long")

    column_names = {str(column) for column in columns}
    aliases = {}

    def replace_backtick_column(match):
        column = match.group(1)
        if column not in column_names:
            raise UnsafeExpressionError(f"Column '{column}' not found")
        alias = f"__column_{len(aliases)}"
        aliases[alias] = column
        return alias

    normalized = re.sub(r"`([^`]+)`", replace_backtick_column, expression.strip())
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as error:
        raise UnsafeExpressionError("Invalid expression syntax") from error

    if sum(1 for _ in ast.walk(tree)) > MAX_DSL_NODES:
        raise UnsafeExpressionError("Expression is too complex")
    return tree, aliases


def _resolve_column(df: pd.DataFrame, node: ast.AST, aliases: Dict[str, str]):
    if not isinstance(node, ast.Name):
        raise UnsafeExpressionError("A column name is required")
    column = aliases.get(node.id, node.id)
    if column not in df.columns:
        raise UnsafeExpressionError(f"Column '{column}' not found")
    return column


def _evaluate_filter_condition(df: pd.DataFrame, expression: str) -> pd.Series:
    """Вычисляет булеву маску с помощью ограниченного DSL."""
    tree, aliases = _parse_dsl_expression(expression, df.columns)

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Name):
            return df[_resolve_column(df, node, aliases)]
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, int, float, bool, type(None))):
                return node.value
            raise UnsafeExpressionError("Unsupported literal")
        if isinstance(node, (ast.List, ast.Tuple)):
            return [evaluate(element) for element in node.elts]
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            values = [evaluate(value) for value in node.values]
            operation = operator.and_ if isinstance(node.op, ast.And) else operator.or_
            return reduce(operation, values)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            operation = operator.and_ if isinstance(node.op, ast.BitAnd) else operator.or_
            return operation(evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp):
            operand = evaluate(node.operand)
            if isinstance(node.op, (ast.Not, ast.Invert)):
                return ~operand if isinstance(operand, pd.Series) else not operand
            if isinstance(node.op, ast.USub) and isinstance(operand, Number):
                return -operand
            if isinstance(node.op, ast.UAdd) and isinstance(operand, Number):
                return operand
            raise UnsafeExpressionError("Unsupported unary operator")
        if isinstance(node, ast.Compare):
            left = evaluate(node.left)
            result = None
            for comparison_operator, comparator in zip(node.ops, node.comparators):
                right = evaluate(comparator)
                comparison = _compare_filter_values(left, comparison_operator, right)
                result = comparison if result is None else operator.and_(result, comparison)
                left = right
            return result

        raise UnsafeExpressionError(
            f"Operation '{type(node).__name__}' is not allowed in filter expressions"
        )

    mask = evaluate(tree)
    if not isinstance(mask, pd.Series) or not pd.api.types.is_bool_dtype(mask.dtype):
        raise UnsafeExpressionError("Filter expression must produce a boolean mask")
    return mask.reindex(df.index, fill_value=False).fillna(False)


def _compare_filter_values(left, comparison_operator, right):
    if isinstance(comparison_operator, ast.In):
        return left.isin(right) if isinstance(left, pd.Series) else left in right
    if isinstance(comparison_operator, ast.NotIn):
        result = left.isin(right) if isinstance(left, pd.Series) else left in right
        return ~result if isinstance(result, pd.Series) else not result
    if isinstance(comparison_operator, ast.Is):
        if right is not None:
            raise UnsafeExpressionError("'is' is only supported with None")
        return left.isna() if isinstance(left, pd.Series) else left is None
    if isinstance(comparison_operator, ast.IsNot):
        if right is not None:
            raise UnsafeExpressionError("'is not' is only supported with None")
        return left.notna() if isinstance(left, pd.Series) else left is not None

    operations = {
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
    }
    operation = operations.get(type(comparison_operator))
    if operation is None:
        raise UnsafeExpressionError("Unsupported comparison operator")
    return operation(left, right)


def generate_dashboard_data(
    df: pd.DataFrame,
    viz_spec: VizSpec,
    *,
    semantic_contract: Optional[Mapping[str, Any]] = None,
    semantic_contract_prevalidated: bool = False,
    prompt: str = "",
    table_assembly: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Генерирует данные дашборда на основе VizSpec
    Возвращает данные в формате, совместимом с существующим дашбордом
    """
    if df is None or df.empty:
        empty_df = pd.DataFrame() if df is None else df
        readiness = DatasetReadinessEngine(empty_df).assess()
        result = {
            "kpis": [],
            "charts": [],
            "tables": [],
            "ai_summary": "No data to analyze.",
            "insights": [],
            "statistical_validation": StatisticalValidationEngine(empty_df).analyze(),
            "temporal_analysis": TemporalAnalysisEngine(empty_df).analyze(),
            "driver_analysis": DriverAnalysisEngine(empty_df, {}).analyze(),
            "segment_analysis": SegmentTimeEngine(empty_df, {}).analyze(),
            "change_effect": ChangeEffectEngine(empty_df, prompt=prompt).analyze(),
            "ab_test": ABTestEngine(empty_df, prompt=prompt).analyze(),
            "pattern_analysis": AnomalySegmentationEngine(empty_df).analyze(),
            "readiness": readiness,
            "df_shape": (0, 0) if df is None else df.shape,
        }
        result["decision_brief"] = build_decision_brief(result, readiness)
        result["findings"] = collect_findings(result, df)
        result["data_profile"] = safe_profile_data(empty_df, prompt=prompt)
        result["task_route"] = safe_route_task(result["data_profile"], prompt)
        result["two_level_report"] = safe_build_two_level_report(result["findings"], result["task_route"])
        return result
    
    validated_contract = (
        (
            semantic_contract
            if semantic_contract_prevalidated
            else validate_semantic_contract(df, semantic_contract)
        )
        if semantic_contract is not None
        else None
    )

    # Применяем фильтры
    filtered_df = _apply_filters(df, viz_spec.filters)
    
    column_profiles = (
        profiles_from_semantic_contract(
            filtered_df,
            validated_contract,
            prevalidated=True,
        )
        if validated_contract is not None
        else profile_dataframe_columns(filtered_df)
    )

    # Resolve the currency once for all table cells. Keep presentation metadata local.
    denomination = row_currency(filtered_df, currency_columns(filtered_df.columns))
    display_profiles = {
        name: dict(profile, currency_prefix=currency_prefix(name, denomination))
        for name, profile in column_profiles.items()
    }

    analysis_context = build_analysis_context(prompt, filtered_df.columns, column_profiles)
    structural_dependencies = detect_additive_dependencies(filtered_df, column_profiles, analysis_context)

    # Генерируем KPIs
    kpis = _generate_kpis(filtered_df, viz_spec.metrics, display_profiles)
    
    # Генерируем графики
    charts = _generate_charts(
        filtered_df,
        viz_spec.charts,
        column_profiles=display_profiles,
    )
    
    # Генерируем таблицы
    tables = _generate_tables(
        filtered_df,
        viz_spec,
        column_profiles=display_profiles,
    )
    
    # AI summary
    ai_summary = _generate_ai_summary(filtered_df, viz_spec)

    # Доказательные выводы рассчитываются детерминированно, без LLM.
    insights = EvidenceBasedInsightEngine(
        filtered_df,
        column_profiles=column_profiles,
        analysis_context=analysis_context,
        structural_dependencies=structural_dependencies,
    ).generate()
    statistical_validation = StatisticalValidationEngine(
        filtered_df,
        column_profiles=column_profiles,
        analysis_context=analysis_context,
        structural_dependencies=structural_dependencies,
    ).analyze()
    temporal_analysis = TemporalAnalysisEngine(
        filtered_df,
        column_profiles=column_profiles,
        analysis_context=analysis_context,
    ).analyze()
    insights = _without_superseded_trends(insights, temporal_analysis)
    driver_analysis = DriverAnalysisEngine(
        filtered_df,
        temporal_analysis,
        column_profiles=column_profiles,
        analysis_context=analysis_context,
    ).analyze()
    segment_analysis = SegmentTimeEngine(
        filtered_df,
        temporal_analysis,
        column_profiles=column_profiles,
        analysis_context=analysis_context,
        statistical_validation=statistical_validation,
    ).analyze()
    change_effect = ChangeEffectEngine(
        filtered_df,
        prompt=prompt,
        column_profiles=column_profiles,
        analysis_context=analysis_context,
    ).analyze()
    ab_test = ABTestEngine(
        filtered_df,
        prompt=prompt,
        column_profiles=column_profiles,
        analysis_context=analysis_context,
    ).analyze()
    pattern_analysis = AnomalySegmentationEngine(
        filtered_df,
        column_profiles=column_profiles,
    ).analyze()
    readiness = DatasetReadinessEngine(filtered_df).assess()

    result = {
        "kpis": kpis,
        "charts": charts,
        "tables": tables,
        "ai_summary": ai_summary,
        "insights": insights,
        "statistical_validation": statistical_validation,
        "temporal_analysis": temporal_analysis,
        "driver_analysis": driver_analysis,
        "segment_analysis": segment_analysis,
        "change_effect": change_effect,
        "ab_test": ab_test,
        "pattern_analysis": pattern_analysis,
        "readiness": readiness,
        "df_shape": filtered_df.shape,
        "analysis_context": analysis_context,
        "structural_dependencies": structural_dependencies,
    }
    result["decision_brief"] = build_decision_brief(result, readiness)
    result["data_profile"] = safe_profile_data(
        filtered_df,
        column_profiles=column_profiles,
        prompt=prompt,
        confirmed=validated_contract is not None,
    )
    result["domain"] = safe_apply_domain(filtered_df, result["data_profile"], prompt)
    result["task_route"] = safe_route_task(result["data_profile"], prompt, domain=result["domain"])
    route = result["task_route"]
    if route.get("task") == "experiment" and route.get("status") == "routed" and ab_test.get("status") == "not_requested":
        # The router read the question as a readout of the split the profile found ("did the new checkout increase
        # purchases?" on control/new_checkout rows): run the A/B engine as asked for one.
        ab_test = ABTestEngine(filtered_df, prompt=f"{prompt} A/B test", column_profiles=column_profiles,
                               analysis_context=analysis_context).analyze()
        result["ab_test"] = ab_test
    if route.get("task") == "forecast_panel" and route.get("status") == "routed":
        # Forecasts and predictions run only when the router chose them; the others run on every upload.
        result["panel_forecast"] = safe_run_panel_forecast(filtered_df, result["data_profile"], prompt)
    if route.get("task") == "forecast_series" and route.get("status") == "routed":
        result["series_forecast"] = safe_run_series_forecast(filtered_df, result["data_profile"], prompt)
    leaks: List[Dict[str, Any]] = []
    if route.get("task") == "predict" and route.get("status") == "routed":
        if table_assembly is not None and not (
            table_assembly.get("snapshot") and table_assembly.get("snapshot_confirmed") is True
        ):
            raise ValueError("Multi-table predictions require a reviewed decision date.")
        # A column that tells the outcome almost perfectly is recorded after it: the model learns without it.
        model_df, leaks = prediction_frame(filtered_df, route, result["data_profile"].get("roles") or {})
        result["prediction"] = safe_run_prediction(model_df, result["data_profile"], route, prompt)
        if leaks and isinstance(result["prediction"].get("notes"), list):
            result["prediction"]["notes"].append(
                "Left out as probably recorded after the outcome: " + ", ".join(leak["column"] for leak in leaks) + ".")
    # Ask or stop instead of answering another question: the report leads with this when it is not "answer".
    if route.get("calculation") or route.get("revenue_scenario") or route.get("task") == "change_drivers":
        result["question_check"] = check_upload(filtered_df, prompt, profile=result["data_profile"], route=route,
                                                domain=result["domain"], profiles=column_profiles)
        if route.get("calculation"):
            add_calculation(result["question_check"], filtered_df, column_profiles, result["domain"])
    else:
        result["question_check"] = safe_check_question(prompt, filtered_df, result["data_profile"], route)
    result["findings"] = collect_findings(result, filtered_df)
    report = safe_build_two_level_report(result["findings"], route, result["domain"], result.get("analysis_context"),
                                         gate=result["question_check"])
    if not route.get("revenue_scenario") and result["question_check"].get("status") in {"answer", "ask"}:
        # The question fits; now the data behind the answer: an empty measure, a leak, one row that makes it...
        # (when the wording is unclear, only an empty or constant measure is said instead).
        conditions = (result["question_check"].get("direct_answer") or {}).get("filters")
        answer_df = filter_rows(filtered_df, conditions) if conditions else filtered_df
        items = safe_answer_items(answer_df, prompt, result["data_profile"], route, report, leaks)
        if items:
            result["question_check"] = combine_gate(result["question_check"], items)
            report = safe_build_two_level_report(result["findings"], route, result["domain"],
                                                 result.get("analysis_context"), gate=result["question_check"])
    result["two_level_report"] = report
    return result


def _without_superseded_trends(
    insights: List[Dict[str, Any]],
    temporal_analysis: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Drop the descriptive early-vs-late change when a validated trend test covers the same measure.

    The descriptive insight compares raw rows from the first and last fifth of
    the timeline without aggregation or a significance test, so it can
    contradict the autocorrelation-robust result for the same column.
    """
    if temporal_analysis.get("status") != "ok":
        return insights
    analyzed = {item.get("column") for item in temporal_analysis.get("series") or []}
    return [
        insight
        for insight in insights
        if not (
            insight.get("insight_id") == "strongest-trend"
            and (insight.get("metrics") or {}).get("value_column") in analyzed
        )
    ]


def _apply_filters(df: pd.DataFrame, filters: List[Filter]) -> pd.DataFrame:
    """Применяет фильтры к DataFrame"""
    filtered_df = df.copy()
    
    for filter_obj in filters:
        if filter_obj.where:
            try:
                mask = _evaluate_filter_condition(filtered_df, filter_obj.where)
                filtered_df = filtered_df.loc[mask]
            except Exception as e:
                print(f"Filter error for {filter_obj.field}: {e}")
                continue
        
        if filter_obj.values:
            # Фильтр по значениям
            if filter_obj.field in filtered_df.columns:
                filtered_df = filtered_df[filtered_df[filter_obj.field].isin(filter_obj.values)]
    
    return filtered_df


def _generate_kpis(df: pd.DataFrame, metrics: List[Metric], column_profiles=None) -> List[Dict[str, str]]:
    """Генерирует KPI карточки"""
    kpis = []
    
    for metric in metrics:
        try:
            value = _evaluate_metric(df, metric.expr)
            column = _metric_column(metric.expr)
            kind = semantic_value_kind(df, column, column_profiles) if metric.fmt == "percent" else None
            prefix = display_currency(df, column, column_profiles) if metric.fmt == "currency" else ""
            if metric.fmt == "currency" and not prefix:
                continue
            formatted_value = _format_value(value, metric.fmt, kind=kind, prefix=prefix)

            kpis.append({
                "title": metric.title,
                "value": formatted_value,
                "tooltip": f"Calculation: {metric.expr}"
            })
        except Exception as e:
            print(f"Metric error for {metric.title}: {e}")
            kpis.append({
                "title": metric.title,
                "value": "Unavailable",
                "tooltip": f"Calculation error: {str(e)}"
            })
    
    return kpis


def _evaluate_metric(df: pd.DataFrame, expr: str) -> float:
    """Вычисляет KPI через безопасный белый список агрегатов и арифметики."""
    tree, aliases = _parse_dsl_expression(expr, df.columns)

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            operations = {
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Mult: operator.mul,
                ast.Div: operator.truediv,
                ast.FloorDiv: operator.floordiv,
                ast.Mod: operator.mod,
                ast.Pow: operator.pow,
            }
            operation = operations.get(type(node.op))
            if operation is None:
                raise UnsafeExpressionError("Unsupported arithmetic operator")
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise UnsafeExpressionError("Exponent is too large")
            return operation(left, right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise UnsafeExpressionError("Only named aggregate functions are allowed")

            function_name = node.func.id
            if function_name == "count" and not node.args:
                return len(df)
            if len(node.args) != 1:
                raise UnsafeExpressionError(
                    f"Function '{function_name}' expects exactly one column"
                )

            column = _resolve_column(df, node.args[0], aliases)
            series = df[column]
            if function_name == "count":
                return series.count()
            if function_name == "nunique":
                return series.nunique()
            if function_name in {"sum", "mean", "median", "std"}:
                if not pd.api.types.is_numeric_dtype(series):
                    raise ValueError(f"Column '{column}' is not numeric")
                return getattr(series, function_name)()
            if function_name in {"min", "max"}:
                if not pd.api.types.is_numeric_dtype(series):
                    return series.nunique()
                return getattr(series, function_name)()
            raise UnsafeExpressionError(f"Function '{function_name}' is not allowed")

        raise UnsafeExpressionError(
            f"Operation '{type(node).__name__}' is not allowed in metric expressions"
        )

    result = evaluate(tree)
    if not isinstance(result, Number):
        raise UnsafeExpressionError("Metric expression must produce a number")
    return result


def _format_value(value: float, fmt: str, *, kind=None, prefix="$") -> str:
    """Форматирует значение согласно типу"""
    try:
        if fmt == "currency":
            return f"{prefix}{value:,.2f}"
        elif fmt == "percent":
            # A small aggregate alone cannot distinguish 0.5% from 50%.
            fraction = kind == "ratio" or (kind != "percent" and -1 <= value <= 1)
            percentage = value * 100 if fraction else value
            return f"{percentage:.1f}%"
        elif fmt == "number":
            numeric = float(value)
            if numeric == 0:
                return "0"
            if numeric.is_integer():
                return f"{numeric:,.0f}"
            magnitude = abs(numeric)
            if magnitude < 0.001:
                return f"{numeric:.4g}"
            precision = 4 if magnitude < 1 else 2
            return f"{numeric:,.{precision}f}".rstrip("0").rstrip(".")
        else:
            return f"{value:,.2f}"
    except (OverflowError, ValueError, TypeError):
        # Если форматирование не удается, возвращаем как строку
        return str(value)


def _format_audit_value(
    frame: pd.DataFrame,
    column: str | None,
    value: Any,
    *,
    metric: str | None = None,
    column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
) -> str:
    """Format a table cell for review without changing the source value."""
    if value is None or pd.isna(value):
        return "—"
    if pd.api.types.is_bool(value):
        return "Yes" if bool(value) else "No"
    if not isinstance(value, Number):
        return str(value)

    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)
    if not math.isfinite(numeric):
        return "—"
    if metric == "count":
        return f"{numeric:,.0f}"

    kind = semantic_value_kind(frame, column, column_profiles)
    if kind == "ratio":
        return f"{numeric:.2%}"
    if kind == "percent":
        return f"{numeric:,.2f}%"
    if kind == "currency":
        return f"{display_currency(frame, column, column_profiles)}{numeric:,.2f}"
    return _format_value(numeric, "number")


def _generate_charts(
    df: pd.DataFrame,
    charts: List[Chart],
    *,
    column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
) -> List[Dict[str, str]]:
    """Генерирует графики"""
    chart_list = []
    
    for chart in charts:
        try:
            html = _create_chart_html(
                df,
                chart,
                column_profiles=column_profiles,
            )
            chart_list.append({
                "title": chart.title or f"Chart: {chart.type}",
                "type": chart.type,
                "kind": chart_kind_label(chart.type),
                "html": html
            })
        except Exception as e:
            print(f"Chart error for {chart.title}: {e}")
            chart_list.append({
                "title": chart.title or f"Chart: {chart.type}",
                "type": chart.type,
                "kind": chart_kind_label(chart.type),
                "html": f"<div>Chart generation error: {escape(str(e))}</div>"
            })
    
    return chart_list


def _create_chart_html(
    df: pd.DataFrame,
    chart: Chart,
    *,
    column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
) -> str:
    """Создает HTML графика; аналитические выводы формируются отдельно."""
    
    if chart.type == "bar":
        if chart.agg and chart.y:
            # Агрегированные данные
            if chart.group:
                grouped = df.groupby(chart.group)[chart.y].agg(chart.agg).reset_index()
                fig = px.bar(grouped, x=chart.group, y=chart.y, title=chart.title)
            else:
                fig = px.bar(df, x=chart.x, y=chart.y, title=chart.title)
        else:
            # Простой подсчет
            value_counts = df[chart.x].value_counts()
            if chart.top:
                value_counts = value_counts.head(chart.top)
            fig = px.bar(x=value_counts.index, y=value_counts.values, title=chart.title)
    
    elif chart.type == "line":
        if chart.y:
            fig = px.line(df, x=chart.x, y=chart.y, title=chart.title)
        else:
            # Временной ряд
            value_counts = df[chart.x].value_counts().sort_index()
            fig = px.line(x=value_counts.index, y=value_counts.values, title=chart.title)
    
    elif chart.type == "scatter":
        if chart.y:
            fig = px.scatter(df, x=chart.x, y=chart.y, title=chart.title)
        else:
            fig = px.scatter(df, x=chart.x, title=chart.title)
    
    elif chart.type == "hist":
        fig = px.histogram(df, x=chart.x, title=chart.title)
    
    elif chart.type == "pie":
        if chart.y and chart.agg:
            # Агрегированные данные для pie chart
            if chart.group:
                grouped = df.groupby(chart.group)[chart.y].agg(chart.agg).reset_index()
                fig = px.pie(grouped, names=chart.group, values=chart.y, title=chart.title)
            else:
                fig = px.pie(df, names=chart.x, values=chart.y, title=chart.title)
        else:
            # Простой подсчет
            value_counts = df[chart.x].value_counts()
            if chart.top:
                value_counts = value_counts.head(chart.top)
            fig = px.pie(values=value_counts.values, names=value_counts.index, title=chart.title)
    
    elif chart.type == "gauge":
        # Gauge chart для KPI метрик
        if chart.y:
            # Вычисляем значение для gauge
            if chart.agg == "mean":
                value = df[chart.y].mean()
            elif chart.agg == "sum":
                value = df[chart.y].sum()
            elif chart.agg == "count":
                value = len(df)
            else:
                value = df[chart.y].mean()

            # Определяем максимальное значение
            max_value = df[chart.y].max() * 1.2 if chart.agg in ["mean", "sum"] else len(df) * 1.2

            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = value,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': chart.title},
                delta = {'reference': max_value * 0.8},
                gauge = {
                    'axis': {'range': [None, max_value]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, max_value * 0.4], 'color': "lightgray"},
                        {'range': [max_value * 0.4, max_value * 0.6], 'color': "gray"},
                        {'range': [max_value * 0.6, max_value * 0.8], 'color': "orange"},
                        {'range': [max_value * 0.8, max_value], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': max_value * 0.9
                    }
                }
            ))
        else:
            # Простой gauge для подсчета записей
            value = len(df)
            max_value = value * 1.2

            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = value,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': chart.title},
                gauge = {
                    'axis': {'range': [None, max_value]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, max_value * 0.4], 'color': "lightgray"},
                        {'range': [max_value * 0.4, max_value * 0.6], 'color': "gray"},
                        {'range': [max_value * 0.6, max_value * 0.8], 'color': "orange"},
                        {'range': [max_value * 0.8, max_value], 'color': "green"}
                    ]
                }
            ))

    else:  # area
        if chart.y:
            fig = px.area(df, x=chart.x, y=chart.y, title=chart.title)
        else:
            value_counts = df[chart.x].value_counts().sort_index()
            fig = px.area(x=value_counts.index, y=value_counts.values, title=chart.title)

    apply_evidence_chart_theme(
        fig,
        chart,
        df,
        column_profiles=column_profiles,
    )

    # Plotly загружается один раз шаблоном страницы.
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config=CHART_CONFIG,
        default_width="100%",
        default_height="350px",
    )


def _generate_tables(
    df: pd.DataFrame,
    viz_spec: VizSpec,
    *,
    column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Генерирует таблицы"""
    tables = []
    overview_rows = [
        [
            _format_audit_value(
                df,
                column,
                value,
                column_profiles=column_profiles,
            )
            for column, value in zip(df.columns, row)
        ]
        for row in df.head(10).itertuples(index=False, name=None)
    ]
    
    # Основная таблица данных
    tables.append({
        "title": "Data Overview",
        "headers": list(df.columns),
        "rows": overview_rows,
    })
    
    # Статистика по числовым колонкам
    numeric_cols = (
        [
            column
            for column in df.columns
            if (column_profiles or {}).get(column, {}).get("role") == "measure"
        ]
        if column_profiles is not None
        else list(df.select_dtypes(include='number').columns)
    )
    if len(numeric_cols) > 0:
        stats_df = df[numeric_cols].describe()
        tables.append({
            "title": "Numeric Columns Statistics",
            "headers": ["Metric"] + list(stats_df.columns),
            "rows": [
                [str(metric)]
                + [
                    _format_audit_value(
                        df,
                        column,
                        value,
                        metric=str(metric),
                        column_profiles=column_profiles,
                    )
                    for column, value in row.items()
                ]
                for metric, row in stats_df.iterrows()
            ],
        })
    
    # Топ значения по категориальным колонкам
    categorical_cols = (
        [
            column
            for column in df.columns
            if (column_profiles or {}).get(column, {}).get("role") == "category"
        ]
        if column_profiles is not None
        else list(
            df.select_dtypes(
                include=["object", "string", "category", "bool"]
            ).columns
        )
    )
    useful_categorical_cols = [
        col for col in categorical_cols
        if _is_useful_category_summary(
            df,
            col,
            column_profiles=column_profiles,
        )
    ]
    for col in useful_categorical_cols[:3]:
        value_counts = df[col].value_counts().head(10)
        tables.append({
            "title": f"Top Values: {col}",
            "headers": [col, "Count"],
            "rows": [
                [
                    _format_audit_value(
                        df,
                        col,
                        value,
                        column_profiles=column_profiles,
                    ),
                    _format_audit_value(
                        df,
                        None,
                        count,
                        metric="count",
                        column_profiles=column_profiles,
                    ),
                ]
                for value, count in value_counts.items()
            ],
        })
    
    return tables


def _is_useful_category_summary(
    df: pd.DataFrame,
    column: str,
    *,
    column_profiles: Optional[Mapping[Any, Mapping[str, Any]]] = None,
) -> bool:
    """Exclude date-like and near-unique fields from Top Values tables."""
    if column_profiles is not None:
        return column_profiles.get(column, {}).get("role") == "category" and (
            int(column_profiles.get(column, {}).get("unique_count", 0)) < 20
            or float(column_profiles.get(column, {}).get("unique_ratio", 0.0)) <= 0.5
        )
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(column))
    terms = {
        part for part in re.split(r"[^a-z0-9]+", normalized.lower()) if part
    }
    temporal_terms = {
        "date", "datetime", "day", "month", "quarter", "time", "timestamp", "week", "year"
    }
    if terms & temporal_terms:
        return False

    non_missing_count = int(df[column].notna().sum())
    if non_missing_count == 0:
        return False
    unique_count = int(df[column].nunique(dropna=True))
    return unique_count < 20 or unique_count / non_missing_count <= 0.5


def _generate_ai_summary(df: pd.DataFrame, viz_spec: VizSpec) -> str:
    """Генерирует AI summary"""
    summary_parts = []
    
    # Основная информация
    summary_parts.append(f"📊 Dashboard Analysis: {viz_spec.title}")
    summary_parts.append(f"📈 Analyzed {len(df):,} records and {len(df.columns)} columns")
    
    # Информация о метриках
    if viz_spec.metrics:
        summary_parts.append(f"📋 Created {len(viz_spec.metrics)} KPI metrics")
    
    # Информация о графиках
    if viz_spec.charts:
        chart_types = [chart.type for chart in viz_spec.charts]
        summary_parts.append(f"📊 Created {len(viz_spec.charts)} charts: {', '.join(set(chart_types))}")
    
    # Не называем пустые поля фильтра фактически применёнными ограничениями.
    active_filters = [
        filter_obj
        for filter_obj in viz_spec.filters
        if filter_obj.where or filter_obj.values
    ]
    if active_filters:
        summary_parts.append(f"🔍 Applied {len(active_filters)} filters")
    elif viz_spec.filters:
        field_label = "field" if len(viz_spec.filters) == 1 else "fields"
        summary_parts.append(
            f"🔍 Configured {len(viz_spec.filters)} filter {field_label}"
        )
    
    # Комментарии из спецификации
    if viz_spec.comments:
        summary_parts.extend(viz_spec.comments)
    
    return "\n".join(summary_parts)

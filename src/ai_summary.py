'''import os
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)


def generate_ai_summary(df: pd.DataFrame) -> str:
    try:
        sample = df.head(100).to_csv(index=False)

        prompt = f"""
"Ты профессиональный дата-аналитик. Сделай краткое резюме по следующим данным таблицы. "
    "Ответ предоставь в виде структурированного отчета с пунктами. Не пиши ничего лишнего — "
    "не повторяй саму инструкцию и не добавляй вводных слов. Укажи:\n"
    "1. Основные статистические наблюдения по первым 5 строкам таблицы\n"
    "2. Интересные закономерности и аномалии\n"
    "3. Возможные выводы и рекомендации\n\n"
    f"Вот таблица:\n\n{preview}"

Вот фрагмент данных:
{sample}
"""

        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Ты — эксперт по анализу данных."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print(f"❌ Ошибка при генерации AI-резюме: {e}")
        return "⚠️ Не удалось сгенерировать AI-анализ."
        '''

# src/ai_summary.py


import os
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

from src.core import audit_log
from src.core.privacy import mask_preview

load_dotenv()


def _openai_client():
    """Create the API client only when an AI summary is requested."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def external_ai_enabled() -> bool:
    """Rows leave the server for an outside model only when the operator turned it on."""
    return os.getenv("DATA_PRISM_EXTERNAL_AI", "").strip().lower() in {"1", "true", "yes", "on"}


def generate_ai_summary_openai(df: pd.DataFrame, max_rows=4) -> str:
    if not external_ai_enabled():
        return ("AI summary is off: this server sends no data to outside language models "
                "(set DATA_PRISM_EXTERNAL_AI=on and OPENAI_API_KEY to allow it).")
    # Personal data is replaced before anything leaves; detection looks at more rows than are sent.
    sent = mask_preview(df.iloc[:200, :6]).head(max_rows)
    preview = sent.to_string(index=False)
    num_rows, num_cols = df.shape

    prompt = (
        f"Summarize the dataset. Rows: {num_rows}. Columns: {num_cols}.\n"
        "Use these headings and limit observations to the provided preview:\n\n"
        "**Dataset overview:**\n"
        "- Rows: ...\n"
        "- Columns: ...\n\n"
        "**Key observations:**\n"
        "- ...\n\n"
        "**Potential anomalies:**\n"
        "- ...\n\n"
        "**Conclusion:**\n"
        "...\n\n"
        f"First rows:\n{preview}"
    )

    try:
        client = _openai_client()
        if client is None:
            return "⚠️ AI summary is unavailable because OPENAI_API_KEY is not configured."
        audit_log.record("external_ai_request", details={
            "destination": "OpenAI", "model": "gpt-3.5-turbo", "purpose": "dataset summary",
            "rows_sent": int(len(sent)), "columns_sent": int(sent.shape[1]),
        })
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # или gpt-4, если доступен
            messages=[
                {"role": "system", "content": "Write the summary in English. Preserve quoted source column names and values in their original form."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=700
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return f"❌ Could not generate the AI summary: {e}"

"""English / Russian interface: every text has a Russian translation, and the language choice works."""
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from flask import Flask, render_template_string

from vibedash import i18n
from vibedash.billing import PLANS
from vibedash.i18n_extract import python_keys, template_keys

ROOT = Path(__file__).resolve().parents[1]
# Templates no route renders any more; they are kept for old links only.
UNUSED_TEMPLATES = {"vibedash_index.html", "vibedash_preview.html", "dashboard.html", "report_template.html"}


def interface_texts():
    keys, plurals = set(), set()
    for path in sorted((ROOT / "templates").glob("*.html")):
        if path.name in UNUSED_TEMPLATES:
            continue
        found, plural_found = template_keys(path)
        keys |= found
        plurals |= plural_found
    for path in sorted((ROOT / "vibedash").glob("*.py")):
        found, plural_found = python_keys(path)
        keys |= found
        plurals |= plural_found
    for plan in PLANS.values():
        keys |= {plan.title, plan.price, *plan.summary}
    return keys, plurals


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads((ROOT / "vibedash" / "translations" / "ru.json").read_text(encoding="utf-8"))
        self.catalog = i18n.catalog("ru")

    def test_every_text_has_a_russian_translation_with_the_same_placeholders(self):
        keys, plurals = interface_texts()
        self.assertGreater(len(keys), 1000)
        missing = sorted(key for key in keys if not isinstance(self.catalog.get(key), str))
        self.assertEqual(missing, [], f"{len(missing)} texts have no Russian translation")
        for key in keys:
            self.assertEqual(i18n.placeholders(self.catalog[key]), i18n.placeholders(key), key)
        for key in plurals:
            forms = self.catalog.get(key)
            self.assertIsInstance(forms, list, key)
            self.assertEqual(len(forms), 3, key)
            for form in forms:
                self.assertEqual(i18n.placeholders(form), i18n.placeholders(key), key)

    def test_no_stale_or_untranslated_entries(self):
        keys, plurals = interface_texts()
        stale = sorted(key for key in self.raw if not key.startswith("//") and key not in keys | plurals)
        self.assertEqual(stale, [])
        cyrillic = re.compile(r"[А-Яа-яЁё]")
        # Texts that stay the same in Russian: names, codes, units and symbols.
        unchanged = [key for key, value in self.catalog.items() if isinstance(value, str) and not cyrillic.search(value)]
        for key in unchanged:
            self.assertIsNone(re.search(r"\b[a-z]{3,}\b", re.sub(r"\{\w+\}", "", self.catalog[key])), key)

    def test_russian_plural_forms(self):
        self.assertEqual([i18n._russian_form(n) for n in (1, 2, 4, 5, 11, 12, 14, 21, 22, 25, 101, 111, 0)],
                         [0, 1, 1, 2, 2, 2, 2, 0, 1, 2, 0, 2, 2])


class LanguageChoiceTest(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        i18n.install(self.app)

    def choose(self, path="/", headers=None):
        with self.app.test_request_context(path, headers=headers or {}):
            return i18n.language()

    def test_order_query_cookie_header_default(self):
        self.assertEqual(self.choose(), "en")
        self.assertEqual(self.choose(headers={"Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8"}), "ru")
        self.assertEqual(self.choose(headers={"Accept-Language": "en;q=0.5,ru;q=0.4"}), "en")
        self.assertEqual(self.choose(headers={"Accept-Language": "de,fr;q=0.9"}), "en")
        self.assertEqual(self.choose(headers={"Accept-Language": "de,ru;q=0.3"}), "ru")
        self.assertEqual(self.choose(headers={"Cookie": "dp_lang=ru", "Accept-Language": "en"}), "ru")
        self.assertEqual(self.choose("/?lang=en", headers={"Cookie": "dp_lang=ru"}), "en")
        self.assertEqual(self.choose("/?lang=xx", headers={"Cookie": "dp_lang=zz"}), "en")

    def test_translate_formats_and_falls_back_to_english(self):
        with self.app.test_request_context("/?lang=ru"):
            self.assertEqual(i18n.gettext("Yes"), "Да")
            self.assertEqual(i18n.gettext("{value} UTC", value="10:00"), "10:00 UTC")
            self.assertEqual(i18n.gettext("A text nobody translated {x}", x=1), "A text nobody translated 1")
            self.assertEqual(i18n.gettext(None), None)
            self.assertEqual(i18n.plural(3, "{count} saved prospective forecast.", "{count} saved prospective forecasts."),
                             "3 сохранённых прогноза на будущее.")
            self.assertEqual(i18n.plural(25, "{count} saved prospective forecast.", "{count} saved prospective forecasts."),
                             "25 сохранённых прогнозов на будущее.")
        with self.app.test_request_context("/"):
            self.assertEqual(i18n.gettext("Yes"), "Yes")
            self.assertEqual(i18n.plural(1, "{count} saved prospective forecast.", "{count} saved prospective forecasts."),
                             "1 saved prospective forecast.")
            self.assertEqual(i18n.plural(2, "{count} saved prospective forecast.", "{count} saved prospective forecasts."),
                             "2 saved prospective forecasts.")

    def test_templates_without_a_request_stay_english(self):
        self.assertEqual(i18n.gettext("Yes"), "Yes")
        with self.app.app_context():
            self.assertEqual(render_template_string("{{ _('Yes') }}"), "Yes")

    def test_script_text_holds_only_the_page_texts_and_is_empty_in_english(self):
        with self.app.test_request_context("/"):
            self.assertEqual(i18n.script_text("vibedash_landing.html"), {})
        with self.app.test_request_context("/?lang=ru"):
            texts = i18n.script_text("vibedash_landing.html")
        source = (ROOT / "templates" / "vibedash_landing.html").read_text(encoding="utf-8")
        self.assertGreater(len(texts), 50)
        self.assertLessEqual(set(texts), set(i18n.script_keys(source)))
        self.assertNotIn("Yes", texts)


class PagesTest(unittest.TestCase):
    PAGES = ("/vibedash/", "/vibedash/pricing", "/vibedash/terms", "/vibedash/privacy-policy", "/vibedash/login",
             "/vibedash/history", "/vibedash/decisions")

    def setUp(self):
        import web_app

        self.web_app = web_app
        self.directory = TemporaryDirectory()
        root = Path(self.directory.name)
        for name in ("uploads", "reports", "baselines"):
            (root / name).mkdir()
        self.config = mock.patch.dict(web_app.app.config, {
            "TESTING": True, "SESSION_COOKIE_SECURE": False,
            "DATA_PRISM_PRODUCT_ANALYTICS": {"enabled": True, "experiments": ()},
            "DATA_PRISM_PRODUCT_ANALYTICS_PATH": str(root / "analytics" / "product.sqlite3"),
            "VIBEDASH_ACCOUNT_STORE_PATH": str(root / "accounts" / "accounts.sqlite3"),
            "VIBEDASH_JOB_STORE_PATH": str(root / "jobs" / "analysis_jobs.sqlite3"),
            "UPLOAD_FOLDER": str(root / "uploads"), "REPORT_FOLDER": str(root / "reports"),
            "BASELINE_FOLDER": str(root / "baselines"),
        })
        self.config.start()
        self.client = web_app.app.test_client()

    def tearDown(self):
        for key in ("vibedash_billing_store", "vibedash_account_store", "data_prism_product_analytics"):
            old = self.web_app.app.extensions.pop(key, None)
            if hasattr(old, "close"):
                old.close()
        self.config.stop()
        self.directory.cleanup()

    def get(self, path, **kwargs):
        response = self.client.get(path, **kwargs)
        if response.status_code in (301, 302, 303):
            response = self.client.get(response.headers["Location"], **kwargs)
        self.assertEqual(response.status_code, 200, path)
        return response

    def test_pages_render_in_both_languages(self):
        for path in self.PAGES:
            english = self.get(path, headers={"Accept-Language": "en"}).get_data(as_text=True)
            self.assertIn('lang="en"', english, path)
            self.assertIsNone(re.search(r"[А-Яа-яЁё]{4,}", re.sub(r'<nav class="language-switch".*?</nav>', "",
                                                                   english, flags=re.S)), path)
            russian = self.get(path, headers={"Accept-Language": "ru"}).get_data(as_text=True)
            self.assertIn('lang="ru"', russian, path)
            self.assertIn('class="language-switch"', russian, path)
            self.assertGreater(len(re.findall(r"[А-Яа-яЁё]{3,}", russian)), 20, path)

    def test_russian_pages_have_little_english_left(self):
        for path in ("/vibedash/", "/vibedash/pricing", "/vibedash/privacy-policy"):
            html = self.get(path + "?lang=ru").get_data(as_text=True)
            text = re.sub(r"<(script|style)\b.*?</\1>", " ", html, flags=re.S)
            text = re.sub(r"<[^>]+>", " ", text)
            words = re.findall(r"[A-Za-z]{4,}|[А-Яа-яЁё]{4,}", text)
            latin = [word for word in words if re.match(r"[A-Za-z]", word)
                     and word not in {"Data", "Prism", "VibeDash", "Lemon", "Squeezy", "OpenAI", "Docker", "Render",
                                      "Team", "Global", "Privacy", "Control", "Track", "Excel", "Parquet", "SaaS", "JavaScript",
                                      "cookies", "mail", "dp_visitor"}]
            self.assertLess(len(latin) / max(len(words), 1), 0.03, (path, latin[:40]))

    def test_switch_sets_the_cookie_and_goes_back_safely(self):
        response = self.client.get("/vibedash/language/ru?next=/vibedash/pricing")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].endswith("/vibedash/pricing"))
        self.assertIn("dp_lang=ru", " ".join(response.headers.getlist("Set-Cookie")))
        self.assertIn('lang="ru"', self.get("/vibedash/pricing").get_data(as_text=True))
        for unsafe in ("https://evil.example/", "//evil.example/", "/\\evil.example", "javascript:alert(1)"):
            response = self.client.get("/vibedash/language/en", query_string={"next": unsafe})
            self.assertEqual(response.status_code, 302)
            self.assertNotIn("evil", response.headers["Location"])
            self.assertNotIn("javascript", response.headers["Location"])
        self.assertNotIn("dp_lang", " ".join(self.client.get("/vibedash/language/xx").headers.getlist("Set-Cookie")))
        self.assertIn('lang="en"', self.get("/vibedash/pricing").get_data(as_text=True))

    def test_query_parameter_is_remembered_and_responses_vary(self):
        response = self.client.get("/vibedash/pricing?lang=ru")
        self.assertIn("dp_lang=ru", " ".join(response.headers.getlist("Set-Cookie")))
        self.assertIn("Accept-Language", response.headers.get("Vary", ""))
        self.assertIn("Cookie", response.headers.get("Vary", ""))
        self.assertIn('lang="ru"', self.get("/vibedash/").get_data(as_text=True))

    def test_json_errors_are_translated(self):
        english = self.client.get("/vibedash/decisions/bad")
        self.assertEqual(english.status_code, 404)
        self.assertEqual(english.get_json()["error"], "Decision case not found.")
        russian = self.client.get("/vibedash/decisions/bad", headers={"Accept-Language": "ru"})
        self.assertEqual(russian.status_code, 404)
        self.assertEqual(russian.get_json()["error"], i18n.catalog("ru")["Decision case not found."])
        self.assertIn("application/json", russian.headers["Content-Type"])


if __name__ == "__main__":
    unittest.main()

"""Terms and privacy policy, written from what the code does.

Every statement here is backed by a setting or a behaviour of this
repository (retention hours, masking, merchant of record, no outside
language model by default), so the text changes with the product. It is a
plain description, not legal advice: have it reviewed before the first
paid customer, and add what your jurisdiction requires.
"""

from __future__ import annotations

from typing import List, Mapping, Tuple

from .i18n import gettext as _

UPDATED = "2026-12-09"
Section = Tuple[str, List[str]]


def operator(config: Mapping) -> str:
    """Who runs the service; empty until DATA_PRISM_OPERATOR_NAME is set (required before selling)."""
    return (config.get("DATA_PRISM_OPERATOR_NAME") or "").strip()


def terms(config: Mapping) -> List[Section]:
    retention = config.get("VIBEDASH_RETENTION_HOURS", 24)
    return [
        (_("The service"), [
            _("Data Prism analyses tables you upload and answers questions about them: it profiles the data, "
            "chooses a method for the question, compares it with a simple baseline and reports the result with "
            "its uncertainty and limitations."),
            _("Results describe patterns in the data you supplied. Unless a randomised experiment is analysed, they do "
            "not establish cause and effect, and no result is a guarantee about the future. You decide what to do "
            "with them."),
        ]),
        (_("Your data"), [
            _("You keep all rights to the data you upload and to the results. Upload only data you are allowed to "
            "process; do not upload special categories of personal data (health, biometrics, beliefs) unless you "
            "run Data Prism on your own server."),
            _("Uploads and results are deleted after {retention} hours unless you keep them in your account. "
            "Personal data found in a table is replaced with codes when it is read; see the privacy policy.", retention=retention),
        ]),
        (_("Plans and payment"), [
            _("The free plan allows a limited number of analyses a month. Paid plans are sold by our reseller "
            "Lemon Squeezy, who is the merchant of record: their terms of sale apply to the purchase, they charge "
            "the tax of your country and issue the invoice."),
            _("A subscription renews every month until you cancel it in the customer portal. After cancelling, the "
            "plan stays until the end of the period already paid. Unused analyses do not carry over."),
        ]),
        (_("Accounts"), [
            _("Keep your password and recovery codes safe; we cannot recover an account without them. You can "
            "export your account data and delete your account from the account page. An active paid "
            "subscription must be cancelled before the account is deleted."),
        ]),
        (_("Availability and liability"), [
            _("The service is provided as it is, without a guarantee of uninterrupted availability. To the extent "
            "the law allows, liability is limited to the amount you paid in the twelve months before the claim."),
        ]),
    ]


def _product_analytics(config: Mapping) -> List[Section]:
    settings = config.get("DATA_PRISM_PRODUCT_ANALYTICS") or {}
    if not settings.get("enabled"):
        return []
    return [(_("Product analytics"), [
        _("To learn where people get stuck, we count which steps a browser reaches: opening the first screen, "
          "checking a table, starting an analysis, getting a result, downloading or exporting it, viewing prices "
          "and starting a plan. Each record holds only the step's name from a fixed list, the date and time, and "
          "a label such as demo or upload, under a random code kept in a cookie (dp_visitor, 90 days). Never "
          "file names, column names, questions, values, e-mail or IP addresses."),
        _("We may show two versions of a page to compare them; which one you see is decided from the same code."),
        _("Records are deleted after 90 days and are never shared or sold. Browsers that send Global Privacy "
          "Control or Do Not Track, and automated clients, are not counted. You can turn it off below; that also "
          "deletes what was counted for your browser. Deleting your account does the same for the browser you "
          "delete it from."),
    ])]


def privacy(config: Mapping) -> List[Section]:
    retention = config.get("VIBEDASH_RETENTION_HOURS", 24)
    external = bool(config.get("DATA_PRISM_EXTERNAL_AI"))
    return [
        (_("What we process"), [
            _("Account: your e-mail address and a hash of your password; never the password itself."),
            _("Uploaded tables and the results computed from them."),
            _("Billing: your plan, its status and renewal date. Card details and billing addresses are held by "
            "Lemon Squeezy, not by us."),
            _("Server logs: technical events without the content of your data."),
        ]),
        *_product_analytics(config),
        (_("Personal data inside your tables"), [
            _("When a table is read, e-mail addresses, phone numbers, card and bank account numbers, IP addresses, "
            "national id numbers, names and street addresses are replaced with codes, and dates of birth are "
            "reduced to the year, before any analysis. The stored copy of the upload is replaced with the coded "
            "table. Coded data can still identify a person to whoever holds the key, so it remains personal data."),
        ]),
        (_("How long we keep it"), [
            _("Uploads and results: {retention} hours, unless you keep them in your account. Account data: until "
            "you delete the account. An audit record of each analysis (the size of the table, its fingerprint, "
            "the kinds of personal data found; never values) is kept to show what was done.", retention=retention),
        ]),
        (_("Who else receives it"), [
            _("Our hosting provider stores the service and its data. Lemon Squeezy processes payments.")
            + " " + (_("When enabled, a sample of coded rows is sent to OpenAI to write a summary.")
                     if external else _("No data is sent to outside language models.")),
        ]),
        (_("Your rights"), [
            _("You can download your account data and delete your account from the account page at any time, and "
            "write to us to ask what we hold about you, to correct it or to object to its use."),
        ]),
    ]

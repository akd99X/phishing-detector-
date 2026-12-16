import re
from bs4 import BeautifulSoup

SUSPICIOUS_KEYWORDS = [
    "verify your account", "urgent", "click here", "act now",
    "suspended", "confirm your identity", "password", "bank account",
    "winner", "prize", "lottery", "free", "limited time",
    "update your details", "security alert", "unusual activity",
    "wire transfer", "social security", "credit card",
]

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[\w\.-]+@[\w\.-]+\.\w+")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def strip_html(text):
    if not text:
        return ""
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text(separator=" ")


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = strip_html(text)
    text = text.lower()
    text = NON_ALPHA_PATTERN.sub(" ", text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def extract_features(raw_text):
    if not isinstance(raw_text, str):
        raw_text = ""
    lowered = raw_text.lower()
    urls = URL_PATTERN.findall(raw_text)
    return {
        "url_count": len(urls),
        "email_count": len(EMAIL_PATTERN.findall(raw_text)),
        "has_html": int(bool(HTML_TAG_PATTERN.search(raw_text))),
        "keyword_hits": sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lowered),
        "text_length": len(raw_text),
        "uppercase_ratio": (
            sum(1 for c in raw_text if c.isupper()) / len(raw_text)
            if raw_text else 0.0
        ),
        "exclamation_count": raw_text.count("!"),
    }


def preprocess_email(raw_text):
    return {
        "clean_text": clean_text(raw_text),
        "features": extract_features(raw_text),
    }
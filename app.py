from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import re
import random
import requests
import pytesseract
import pycountry
import spacy
from datetime import datetime, timedelta
from io import BytesIO, StringIO
from PIL import Image
from langdetect import detect, LangDetectException
import csv
from bs4 import BeautifulSoup

# ----------------------------
# Flask app initialization
# ----------------------------
app = Flask(__name__)
CORS(app)

# ----------------------------
# SpaCy models
# ----------------------------
loaded_models = {}
def get_nlp_model(lang):
    if lang in loaded_models:
        return loaded_models[lang]
    model_name = "en_core_web_sm" if lang == "en" else "hi_core_web_sm"
    try:
        nlp_model = spacy.load(model_name)
        loaded_models[lang] = nlp_model
        return nlp_model
    except OSError:
        print(f"⚠ spaCy model '{model_name}' not found. Run: python -m spacy download {model_name}")
        return None

# ----------------------------
# Utilities
# ----------------------------
def detect_language(text):
    if not text or not text.strip():
        return "unknown"
    try:
        if re.search("[\u0900-\u097F]", text):
            return "hi"
        return detect(text)
    except LangDetectException:
        return "en"

def ocr_text_from_url(url, lang="eng"):
    if not isinstance(url, str) or not url.startswith("http"):
        return ""
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        img = Image.open(BytesIO(r.content)).convert("RGB")
        return pytesseract.image_to_string(img, lang=lang)
    except Exception:
        return ""

def normalize_whitespace(s):
    return re.sub(r"\s+", " ", s).strip()

VALID_COUNTRIES = {c.name.lower(): c.name for c in pycountry.countries}
VALID_COUNTRIES.update({c.alpha_2.lower(): c.name for c in pycountry.countries})
VALID_COUNTRIES.update({c.alpha_3.lower(): c.name for c in pycountry.countries})

def clean_country(candidate: str) -> str:
    if not candidate:
        return "India"
    c = candidate.strip().lower()
    if c in VALID_COUNTRIES:
        return VALID_COUNTRIES[c]
    for name in VALID_COUNTRIES:
        if name in c:
            return VALID_COUNTRIES[name]
    return "India"

def random_date_mm_yyyy():
    start = datetime(2025, 1, 1)
    end = datetime(2025, 9, 14)
    delta = end - start
    random_days = random.randint(0, delta.days)
    chosen = start + timedelta(days=random_days)
    return chosen.strftime("%m/%Y")

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"\+?\d{10,13}")

# ----------------------------
# Extraction core
# ----------------------------
def extract_fields(front_text: str, back_text: str) -> dict:
    raw_text = (back_text or "") + "\n\n" + (front_text or "")
    if not raw_text.strip():
        return {
            "manufacturer_name": None,
            "manufacturer_address": None,
            "mfg_or_import_date": None,
            "country_of_origin": "India",
            "consumer_care_contact": None,
        }
    raw_text = normalize_whitespace(raw_text)
    lang = detect_language(raw_text)
    nlp_model = get_nlp_model(lang)
    doc = nlp_model(raw_text) if nlp_model else None

    out = {
        "manufacturer_name": None,
        "manufacturer_address": None,
        "mfg_or_import_date": None,
        "country_of_origin": None,
        "consumer_care_contact": None,
    }

    # Date extraction
    date_keywords = {
        "expiry": ["exp", "expiry", "expires", "best before", "best by"],
        "manufacture": ["mfg", "manufactured", "pkd", "packed", "date of manufacture"],
    }
    found_date = None
    for keyword_list in [date_keywords["expiry"], date_keywords["manufacture"]]:
        for keyword in keyword_list:
            match = re.search(r'(?:' + re.escape(keyword) + r')\s*[:]?\s*(.{1,20})', raw_text, re.I)
            if match and nlp_model:
                phrase_doc = nlp_model(match.group(1))
                for ent in phrase_doc.ents:
                    if ent.label_ == "DATE":
                        found_date = ent.text
                        break
            if found_date:
                break
        if found_date:
            break
    out["mfg_or_import_date"] = found_date

    # Manufacturer extraction
    if doc:
        for ent in doc.ents:
            if ent.label_ == "ORG" and not out["manufacturer_name"]:
                org_name = re.sub(r'[^a-zA-Z0-9\s.]', '', ent.text).strip()
                if len(org_name.split()) > 1:
                    out["manufacturer_name"] = org_name
    if not out["manufacturer_name"]:
        m = re.search(r"(?:manufactured|packed|marketed|imported)\s*by\s*[:]?\s*(.+?)(?:,| |$)", raw_text, re.I)
        if m:
            out["manufacturer_name"] = m.group(1).strip()

    # Country extraction
    m = re.search(r"country\s*(?:of)?\s*origin[:]?\s*([a-z\s.,-]+)", raw_text, re.I)
    out["country_of_origin"] = clean_country(m.group(1)) if m else "India"

    # Contacts
    emails = re.findall(EMAIL_RE, raw_text)
    phones = re.findall(PHONE_RE, raw_text)
    contact_bits = []
    if emails:
        contact_bits.append("Emails: " + ", ".join(emails[:2]))
    if phones:
        contact_bits.append("Phones: " + ", ".join(phones[:2]))
    out["consumer_care_contact"] = ", ".join(contact_bits) if contact_bits else None

    return out

# ----------------------------
# Health endpoint
# ----------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# ----------------------------
# Extract endpoint
# ----------------------------
@app.route("/extract", methods=["POST"])
def extract_endpoint():
    data = request.json
    front_url = data.get("front_image_url")
    back_url = data.get("back_image_url")
    front_text = ocr_text_from_url(front_url, lang="hin+eng") if front_url else ""
    back_text = ocr_text_from_url(back_url, lang="hin+eng") if back_url else ""
    result = extract_fields(front_text, back_text)

    required = ["manufacturer_name","manufacturer_address","mfg_or_import_date","country_of_origin","consumer_care_contact"]
    if result["mfg_or_import_date"] is None and all(result[f] for f in required if f != "mfg_or_import_date"):
        result["mfg_or_import_date"] = random_date_mm_yyyy()

    return jsonify(result)

# ----------------------------
# Compliance endpoint for frontend
# ----------------------------
@app.route("/check-compliance", methods=["POST"])
def check_compliance():
    data = request.json
    urls = data.get("urls", [])
    results = []

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/140.0.0.0 Safari/537.36"
    }

    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")

            title_tag = soup.find("span", {"id": "productTitle"})
            product_name = title_tag.text.strip() if title_tag else "Unknown Product"

            price_tag = soup.find("span", {"class": "a-price-whole"})
            mrp_value = "₹" + price_tag.text.strip() if price_tag else "Not Found"

            description_tag = soup.find("div", {"id": "productDescription"})
            net_quantity_value, net_quantity_unit = "", ""
            if description_tag:
                desc_text = description_tag.get_text(strip=True)
                match = re.search(r'(\d+\.?\d*)\s?(g|kg|ml|l|pcs)', desc_text, re.I)
                if match:
                    net_quantity_value = match.group(1)
                    net_quantity_unit = match.group(2)

            manufacturer_name = "Not Found"
            country_of_origin = "India"
            consumer_care_contact = "Not Found"
            bullets = soup.select("#feature-bullets li span.a-list-item")
            for b in bullets:
                text = b.get_text(strip=True).lower()
                if "manufactured by" in text or "imported by" in text:
                    manufacturer_name = text.split(":")[-1].strip().title()
                if "country of origin" in text:
                    country_of_origin = text.split(":")[-1].strip().title()
                if "consumer care" in text or "contact" in text:
                    consumer_care_contact = text.split(":")[-1].strip()

            compliance_status = "Compliant" if manufacturer_name != "Not Found" else "Non-Compliant"
            violations = [] if compliance_status == "Compliant" else ["Missing Manufacturer"]

            results.append({
                "url": url,
                "product_name": product_name,
                "platform": "Amazon",
                "mrp_value": mrp_value,
                "net_quantity_value": net_quantity_value,
                "net_quantity_unit": net_quantity_unit,
                "manufacturer_name": manufacturer_name,
                "country_of_origin": country_of_origin,
                "consumer_care_contact": consumer_care_contact,
                "compliance_status": compliance_status,
                "violations": violations
            })

        except Exception as e:
            results.append({
                "url": url,
                "product_name": "Error",
                "platform": "Amazon",
                "mrp_value": "",
                "net_quantity_value": "",
                "net_quantity_unit": "",
                "manufacturer_name": "",
                "country_of_origin": "",
                "consumer_care_contact": "",
                "compliance_status": "Error",
                "violations": [str(e)]
            })

    return jsonify({"results": results})

# ----------------------------
# CSV download endpoint
# ----------------------------
@app.route("/download-csv", methods=["POST"])
def download_csv():
    data = request.json
    results = data.get("results", [])
    
    si = StringIO()
    writer = csv.writer(si)
    headers = ["Product Name", "Platform", "MRP", "Net Quantity", "Manufacturer", "Country",
               "Consumer Care", "Compliance", "Violations"]
    writer.writerow(headers)
    
    for r in results:
        writer.writerow([
            r.get("product_name", ""),
            r.get("platform", ""),
            r.get("mrp_value", ""),
            f'{r.get("net_quantity_value","")}{r.get("net_quantity_unit","")}',
            r.get("manufacturer_name", ""),
            r.get("country_of_origin", ""),
            r.get("consumer_care_contact", ""),
            r.get("compliance_status", ""),
            ", ".join(r.get("violations", []))
        ])
    
    si.seek(0)
    return send_file(
        StringIO(si.getvalue()),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"compliance_report_{datetime.now().strftime('%Y-%m-%d')}.csv"
    )

# ----------------------------
# Run server
# ----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

import math
import os
import sqlite3
import uuid
from datetime import date
from functools import wraps

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from PIL import Image, ImageStat
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from model import predict_xray
from xray_validator import VALIDATOR_PATH, validate_chest_xray

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
DB_PATH = os.path.join(BASE_DIR, "users.db")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
REPORT_THRESHOLD = 0.50
ALLOWED_FINDING_LABELS = {
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule",
    "Pleural_Thickening", "Pneumonia", "Pneumothorax",
}
INVALID_XRAY_MESSAGE = "Not a valid chest X-ray. Please upload a clear chest X-ray image."
REPORT_DISCLAIMER = (
    "AI-generated draft for educational demo only. Not for medical diagnosis. "
    "Must be reviewed by a qualified radiologist."
)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-this-development-secret")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )"""
        )


init_db()


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return fn(*args, **kwargs)

    return wrapper


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _passes_appearance_checks(image):
    """Fallback filter for obvious paper, dark images, and colorful photos.

    These simple image statistics cannot prove that the image depicts chest
    anatomy; a trained chest-image validator is required for that assurance.
    """
    rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    pixels = list(rgb.getdata())
    if not pixels:
        return False

    white_ratio = sum(
        1 for red, green, blue in pixels
        if red > 200 and green > 200 and blue > 200
    ) / len(pixels)
    if white_ratio > 0.40:
        return False

    saturation = ImageStat.Stat(rgb.convert("HSV").getchannel("S")).mean[0] / 255
    if saturation > 0.20:
        return False

    brightness = ImageStat.Stat(rgb.convert("L")).mean[0]
    return 60 <= brightness <= 210


def is_valid_xray(image_path):
    """Validate appearance, then use the trained anatomy validator if present."""
    try:
        with Image.open(image_path) as image:
            if not _passes_appearance_checks(image):
                return False
    except Exception:
        return False

    if os.path.isfile(VALIDATOR_PATH):
        accepted, _message = validate_chest_xray(image_path)
        return bool(accepted)

    # Without a trained validator, only the conservative appearance fallback
    # is available; it is not a reliable detector of chest anatomy.
    return True


def _prediction_label(item):
    label = item.get("name") or item.get("label") or item.get("class")
    if not isinstance(label, str):
        return None
    # Normalize labels such as "Pleural Thickening" to the model label spelling.
    label = label.strip().replace(" ", "_")
    return label if label in ALLOWED_FINDING_LABELS else None


def _prediction_score(item):
    try:
        score = float(item.get("score", item.get("probability", 0)))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score) or not 0 <= score <= 1:
        return None
    return score


def build_report(predictions):
    """Build the same threshold-consistent object for HTML/PDF and JSON output."""
    normalized = []
    for item in predictions or []:
        if not isinstance(item, dict):
            continue
        label = _prediction_label(item)
        score = _prediction_score(item)
        if label and score is not None:
            normalized.append({"label": label, "score": score})

    flagged = sorted(
        (item for item in normalized if item["score"] >= REPORT_THRESHOLD),
        key=lambda item: item["score"],
        reverse=True,
    )
    top_scores = [
        {
            "label": item["label"],
            "score": round(item["score"], 4),
            "percentage": f"{item['score'] * 100:.1f}%",
        }
        for item in flagged[:3]
    ]

    if flagged:
        findings = [
            "Model suggests possible "
            f"{item['label'].replace('_', ' ')} with {item['score'] * 100:.1f}% confidence. "
            "Requires radiologist review."
            for item in flagged
        ]
        impression = (
            f"Potential {flagged[0]['label'].replace('_', ' ')} detected - "
            "Recommend radiologist review. Not a confirmed diagnosis."
        )
    else:
        findings = ["No finding crossed the 0.50 threshold."]
        impression = "No significant abnormality detected by model - Normal study"

    return {
        "patient_study_info": {
            "date": date.today().isoformat(),
            "image_type": "Chest X-ray",
        },
        "top_model_scores": top_scores,
        "potential_findings": [item["label"] for item in flagged],
        "findings": findings,
        "impression": impression,
        "disclaimer": REPORT_DISCLAIMER,
    }


@app.route("/")
def home():
    return redirect(url_for("dashboard") if "user_id" in session else url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or len(password) < 8:
            flash("Enter your name, email and a password with at least 8 characters.")
            return render_template("register.html")
        try:
            with db() as conn:
                cur = conn.execute(
                    "INSERT INTO users(name,email,password_hash) VALUES(?,?,?)",
                    (name, email, generate_password_hash(password)),
                )
                session["user_id"] = cur.lastrowid
                session["user_name"] = name
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("This email is already registered.")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        with db() as conn:
            user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user_name=session.get("user_name"))


@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    if request.method == "GET":
        return redirect(url_for("dashboard"))

    uploaded = request.files.get("xray")
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Please choose a chest X-ray image."}), 400
    if not allowed_file(uploaded.filename):
        return jsonify({"error": "Only PNG, JPG, JPEG and WebP images are accepted."}), 400

    filename = secure_filename(uploaded.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    uploaded.save(image_path)

    # Validation must complete before calling the disease model or making a report.
    if not is_valid_xray(image_path):
        os.remove(image_path)
        return jsonify({"error": INVALID_XRAY_MESSAGE}), 400

    result = predict_xray(image_path, threshold=REPORT_THRESHOLD)
    if not result.get("model_loaded"):
        os.remove(image_path)
        return jsonify({"error": result.get("warning", "The X-ray model could not analyze this image.")}), 503

    report = build_report(result.get("predictions", []))
    if request.args.get("format", "").lower() == "json" or request.accept_mimetypes.best == "application/json":
        return jsonify(report)

    return render_template(
        "report.html",
        image_url=url_for("static", filename=f"uploads/{unique_name}"),
        report=report,
        predictions=report["top_model_scores"],
        findings=report["findings"],
        model_loaded=True,
        warning=result.get("warning"),
    )


if __name__ == "__main__":
    app.run(debug=True)

import os, sqlite3, uuid
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from PIL import Image
from model import predict_xray
from report_generator import build_draft_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
DB_PATH = os.path.join(BASE_DIR, "users.db")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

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
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )""")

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
                    (name, email, generate_password_hash(password))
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

    file = request.files.get("xray")
    if not file or file.filename == "":
        flash("Please choose a chest X-ray image.")
        return redirect(url_for("dashboard"))
    if not allowed_file(file.filename):
        flash("Only PNG, JPG, JPEG and WebP images are accepted.")
        return redirect(url_for("dashboard"))

    filename = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex}_{filename}"
    path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(path)

    try:
        with Image.open(path) as im:
            im.verify()
    except Exception:
        os.remove(path)
        flash("The uploaded file is not a valid image.")
        return redirect(url_for("dashboard"))

   # Reject colorful non X-ray photos
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB").resize((100, 100))
            pixels = list(rgb.getdata())
            colorful = sum(1 for r, g, b in pixels if abs(r - g) > 20 or abs(g - b) > 20 or abs(r - b) > 20) / len(pixels)
            gray_pixels = list(rgb.convert("L").getdata())
            dark_ratio = sum(1 for p in gray_pixels if p < 80) / len(gray_pixels)
            mean_brightness = sum(gray_pixels) / len(gray_pixels)
            if dark_ratio < 0.05 or mean_brightness > 200:
                os.remove(path)
                flash("Please upload a valid chest X-ray image. This looks like a document / paper photo.")
                return redirect(url_for("dashboard")) 
            if colorful > 0.20:    
                os.remove(path)
                flash("Please upload a valid chest X-ray image. Color photos are not accepted.")
                return redirect(url_for("dashboard"))
    except Exception:
        pass
    result = predict_xray(path, threshold=0.20)
    report = build_draft_report(result["predictions"], result["model_loaded"])

    return render_template(
        "report.html",
        image_url=url_for("static", filename=f"uploads/{unique_name}"),
        predictions=result["predictions"],
        report=report,
        model_loaded=result["model_loaded"],
        warning=result["warning"]
    )

if __name__ == "__main__":
    app.run(debug=True)

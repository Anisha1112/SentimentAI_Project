from flask import Flask, request, jsonify
from flask_cors import CORS
import sqlite3
import joblib
import jwt
import datetime

app = Flask(__name__)
CORS(app)

app.config['SECRET_KEY'] = 'secret123'

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def get_db():
    return sqlite3.connect("users.db")

@app.route("/register", methods=["POST"])
def register():
    try:
        data = request.json
        db = get_db()
        db.execute(
            "INSERT INTO users (email, password) VALUES (?, ?)",
            (data["email"], data["password"])
        )
        db.commit()
        return jsonify({"message": "Registered successfully"})
    except:
        return jsonify({"message": "User already exists"}), 400

@app.route("/login", methods=["POST"])
def login():
    data = request.json
    db = get_db()
    user = db.execute(
        "SELECT * FROM users WHERE email=? AND password=?",
        (data["email"], data["password"])
    ).fetchone()

    if user:
        token = jwt.encode(
            {
                "email": data["email"],
                "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=1)
            },
            app.config['SECRET_KEY'],
            algorithm="HS256"
        )
        return jsonify({"token": token})

    return jsonify({"message": "Invalid credentials"}), 401

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    X = vectorizer.transform([data["text"]])
    result = model.predict(X)[0]
    return jsonify({"sentiment": result})

if __name__ == "__main__":
    app.run(debug=True)

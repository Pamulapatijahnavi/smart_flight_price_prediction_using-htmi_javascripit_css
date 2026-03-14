app.py
from flask import Flask, render_template, request, redirect, jsonify
import sqlite3
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Paths
DB_NAME = "flight.db"
MODEL_PATH = os.path.join(os.getcwd(), "model.pkl")

# Load ML model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Initialize database
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            flight_no TEXT,
            airline TEXT,
            source TEXT,
            destination TEXT,
            price REAL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# Home / booking form
@app.route('/')
def index():
    return render_template('index.html')


# -------------------
# PREDICT ROUTE
# -------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1️⃣ Get form data
        name = request.form['name']
        email = request.form['email']
        flight_no = request.form['flight_no']
        airline = request.form['airline']
        source = request.form['source']
        destination = request.form['destination']

        # 2️⃣ Prepare ML input
        df_input = pd.DataFrame([{
            'airline': airline,
            'source': source,
            'destination': destination
        }])

        # One-hot encode and align with model
        df_input = pd.get_dummies(df_input, drop_first=True)
        model_features = model.feature_names_in_
        for col in model_features:
            if col not in df_input.columns:
                df_input[col] = 0
        df_input = df_input[model_features]

        # 3️⃣ Predict price
        price = round(model.predict(df_input)[0], 2)

        # 4️⃣ Save booking to DB
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO bookings (name, email, flight_no, airline, source, destination, price)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (name, email, flight_no, airline, source, destination, price))
        conn.commit()
        conn.close()

        # 5️⃣ Redirect to result page to prevent duplicate insert on refresh
        return redirect(f'/result?name={name}&price={price}')

    except Exception as e:
        return f"Error: {e}"


# -------------------
# RESULT PAGE
# -------------------
@app.route('/result')
def result():
    # Get query parameters
    name = request.args.get('name')
    price = request.args.get('price')
    return render_template('result.html', name=name, price=price)


# -------------------
# DASHBOARD PAGE
# -------------------
@app.route('/dashboard')
def dashboard():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM bookings", conn)
    conn.close()

    bookings = df.to_dict(orient='records')
    total_bookings = len(df)
    total_revenue = round(df['price'].sum(), 2)
    bookings_per_airline = df['airline'].value_counts().to_dict()
    bookings_per_destination = df['destination'].value_counts().to_dict()

    return render_template('dashboard.html',
                           bookings=bookings,
                           total_bookings=total_bookings,
                           total_revenue=total_revenue,
                           bookings_per_airline=bookings_per_airline,
                           bookings_per_destination=bookings_per_destination)


# -------------------
# DASHBOARD DATA FOR REAL-TIME UPDATES (AJAX)
# -------------------
@app.route('/dashboard_data')
def dashboard_data():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM bookings", conn)
    conn.close()

    total_bookings = len(df)
    total_revenue = round(df['price'].sum(), 2)
    bookings_per_airline = df['airline'].value_counts().to_dict()
    bookings_per_destination = df['destination'].value_counts().to_dict()
    all_bookings = df.to_dict(orient='records')

    return jsonify({
        'total_bookings': total_bookings,
        'total_revenue': total_revenue,
        'bookings_per_airline': bookings_per_airline,
        'bookings_per_destination': bookings_per_destination,
        'all_bookings': all_bookings
    })


if __name__ == '__main__':
    app.run(debug=True)
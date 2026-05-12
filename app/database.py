import sqlite3

DB_PATH = "transactions.db"

def get_db():

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    return conn

def init_db():

    conn = get_db()

    # transactions table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            scored_at TEXT DEFAULT (datetime('now')),

            amount REAL NOT NULL,

            risk_score REAL NOT NULL,

            is_fraud INTEGER NOT NULL,

            risk_level TEXT NOT NULL,

            input_json TEXT NOT NULL
        )
    """)

    # users table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            username TEXT UNIQUE NOT NULL,

            email TEXT UNIQUE NOT NULL,

            hashed_password TEXT NOT NULL,

            role TEXT DEFAULT 'analyst'
        )
    """)

    conn.commit()

    conn.close()
import sqlite3
import os
import sys
from werkzeug.security import generate_password_hash

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import Config

def init_database():
    """
    Initializes SQLite database using schema.sql and creates default development admin account.
    """
    print(f"Initializing database at: {Config.DATABASE_PATH}")
    os.makedirs(os.path.dirname(Config.DATABASE_PATH), exist_ok=True)

    conn = sqlite3.connect(Config.DATABASE_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    cursor = conn.cursor()

    # Read and execute schema
    with open(Config.SCHEMA_PATH, 'r') as f:
        schema_sql = f.read()
    cursor.executescript(schema_sql)

    # Insert default development admin account
    # Credentials for local testing: Username = admin, Password = admin123
    admin_password_hash = generate_password_hash("admin123")
    cursor.execute("""
        INSERT INTO users (username, password_hash, role)
        VALUES (?, ?, ?)
    """, ("admin", admin_password_hash, "admin"))

    conn.commit()
    conn.close()
    print("[OK] Database initialized successfully with default admin account.")
    print("     Admin Credentials -> Username: admin | Password: admin123")

if __name__ == "__main__":
    init_database()

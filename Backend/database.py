import sqlite3
import os

# Show where DB is created
print("📁 Current Path:", os.getcwd())

# Create database
conn = sqlite3.connect("database.db")
cursor = conn.cursor()

# Create table
cursor.execute("""
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    resume_text TEXT,
    predicted_role TEXT
)
""")

conn.commit()

# Check tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()

print("📊 Tables in DB:", tables)

conn.close()

print("✅ Database & Table Created Successfully")
import sqlite3
import os

# ==============================
# 1. CREATE DATABASE + TABLE
# ==============================

def create_database():
    print("📁 Database Path:", os.getcwd())

    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        resume_text TEXT,
        predicted_role TEXT
    )
    """)

    conn.commit()

    # Show tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    print("📊 Tables:", tables)

    conn.close()
    print("✅ Database & Table Created Successfully")


# ==============================
# 2. INSERT DATA (USED IN FLASK)
# ==============================

def insert_data(name, text, role):
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO users (name, resume_text, predicted_role) VALUES (?, ?, ?)",
        (name, text, role)
    )

    conn.commit()
    conn.close()

    print(f"✅ Data Inserted: {name} → {role}")


# ==============================
# 3. SHOW DATA (CHECK DATABASE)
# ==============================

def show_data():
    conn = sqlite3.connect("database.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users")
    rows = cursor.fetchall()

    print("\n📊 STORED DATA:\n")

    if len(rows) == 0:
        print("⚠️ No data found in database")
    else:
        for row in rows:
            print(row)

    conn.close()


# ==============================
# MAIN (RUN ONLY WHEN FILE RUN DIRECTLY)
# ==============================

if __name__ == "__main__":
    
    # Step 1: Create DB & Table
    create_database()

    # Step 2: Show Data
    show_data()

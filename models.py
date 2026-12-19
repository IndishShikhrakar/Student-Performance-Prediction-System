import sqlite3
import os
from werkzeug.security import generate_password_hash, check_password_hash
from config import Config

def get_db():
    """Returns a SQLite connection with foreign keys enabled and row factory configured."""
    conn = sqlite3.connect(Config.DATABASE_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn

# --- USER FUNCTIONS ---

def get_user_by_username(username):
    """Retrieves user by username using parameterized query."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()
    return user

def get_user_by_id(user_id):
    """Retrieves user by ID using parameterized query."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    user = cursor.fetchone()
    conn.close()
    return user

# --- STUDENT MANAGEMENT ---

def create_student_account(username, password, student_name, roll_number, semester, course):
    """
    Creates a new user with 'student' role and associated student record.
    Passwords are securely hashed before storage.
    """
    conn = get_db()
    cursor = conn.cursor()
    try:
        # Secure password hashing
        password_hash = generate_password_hash(password)
        
        # 1. Insert User
        cursor.execute("""
            INSERT INTO users (username, password_hash, role)
            VALUES (?, ?, 'student')
        """, (username, password_hash))
        user_id = cursor.lastrowid

        # 2. Insert Student
        cursor.execute("""
            INSERT INTO students (user_id, student_name, roll_number, semester, course)
            VALUES (?, ?, ?, ?, ?)
        """, (user_id, student_name, roll_number, semester, course))
        student_id = cursor.lastrowid

        conn.commit()
        conn.close()
        return student_id, None
    except sqlite3.IntegrityError as e:
        conn.close()
        return None, str(e)

def get_all_students():
    """Retrieves all students with their latest performance and prediction details."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.id AS student_id, s.user_id, s.student_name, s.roll_number, s.semester, s.course,
               u.username,
               p.id AS performance_id, p.attendance, p.previous_exam, p.assignment,
               p.study_hours, p.internal_assessment, p.participation, p.previous_gpa,
               pr.prediction, pr.prediction_score, pr.recommendation
        FROM students s
        JOIN users u ON s.user_id = u.id
        LEFT JOIN performance p ON p.student_id = s.id
        LEFT JOIN predictions pr ON pr.performance_id = p.id
        ORDER BY s.id DESC
    """)
    students = cursor.fetchall()
    conn.close()
    return students

def get_student_by_id(student_id):
    """Retrieves single student details by student_id."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.id AS student_id, s.user_id, s.student_name, s.roll_number, s.semester, s.course,
               u.username,
               p.id AS performance_id, p.attendance, p.previous_exam, p.assignment,
               p.study_hours, p.internal_assessment, p.participation, p.previous_gpa,
               pr.prediction, pr.prediction_score, pr.recommendation
        FROM students s
        JOIN users u ON s.user_id = u.id
        LEFT JOIN performance p ON p.student_id = s.id
        LEFT JOIN predictions pr ON pr.performance_id = p.id
        WHERE s.id = ?
    """, (student_id,))
    student = cursor.fetchone()
    conn.close()
    return student

def get_student_by_user_id(user_id):
    """Retrieves student record linked to a user_id."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT s.id AS student_id, s.user_id, s.student_name, s.roll_number, s.semester, s.course,
               u.username,
               p.id AS performance_id, p.attendance, p.previous_exam, p.assignment,
               p.study_hours, p.internal_assessment, p.participation, p.previous_gpa,
               pr.prediction, pr.prediction_score, pr.recommendation
        FROM students s
        JOIN users u ON s.user_id = u.id
        LEFT JOIN performance p ON p.student_id = s.id
        LEFT JOIN predictions pr ON pr.performance_id = p.id
        WHERE s.user_id = ?
    """, (user_id,))
    student = cursor.fetchone()
    conn.close()
    return student

# --- PERFORMANCE RECORDING ---

def insert_performance(student_id, attendance, prev_exam, assignment, study_hrs, int_ass, participation, gpa):
    """Inserts academic performance metrics with range validation enforced by SQLite CHECK constraints."""
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO performance (
                student_id, attendance, previous_exam, assignment,
                study_hours, internal_assessment, participation, previous_gpa
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (student_id, attendance, prev_exam, assignment, study_hrs, int_ass, participation, gpa))
        performance_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return performance_id, None
    except sqlite3.Error as e:
        conn.close()
        return None, str(e)

# --- PREDICTION RECORDING ---

def insert_prediction(student_id, performance_id, prediction, prediction_score=None, recommendation=None):
    """Inserts ML prediction record linked to performance record."""
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO predictions (
                student_id, performance_id, prediction, prediction_score, recommendation
            ) VALUES (?, ?, ?, ?, ?)
        """, (student_id, performance_id, prediction, prediction_score, recommendation))
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return prediction_id, None
    except sqlite3.Error as e:
        conn.close()
        return None, str(e)

# --- DELETE STUDENT (TEST CASCADE) ---

def update_student_details(student_id, student_name, roll_number, semester, course):
    """Updates student profile information using parameterized query."""
    conn = get_db()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            UPDATE students
            SET student_name = ?, roll_number = ?, semester = ?, course = ?
            WHERE id = ?
        """, (student_name, roll_number, semester, course, student_id))
        
        # Sync username if student record updated
        cursor.execute("SELECT user_id FROM students WHERE id = ?", (student_id,))
        row = cursor.fetchone()
        if row:
            cursor.execute("UPDATE users SET username = ? WHERE id = ?", (roll_number.lower(), row['user_id']))

        conn.commit()
        conn.close()
        return True, None
    except sqlite3.IntegrityError as e:
        conn.close()
        return False, str(e)

def delete_student(student_id):
    """Deletes student record (triggers cascade delete on performance and predictions)."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT user_id FROM students WHERE id = ?", (student_id,))
    student = cursor.fetchone()
    if student:
        cursor.execute("DELETE FROM users WHERE id = ?", (student['user_id'],))
        conn.commit()
    conn.close()
    return True

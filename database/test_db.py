import os
import sys
import sqlite3
from werkzeug.security import check_password_hash

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import Config
from database.init_db import init_database
import models

def run_tests():
    print("==================================================")
    print("  RUNNING PHASE 2 DATABASE INTEGRITY TEST SUITE   ")
    print("==================================================")

    # Step 1: Test Database Initialization & Table Creation
    print("\n[Test 1] Initializing Database & Verifying Tables...")
    init_database()

    conn = models.get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row['name'] for row in cursor.fetchall()]
    conn.close()

    expected_tables = ['users', 'students', 'performance', 'predictions']
    for table in expected_tables:
        assert table in tables, f"Error: Table {table} is missing!"
        print(f"  [OK] Table '{table}' verified.")

    # Step 2: Verify Default Admin Account & Password Hashing
    print("\n[Test 2] Verifying Admin Account & Password Hashing...")
    admin_user = models.get_user_by_username('admin')
    assert admin_user is not None, "Error: Admin account not found!"
    assert admin_user['role'] == 'admin', "Error: Admin role mismatch!"
    assert admin_user['password_hash'] != 'admin123', "Error: Password stored in plaintext!"
    assert check_password_hash(admin_user['password_hash'], 'admin123'), "Error: Password hash check failed!"
    print("  [OK] Admin account verified (Password is securely hashed, zero plaintext).")

    # Step 3: Test Student Account Creation & Retrieval (Parameterized Query)
    print("\n[Test 3] Testing Student Account Creation & Retrieval...")
    student_id, err = models.create_student_account(
        username="john_doe",
        password="studentpassword123",
        student_name="John Doe",
        roll_number="STU101",
        semester="Semester 5",
        course="B.Tech Computer Science"
    )
    assert err is None, f"Error creating student: {err}"
    assert student_id is not None, "Error: Student ID returned None!"

    student_data = models.get_student_by_id(student_id)
    assert student_data is not None, "Error: Failed to retrieve inserted student!"
    assert student_data['student_name'] == "John Doe"
    assert student_data['roll_number'] == "STU101"
    print(f"  [OK] Sample student created and retrieved (ID: {student_id}, Name: {student_data['student_name']}).")

    # Step 4: Test Inserting Performance Record (Sensible Range Constraints)
    print("\n[Test 4] Testing Academic Performance Insertion & CHECK Constraints...")
    perf_id, perf_err = models.insert_performance(
        student_id=student_id,
        attendance=88.5,
        prev_exam=79.0,
        assignment=85.0,
        study_hrs=6.5,
        int_ass=24.0,
        participation=82.0,
        gpa=3.5
    )
    assert perf_err is None, f"Error inserting performance: {perf_err}"
    print(f"  [OK] Performance record inserted successfully (Performance ID: {perf_id}).")

    # Test Invalid Attendance (> 100) -> Should fail CHECK constraint
    _, invalid_err = models.insert_performance(
        student_id=student_id,
        attendance=150.0, # Invalid!
        prev_exam=79.0,
        assignment=85.0,
        study_hrs=6.5,
        int_ass=24.0,
        participation=82.0,
        gpa=3.5
    )
    assert invalid_err is not None, "Error: Invalid attendance (>100) was allowed!"
    print("  [OK] CHECK constraint properly rejected invalid attendance (>100).")

    # Test Invalid GPA (> 4.0) -> Should fail CHECK constraint
    _, invalid_gpa_err = models.insert_performance(
        student_id=student_id,
        attendance=88.5,
        prev_exam=79.0,
        assignment=85.0,
        study_hrs=6.5,
        int_ass=24.0,
        participation=82.0,
        gpa=5.5 # Invalid!
    )
    assert invalid_gpa_err is not None, "Error: Invalid GPA (>4.0) was allowed!"
    print("  [OK] CHECK constraint properly rejected invalid GPA (>4.0).")

    # Step 5: Test Inserting Prediction Record
    print("\n[Test 5] Testing Predictions Record Insertion...")
    pred_id, pred_err = models.insert_prediction(
        student_id=student_id,
        performance_id=perf_id,
        prediction="Good",
        prediction_score=92.4,
        recommendation="Maintain current consistent study routines."
    )
    assert pred_err is None, f"Error inserting prediction: {pred_err}"
    print(f"  [OK] Prediction record inserted successfully (Prediction ID: {pred_id}).")

    # Step 6: Test Foreign Key Cascade Deletion
    print("\n[Test 6] Testing Foreign Key Cascade Delete...")
    # Deleting student user should cascade delete student, performance, and predictions records
    models.delete_student(student_id)

    student_check = models.get_student_by_id(student_id)
    assert student_check is None, "Error: Student record still exists after deletion!"

    conn = models.get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM performance WHERE id = ?", (perf_id,))
    perf_check = cursor.fetchone()
    assert perf_check is None, "Error: Performance record was not cascade deleted!"

    cursor.execute("SELECT * FROM predictions WHERE id = ?", (pred_id,))
    pred_check = cursor.fetchone()
    assert pred_check is None, "Error: Prediction record was not cascade deleted!"
    conn.close()
    print("  [OK] Foreign key cascade delete verified (User -> Student -> Performance -> Predictions).")

    print("\n==================================================")
    print("   ALL PHASE 2 DATABASE INTEGRITY TESTS PASSED!   ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()

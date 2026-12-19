-- Database Schema for Student Performance Prediction System
PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS predictions;
DROP TABLE IF EXISTS performance;
DROP TABLE IF EXISTS students;
DROP TABLE IF EXISTS users;

-- 1. Users Table
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('admin', 'student')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Students Table
CREATE TABLE students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER UNIQUE NOT NULL,
    student_name TEXT NOT NULL,
    roll_number TEXT UNIQUE NOT NULL,
    semester TEXT NOT NULL,
    course TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- 3. Performance Table
CREATE TABLE performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    attendance REAL NOT NULL CHECK(attendance BETWEEN 0.0 AND 100.0),
    previous_exam REAL NOT NULL CHECK(previous_exam BETWEEN 0.0 AND 100.0),
    assignment REAL NOT NULL CHECK(assignment BETWEEN 0.0 AND 100.0),
    study_hours REAL NOT NULL CHECK(study_hours BETWEEN 0.0 AND 24.0),
    internal_assessment REAL NOT NULL CHECK(internal_assessment BETWEEN 0.0 AND 30.0),
    participation REAL NOT NULL CHECK(participation BETWEEN 0.0 AND 100.0),
    previous_gpa REAL NOT NULL CHECK(previous_gpa BETWEEN 0.0 AND 4.0),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
);

-- 4. Predictions Table
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    performance_id INTEGER UNIQUE NOT NULL,
    prediction TEXT NOT NULL CHECK(prediction IN ('Good', 'Average', 'Poor', 'Pending')),
    prediction_score REAL,
    recommendation TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
    FOREIGN KEY (performance_id) REFERENCES performance(id) ON DELETE CASCADE
);

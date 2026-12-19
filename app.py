import os
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import check_password_hash

from config import Config
import models
from model.predict import predict_student_performance
from model.evaluation import get_dashboard_evaluation_metrics
from stats import get_full_statistical_analysis

app = Flask(__name__)
app.config.from_object(Config)
app.jinja_env.globals.update(zip=zip)

# --- SECURITY & AUTHENTICATION HELPERS ---

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or session.get('role') != 'admin':
            flash('Unauthorized access! Admin privileges required.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def student_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or session.get('role') != 'student':
            flash('Unauthorized access! Student account required.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def generate_recommendation(predicted_category):
    """Generates simple, actionable academic recommendations based on ML prediction."""
    if predicted_category == 'Good':
        return "Outstanding academic standing! Maintain your consistent study routines and active class participation to excel in upcoming examinations."
    elif predicted_category == 'Average':
        return "Moderate performance. Consider increasing your weekly study hours to 7-8 hours and target higher internal assessment marks to reach 'Good' status."
    elif predicted_category == 'Poor':
        return "Urgent focus required. We recommend attending extra revision tutorials, boosting attendance, and consulting subject instructors."
    return "Complete performance data to receive AI recommendations."

# --- AUTHENTICATION ROUTES ---

@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    if session.get('role') == 'admin':
        return redirect(url_for('admin_dashboard'))
    return redirect(url_for('student_dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username or not password:
            flash('Username and password are required.', 'danger')
            return render_template('login.html')

        user = models.get_user_by_username(username)
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']

            flash(f"Welcome back, {user['username']}!", 'success')
            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('student_dashboard'))
        else:
            flash('Invalid username or password. Please try again.', 'danger')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('login'))

# --- ADMIN ROUTES ---

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    students = models.get_all_students()
    total_students = len(students)
    good_count = sum(1 for s in students if s['prediction'] == 'Good')
    avg_count = sum(1 for s in students if s['prediction'] == 'Average')
    poor_count = sum(1 for s in students if s['prediction'] == 'Poor')

    return render_template(
        'admin/dashboard.html',
        students=students,
        total_students=total_students,
        good_count=good_count,
        avg_count=avg_count,
        poor_count=poor_count
    )

@app.route('/admin/students')
@admin_required
def manage_students():
    students = models.get_all_students()
    return render_template('admin/students.html', students=students)

@app.route('/admin/students/add', methods=['GET', 'POST'])
@admin_required
def add_student():
    if request.method == 'POST':
        student_name = request.form.get('student_name', '').strip()
        roll_number = request.form.get('roll_number', '').strip()
        semester = request.form.get('semester', '').strip()
        course = request.form.get('course', '').strip()
        password = request.form.get('password', '').strip() or "student123"

        if not student_name or not roll_number or not semester or not course:
            flash('All student profile fields are required.', 'danger')
            return render_template('admin/add_student.html')

        username = roll_number.lower()
        student_id, err = models.create_student_account(
            username=username,
            password=password,
            student_name=student_name,
            roll_number=roll_number,
            semester=semester,
            course=course
        )

        if err:
            flash(f"Error adding student: {err}", 'danger')
            return render_template('admin/add_student.html')

        flash(f"Student '{student_name}' (Roll No: {roll_number}) added successfully!", 'success')
        return redirect(url_for('manage_students'))

    return render_template('admin/add_student.html')

@app.route('/admin/students/edit/<int:student_id>', methods=['GET', 'POST'])
@admin_required
def edit_student(student_id):
    student = models.get_student_by_id(student_id)
    if not student:
        flash('Student record not found.', 'danger')
        return redirect(url_for('manage_students'))

    if request.method == 'POST':
        student_name = request.form.get('student_name', '').strip()
        roll_number = request.form.get('roll_number', '').strip()
        semester = request.form.get('semester', '').strip()
        course = request.form.get('course', '').strip()

        if not student_name or not roll_number or not semester or not course:
            flash('All student profile fields are required.', 'danger')
            return render_template('admin/edit_student.html', student=student)

        success, err = models.update_student_details(
            student_id=student_id,
            student_name=student_name,
            roll_number=roll_number,
            semester=semester,
            course=course
        )

        if err:
            flash(f"Error updating student: {err}", 'danger')
            return render_template('admin/edit_student.html', student=student)

        flash(f"Student '{student_name}' profile updated successfully!", 'success')
        return redirect(url_for('manage_students'))

    return render_template('admin/edit_student.html', student=student)

@app.route('/admin/students/delete/<int:student_id>', methods=['POST'])
@admin_required
def delete_student_route(student_id):
    student = models.get_student_by_id(student_id)
    if student:
        models.delete_student(student_id)
        flash(f"Student '{student['student_name']}' deleted successfully.", 'info')
    else:
        flash('Student not found.', 'danger')
    return redirect(url_for('manage_students'))

@app.route('/admin/students/performance/<int:student_id>', methods=['GET', 'POST'])
@admin_required
def enter_performance(student_id):
    student = models.get_student_by_id(student_id)
    if not student:
        flash('Student record not found.', 'danger')
        return redirect(url_for('manage_students'))

    if request.method == 'POST':
        try:
            attendance = float(request.form.get('attendance', 0.0))
            previous_exam = float(request.form.get('previous_exam', 0.0))
            assignment = float(request.form.get('assignment', 0.0))
            study_hours = float(request.form.get('study_hours', 0.0))
            internal_assessment = float(request.form.get('internal_assessment', 0.0))
            participation = float(request.form.get('participation', 0.0))
            previous_gpa = float(request.form.get('previous_gpa', 0.0))

            # Input validation ranges
            if not (0.0 <= attendance <= 100.0):
                raise ValueError("Attendance must be between 0 and 100%.")
            if not (0.0 <= previous_exam <= 100.0):
                raise ValueError("Previous Exam marks must be between 0 and 100.")
            if not (0.0 <= assignment <= 100.0):
                raise ValueError("Assignment marks must be between 0 and 100.")
            if not (0.0 <= study_hours <= 24.0):
                raise ValueError("Study hours must be between 0 and 24 hours/day.")
            if not (0.0 <= internal_assessment <= 30.0):
                raise ValueError("Internal Assessment must be between 0 and 30.")
            if not (0.0 <= participation <= 100.0):
                raise ValueError("Participation score must be between 0 and 100.")
            if not (0.0 <= previous_gpa <= 4.0):
                raise ValueError("Previous GPA must be between 0.0 and 4.0.")

            # 1. Insert Performance Record
            perf_id, perf_err = models.insert_performance(
                student_id, attendance, previous_exam, assignment,
                study_hours, internal_assessment, participation, previous_gpa
            )

            if perf_err:
                flash(f"Database error inserting performance: {perf_err}", 'danger')
                return render_template('admin/performance.html', student=student)

            # 2. Trigger ML Prediction (Sends 7 features in exact order)
            pred_result = predict_student_performance(
                attendance=attendance,
                previous_exam=previous_exam,
                assignment=assignment,
                study_hours=study_hours,
                internal_assessment=internal_assessment,
                participation=participation,
                previous_gpa=previous_gpa
            )

            predicted_category = pred_result['predicted_class']
            confidence = pred_result['confidence_score']
            recommendation = generate_recommendation(predicted_category)

            # 3. Store Prediction in Database
            models.insert_prediction(
                student_id=student_id,
                performance_id=perf_id,
                prediction=predicted_category,
                prediction_score=confidence,
                recommendation=recommendation
            )

            # Re-fetch student record with updated performance & prediction
            updated_student = models.get_student_by_id(student_id)

            flash(f"ML Prediction generated successfully: {predicted_category} ({confidence}% confidence)", 'success')
            return render_template(
                'admin/prediction_result.html',
                student=updated_student,
                pred_result=pred_result,
                recommendation=recommendation
            )

        except ValueError as ve:
            flash(f"Validation Error: {str(ve)}", 'danger')

    return render_template('admin/performance.html', student=student)

@app.route('/admin/analytics')
@admin_required
def analytics():
    analysis = get_full_statistical_analysis(source='dataset')
    eval_metrics = get_dashboard_evaluation_metrics()
    return render_template('admin/analytics.html', analysis=analysis, eval_metrics=eval_metrics)

@app.route('/admin/model-evaluation')
@admin_required
def model_evaluation():
    eval_metrics = get_dashboard_evaluation_metrics()
    return render_template('admin/model_eval.html', eval_metrics=eval_metrics)

# --- STUDENT ROUTES ---

@app.route('/student/dashboard')
@student_required
def student_dashboard():
    user_id = session.get('user_id')
    student = models.get_student_by_user_id(user_id)
    
    if not student:
        flash('Student profile record not found.', 'danger')
        return redirect(url_for('logout'))

    # Security verification: Ensure student can ONLY view their own records
    if student['user_id'] != user_id:
        flash('Unauthorized record access prevented.', 'danger')
        return redirect(url_for('logout'))

    return render_template('student/dashboard.html', student=student)

# --- ERROR HANDLERS ---

@app.errorhandler(404)
def page_not_found(e):
    flash('The requested page was not found.', 'warning')
    return redirect(url_for('index'))

@app.errorhandler(500)
def internal_server_error(e):
    flash('An internal server error occurred. Please try again.', 'danger')
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)

import os
import sys
import unittest
from werkzeug.security import check_password_hash

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from app import app
import models
from database.init_db import init_database
from model.predict import predict_student_performance
from model.evaluation import get_dashboard_evaluation_metrics
from stats import get_full_statistical_analysis

class ComprehensiveSystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_database()
        cls.client = app.test_client()

    def setUp(self):
        self.client.get('/logout')

    def login_admin(self):
        return self.client.post('/login', data={'username': 'admin', 'password': 'admin123'}, follow_redirects=True)

    # =========================================================================
    # 1. AUTHENTICATION TESTS
    # =========================================================================
    def test_01_valid_admin_login(self):
        resp = self.login_admin()
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'Teacher / Admin Dashboard', resp.data)

    def test_02_invalid_login(self):
        resp = self.client.post('/login', data={'username': 'admin', 'password': 'wrongpassword'}, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'Invalid username or password', resp.data)

    def test_03_logout(self):
        self.login_admin()
        resp = self.client.get('/logout', follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'logged out successfully', resp.data)

    def test_04_unauthorized_page_access(self):
        resp = self.client.get('/admin/dashboard', follow_redirects=True)
        self.assertTrue(b'Unauthorized access' in resp.data or b'Login' in resp.data or b'Welcome Back' in resp.data)

    # =========================================================================
    # 2. STUDENT MANAGEMENT TESTS
    # =========================================================================
    def test_05_add_student_valid(self):
        self.login_admin()
        resp = self.client.post('/admin/students/add', data={
            'student_name': 'Test Alpha',
            'roll_number': 'STU901',
            'course': 'Computer Science',
            'semester': 'Semester 5',
            'password': 'student123'
        }, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'STU901', resp.data)

    def test_06_add_student_missing_input(self):
        self.login_admin()
        resp = self.client.post('/admin/students/add', data={
            'student_name': '',
            'roll_number': 'STU902',
            'course': 'Computer Science',
            'semester': 'Semester 5'
        }, follow_redirects=True)
        self.assertIn(b'All student profile fields are required', resp.data)

    def test_07_edit_student(self):
        self.login_admin()
        students = models.get_all_students()
        student = next(s for s in students if s['roll_number'] == 'STU901')
        sid = student['student_id']

        resp = self.client.post(f'/admin/students/edit/{sid}', data={
            'student_name': 'Test Alpha Updated',
            'roll_number': 'STU901',
            'course': 'CS Honours',
            'semester': 'Semester 6'
        }, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'Test Alpha Updated', resp.data)

    def test_08_delete_student(self):
        self.login_admin()
        sid, _ = models.create_student_account('to_delete', 'pass123', 'To Delete', 'STU999', 'Sem 1', 'CS')
        resp = self.client.post(f'/admin/students/delete/{sid}', follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'deleted successfully', resp.data)

    # =========================================================================
    # 3. PERFORMANCE INPUT & VALIDATION TESTS
    # =========================================================================
    def test_09_valid_performance_input(self):
        self.login_admin()
        students = models.get_all_students()
        sid = students[0]['student_id']

        resp = self.client.post(f'/admin/students/performance/{sid}', data={
            'attendance': '85.0',
            'previous_exam': '80.0',
            'assignment': '85.0',
            'study_hours': '6.0',
            'internal_assessment': '24.0',
            'participation': '80.0',
            'previous_gpa': '3.4'
        }, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b'Prediction Result Details', resp.data)

    def test_10_invalid_attendance_above_100(self):
        self.login_admin()
        students = models.get_all_students()
        sid = students[0]['student_id']

        resp = self.client.post(f'/admin/students/performance/{sid}', data={
            'attendance': '150.0', # Invalid
            'previous_exam': '80.0',
            'assignment': '85.0',
            'study_hours': '6.0',
            'internal_assessment': '24.0',
            'participation': '80.0',
            'previous_gpa': '3.4'
        }, follow_redirects=True)
        self.assertIn(b'Validation Error', resp.data)

    def test_11_negative_marks(self):
        self.login_admin()
        students = models.get_all_students()
        sid = students[0]['student_id']

        resp = self.client.post(f'/admin/students/performance/{sid}', data={
            'attendance': '85.0',
            'previous_exam': '-10.0', # Invalid
            'assignment': '85.0',
            'study_hours': '6.0',
            'internal_assessment': '24.0',
            'participation': '80.0',
            'previous_gpa': '3.4'
        }, follow_redirects=True)
        self.assertIn(b'Validation Error', resp.data)

    def test_12_invalid_gpa(self):
        self.login_admin()
        students = models.get_all_students()
        sid = students[0]['student_id']

        resp = self.client.post(f'/admin/students/performance/{sid}', data={
            'attendance': '85.0',
            'previous_exam': '80.0',
            'assignment': '85.0',
            'study_hours': '6.0',
            'internal_assessment': '24.0',
            'participation': '80.0',
            'previous_gpa': '4.8' # Invalid > 4.0
        }, follow_redirects=True)
        self.assertIn(b'Validation Error', resp.data)

    def test_13_invalid_study_hours(self):
        self.login_admin()
        students = models.get_all_students()
        sid = students[0]['student_id']

        resp = self.client.post(f'/admin/students/performance/{sid}', data={
            'attendance': '85.0',
            'previous_exam': '80.0',
            'assignment': '85.0',
            'study_hours': '30.0', # Invalid > 24
            'internal_assessment': '24.0',
            'participation': '80.0',
            'previous_gpa': '3.2'
        }, follow_redirects=True)
        self.assertIn(b'Validation Error', resp.data)

    # =========================================================================
    # 4. ML PREDICTION TESTS
    # =========================================================================
    def test_14_prediction_high_performer(self):
        res = predict_student_performance(95.0, 92.0, 94.0, 9.0, 28.5, 95.0, 3.9)
        self.assertEqual(res['predicted_class'], 'Good')
        self.assertGreater(res['confidence_score'], 50.0)

    def test_15_prediction_average_performer(self):
        res = predict_student_performance(75.0, 65.0, 70.0, 5.0, 20.0, 70.0, 2.9)
        self.assertEqual(res['predicted_class'], 'Average')

    def test_16_prediction_low_performer(self):
        res = predict_student_performance(45.0, 35.0, 40.0, 2.0, 10.0, 40.0, 1.8)
        self.assertEqual(res['predicted_class'], 'Poor')

    # =========================================================================
    # 5. ANALYTICS & MODEL EVALUATION TESTS
    # =========================================================================
    def test_17_analytics_and_statistics(self):
        analysis = get_full_statistical_analysis(source='dataset')
        dist = analysis['class_distribution']
        self.assertEqual(dist['total_students'], 500)
        self.assertIn('Good', dist['distribution'])
        self.assertIn('Average', dist['distribution'])
        self.assertIn('Poor', dist['distribution'])
        
        stats = analysis['descriptive_statistics']
        self.assertIn('attendance', stats)
        self.assertEqual(stats['attendance']['count'], 500)
        self.assertGreater(stats['attendance']['mean'], 0.0)

    def test_18_model_evaluation_metrics(self):
        eval_metrics = get_dashboard_evaluation_metrics()
        self.assertEqual(eval_metrics['test_set_size'], 100)
        overall = eval_metrics['overall_metrics']
        self.assertGreaterEqual(overall['accuracy'], 0.70)
        self.assertGreater(overall['macro_precision'], 0.50)
        self.assertGreater(overall['macro_recall'], 0.50)
        self.assertGreater(overall['macro_f1_score'], 0.50)

        # Confusion matrix
        cm = eval_metrics['confusion_matrix']['matrix']
        self.assertEqual(len(cm), 3)
        self.assertEqual(sum(sum(row) for row in cm), 100)

    # =========================================================================
    # 6. SECURITY TESTS
    # =========================================================================
    def test_19_security_student_cannot_access_admin_route(self):
        self.client.get('/logout')
        sid, _ = models.create_student_account('stu_sec', 'pass123', 'Sec Student', 'STU777', 'Sem 5', 'CS')
        self.client.post('/login', data={'username': 'stu_sec', 'password': 'pass123'}, follow_redirects=True)
        
        resp = self.client.get('/admin/dashboard', follow_redirects=True)
        self.assertIn(b'Unauthorized access', resp.data)

    def test_20_security_password_storage_zero_plaintext(self):
        user = models.get_user_by_username('admin')
        self.assertNotEqual(user['password_hash'], 'admin123')
        self.assertTrue(check_password_hash(user['password_hash'], 'admin123'))

if __name__ == '__main__':
    unittest.main(verbosity=2)

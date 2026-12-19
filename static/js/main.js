// Client-side Interactivity & Form Validation for Student Performance Prediction System

document.addEventListener('DOMContentLoaded', function () {
    // 1. Enable Bootstrap tooltips if present
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // 2. Performance Input Form Bounds Feedback
    const perfForm = document.querySelector('form[action*="performance"]');
    if (perfForm) {
        perfForm.addEventListener('submit', function (e) {
            const att = parseFloat(document.getElementById('attendance')?.value || 0);
            const gpa = parseFloat(document.getElementById('previous_gpa')?.value || 0);

            if (att < 0 || att > 100) {
                alert('Attendance must be between 0 and 100%.');
                e.preventDefault();
                return false;
            }

            if (gpa < 0.0 || gpa > 4.0) {
                alert('GPA must be between 0.0 and 4.0.');
                e.preventDefault();
                return false;
            }
        });
    }
});

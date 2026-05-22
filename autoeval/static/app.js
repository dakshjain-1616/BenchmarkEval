/* autoEval Frontend JavaScript */

// Auto-refresh for run status
function initRunStatus(runId) {
    const checkStatus = async () => {
        try {
            const response = await fetch(`/api/runs/${runId}/status`);
            const data = await response.json();

            if (data.status === 'completed' || data.status === 'failed') {
                location.reload();
            }
        } catch (e) {
            console.error('Failed to check status:', e);
        }
    };

    // Check every 5 seconds
    setInterval(checkStatus, 5000);
}

// HTMX error handling
document.body.addEventListener('htmx:error', function(evt) {
    console.error('HTMX Error:', evt.detail);
    alert('An error occurred. Please try again.');
});

// Form validation
document.addEventListener('DOMContentLoaded', function() {
    // Validate new run form
    const runForm = document.querySelector('form[action="/runs"]');
    if (runForm) {
        runForm.addEventListener('submit', function(e) {
            const tasks = runForm.querySelectorAll('input[name="task_ids"]:checked');
            const models = runForm.querySelectorAll('input[name="model_ids"]:checked');

            if (tasks.length === 0) {
                e.preventDefault();
                alert('Please select at least one task.');
                return;
            }

            if (models.length === 0) {
                e.preventDefault();
                alert('Please select at least one model.');
                return;
            }
        });
    }
});

// Utility functions
function formatNumber(num, decimals = 2) {
    return Number(num).toFixed(decimals);
}

function formatPercent(num) {
    return (num * 100).toFixed(1) + '%';
}

function formatLatency(ms) {
    if (ms < 1000) return Math.round(ms) + 'ms';
    return (ms / 1000).toFixed(1) + 's';
}

function formatCost(usd) {
    if (usd < 0.01) return '$' + (usd * 1000).toFixed(2) + '¢';
    return '$' + usd.toFixed(4);
}

// Export for use in other scripts
window.autoEval = {
    initRunStatus,
    formatNumber,
    formatPercent,
    formatLatency,
    formatCost,
};

// frontend/static/js/app.js

// ============================================
// PREDICTION FORM - FIXED
// ============================================
document.addEventListener('DOMContentLoaded', function() {
    console.log('🚀 FraudShield initialized');
    
    const form = document.getElementById('predictForm');
    if (form) {
        form.addEventListener('submit', async function(e) {
            e.preventDefault();
            console.log('📤 Form submitted!');
            
            // Get values from form
            const data = {
                amount: parseFloat(document.getElementById('amount').value) || 100,
                distance_from_home: parseFloat(document.getElementById('distance').value) || 50,
                location_risk: parseFloat(document.getElementById('locationRisk').value) || 50,
                merchant_risk: parseFloat(document.getElementById('merchantRisk').value) || 50,
                card_age: parseInt(document.getElementById('cardAge').value) || 100,
                attempts_today: parseInt(document.getElementById('attempts').value) || 1,
                hour_of_day: parseInt(document.getElementById('hour').value) || 14,
                is_weekend: 0,
                time_since_last_transaction: 24,
                frequency_last_hour: 1,
                avg_amount_last_day: 50,
                merchant_type: 1,
                device_type: 0
            };
            
            console.log('📦 Sending data:', data);
            
            const submitBtn = form.querySelector('button[type="submit"]');
            submitBtn.innerHTML = '<span class="spinner-border spinner-border-sm"></span> Analyzing...';
            submitBtn.disabled = true;
            
            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 
                        'Content-Type': 'application/json',
                        'Accept': 'application/json'
                    },
                    body: JSON.stringify(data)
                });
                
                console.log('📥 Response status:', response.status);
                
                if (!response.ok) {
                    const errorText = await response.text();
                    console.error('❌ Error response:', errorText);
                    throw new Error(`HTTP ${response.status}: ${errorText}`);
                }
                
                const result = await response.json();
                console.log('✅ Response data:', result);
                
                if (result.success) {
                    displayResult(result);
                    // Refresh stats and history
                    if (typeof loadStats === 'function') loadStats();
                    if (typeof loadHistory === 'function') loadHistory();
                } else {
                    alert('Error: ' + (result.error || 'Unknown error'));
                }
                
            } catch (error) {
                console.error('❌ Error:', error);
                alert('Error making prediction. Please check if the API is running.\n\n' + error.message);
            } finally {
                submitBtn.innerHTML = '<i class="bi bi-search"></i> Analyze Transaction';
                submitBtn.disabled = false;
            }
        });
    } else {
        console.error('❌ Form not found!');
    }
});

// ============================================
// DISPLAY RESULT - FIXED
// ============================================
function displayResult(result) {
    console.log('📊 Displaying result:', result);
    
    const resultDiv = document.getElementById('result');
    const resultAlert = document.getElementById('resultAlert');
    const resultContent = document.getElementById('resultContent');
    
    if (!resultDiv || !resultAlert || !resultContent) {
        console.error('❌ Result elements not found!');
        return;
    }
    
    resultDiv.style.display = 'block';
    
    // Set alert class
    resultAlert.className = 'alert';
    if (result.is_fraud) {
        resultAlert.classList.add('alert-danger');
        resultAlert.classList.remove('alert-success');
    } else {
        resultAlert.classList.add('alert-success');
        resultAlert.classList.remove('alert-danger');
    }
    
    // Build result content with proper formatting
    const fraudProbability = (result.fraud_probability * 100).toFixed(2);
    const confidence = (result.confidence * 100).toFixed(2);
    const riskColor = result.risk_level === 'High' ? 'danger' : 
                     result.risk_level === 'Medium' ? 'warning' : 'success';
    
    resultContent.innerHTML = `
        <div class="row mt-3">
            <div class="col-6">
                <strong>Prediction:</strong> 
                <span class="${result.is_fraud ? 'text-danger' : 'text-success'} fw-bold fs-5">
                    ${result.prediction || 'Unknown'}
                </span>
            </div>
            <div class="col-6">
                <strong>Risk Level:</strong>
                <span class="text-${riskColor} fw-bold fs-5">
                    ${result.risk_level || 'Unknown'}
                </span>
            </div>
            <div class="col-6 mt-2">
                <strong>Fraud Probability:</strong>
                <span class="fw-bold">${fraudProbability}%</span>
            </div>
            <div class="col-6 mt-2">
                <strong>Confidence:</strong>
                <span class="fw-bold">${confidence}%</span>
            </div>
            ${result.suggestion ? `
                <div class="col-12 mt-3">
                    <div class="alert alert-warning">
                        <i class="bi bi-exclamation-triangle"></i> ${result.suggestion}
                    </div>
                </div>
            ` : ''}
            <div class="col-12 mt-2">
                <small class="text-muted">Transaction ID: ${result.transaction_id || 'N/A'}</small>
                <br>
                <small class="text-muted">Timestamp: ${result.timestamp ? new Date(result.timestamp).toLocaleString() : 'N/A'}</small>
            </div>
        </div>
    `;
    
    // Scroll to result
    resultDiv.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// ============================================
// DASHBOARD STATS
// ============================================
async function loadStats() {
    try {
        const response = await fetch('/api/stats');
        if (!response.ok) {
            throw new Error('Failed to fetch stats');
        }
        const data = await response.json();
        console.log('📊 Stats:', data);
        
        const totalEl = document.getElementById('totalTransactions');
        const fraudEl = document.getElementById('fraudCount');
        const avgEl = document.getElementById('avgFraudProb');
        
        if (totalEl) totalEl.textContent = data.total_transactions || 0;
        if (fraudEl) fraudEl.textContent = data.fraud_predictions || 0;
        if (avgEl) avgEl.textContent = ((data.avg_fraud_probability || 0) * 100).toFixed(1) + '%';
        
        // Update chart if exists
        if (typeof updateChart === 'function') {
            updateChart(data.prediction_distribution);
        }
        
        // Load recent activity
        if (typeof loadRecentTransactions === 'function') {
            loadRecentTransactions();
        }
        
    } catch (error) {
        console.error('❌ Error loading stats:', error);
    }
}

// ============================================
// CHART
// ============================================
let distributionChart = null;

function updateChart(distribution) {
    const ctx = document.getElementById('distributionChart');
    if (!ctx) return;
    
    if (distributionChart) {
        distributionChart.destroy();
        distributionChart = null;
    }
    
    // Handle different data formats
    let labels = [];
    let values = [];
    
    if (Array.isArray(distribution)) {
        labels = distribution.map(d => d.class || d.prediction || 'Unknown');
        values = distribution.map(d => d.count || 0);
    } else if (typeof distribution === 'object') {
        labels = Object.keys(distribution || {});
        values = Object.values(distribution || {});
    }
    
    if (labels.length === 0) {
        labels = ['No Data'];
        values = [1];
    }
    
    const colors = {
        'Fraud': '#ff6b6b',
        'Legitimate': '#51cf66'
    };
    
    const backgroundColors = labels.map(label => colors[label] || '#667eea');
    
    distributionChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: backgroundColors,
                borderColor: '#0a0a1a',
                borderWidth: 3
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    labels: {
                        color: '#f8f9fa'
                    }
                }
            }
        }
    });
}

// ============================================
// RECENT TRANSACTIONS
// ============================================
async function loadRecentTransactions() {
    try {
        const response = await fetch('/api/transactions?limit=5');
        if (!response.ok) {
            throw new Error('Failed to fetch transactions');
        }
        const data = await response.json();
        console.log('📋 Recent transactions:', data);
        
        const container = document.getElementById('recentActivity');
        if (!container) return;
        
        if (!data || data.length === 0) {
            container.innerHTML = '<p class="text-light-50">No transactions yet</p>';
            return;
        }
        
        container.innerHTML = data.slice(0, 5).map(t => `
            <div class="d-flex justify-content-between align-items-center py-2 border-bottom border-secondary">
                <div>
                    <small class="text-light-50">${t.transaction_id || 'N/A'}</small>
                    <br>
                    <span class="badge ${t.prediction === 'Fraud' ? 'badge-fraud' : 'badge-legit'}">
                        ${t.prediction || 'Unknown'}
                    </span>
                </div>
                <div class="text-end">
                    <small class="text-light-50">$${t.amount || 0}</small>
                    <br>
                    <small class="text-light-50">${((t.fraud_probability || 0) * 100).toFixed(1)}%</small>
                </div>
            </div>
        `).join('');
        
    } catch (error) {
        console.error('❌ Error loading transactions:', error);
        const container = document.getElementById('recentActivity');
        if (container) {
            container.innerHTML = '<p class="text-light-50">Error loading transactions</p>';
        }
    }
}

// ============================================
// HISTORY PAGE
// ============================================
async function loadHistory() {
    try {
        const response = await fetch('/api/transactions?limit=100');
        if (!response.ok) {
            throw new Error('Failed to fetch history');
        }
        const data = await response.json();
        console.log('📜 History:', data);
        
        const tbody = document.getElementById('historyTable');
        if (!tbody) return;
        
        if (!data || data.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="text-center text-light-50">No transactions yet</td></tr>';
            return;
        }
        
        tbody.innerHTML = data.map(t => `
            <tr>
                <td><code>${t.transaction_id || 'N/A'}</code></td>
                <td>$${t.amount || 0}</td>
                <td>
                    <span class="badge ${t.prediction === 'Fraud' ? 'badge-fraud' : 'badge-legit'}">
                        ${t.prediction || 'Unknown'}
                    </span>
                </td>
                <td>${((t.fraud_probability || 0) * 100).toFixed(2)}%</td>
                <td>${t.created_at ? new Date(t.created_at).toLocaleString() : 'N/A'}</td>
                <td>
                    <button class="btn btn-sm btn-outline-${t.prediction === 'Fraud' ? 'danger' : 'success'}" 
                            onclick="addFeedback('${t.transaction_id}', ${t.prediction === 'Fraud' ? 1 : 0})">
                        <i class="bi bi-check"></i> Correct?
                    </button>
                </td>
            </tr>
        `).join('');
        
    } catch (error) {
        console.error('❌ Error loading history:', error);
        const tbody = document.getElementById('historyTable');
        if (tbody) {
            tbody.innerHTML = '<tr><td colspan="6" class="text-center text-light-50">Error loading history</td></tr>';
        }
    }
}

// ============================================
// FEEDBACK
// ============================================
async function addFeedback(transactionId, actualLabel) {
    if (!transactionId) {
        alert('Invalid transaction ID');
        return;
    }
    
    const isCorrect = confirm('Is this prediction correct?');
    
    try {
        const response = await fetch('/api/feedback', {
            method: 'POST',
            headers: { 
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            },
            body: JSON.stringify({
                transaction_id: transactionId,
                is_correct: isCorrect ? 1 : 0,
                actual_label: actualLabel,
                feedback_text: isCorrect ? 'Correct prediction' : 'Incorrect prediction'
            })
        });
        
        const result = await response.json();
        if (result.success) {
            alert('✅ Thank you for your feedback!');
            loadHistory();
        } else {
            alert('Error saving feedback. Please try again.');
        }
    } catch (error) {
        console.error('❌ Error adding feedback:', error);
        alert('Error adding feedback. Please try again.');
    }
}

// ============================================
// EXPORT
// ============================================
async function exportData() {
    try {
        const response = await fetch('/api/export');
        if (!response.ok) {
            throw new Error('Export failed');
        }
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `transactions_${new Date().toISOString().slice(0, 10)}.csv`;
        a.click();
        window.URL.revokeObjectURL(url);
    } catch (error) {
        console.error('❌ Error exporting data:', error);
        alert('Error exporting data. Please try again.');
    }
}

// ============================================
// INITIALIZATION
// ============================================
console.log('🚀 FraudShield loaded successfully!');

// Load dashboard data
if (document.getElementById('distributionChart')) {
    loadStats();
    setInterval(loadStats, 30000);
}

// Load history
if (document.getElementById('historyTable')) {
    loadHistory();
}

// Make functions globally available
window.loadStats = loadStats;
window.loadHistory = loadHistory;
window.loadRecentTransactions = loadRecentTransactions;
window.addFeedback = addFeedback;
window.exportData = exportData;
window.updateChart = updateChart;
window.displayResult = displayResult;
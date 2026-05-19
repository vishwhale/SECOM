document.addEventListener("DOMContentLoaded", () => {
    initNavigation();
    loadModelInfo();
    loadTrainingResults();
});

// --- Navigation ---

function initNavigation() {
    document.querySelectorAll(".nav-link[data-section]").forEach(link => {
        link.addEventListener("click", e => {
            e.preventDefault();
            const section = link.dataset.section;
            document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
            document.querySelectorAll(".nav-link").forEach(l => l.classList.remove("active"));
            document.getElementById(section).classList.add("active");
            link.classList.add("active");
        });
    });
}

// --- Theme ---

function toggleTheme() {
    const html = document.documentElement;
    const current = html.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    localStorage.setItem("theme", next);
    const icon = document.querySelector(".theme-icon");
    icon.textContent = next === "dark" ? "\u263E" : "\u2600";
}

(function restoreTheme() {
    const saved = localStorage.getItem("theme");
    if (saved) {
        document.documentElement.setAttribute("data-theme", saved);
        const icon = document.querySelector(".theme-icon");
        if (icon) icon.textContent = saved === "dark" ? "\u263E" : "\u2600";
    }
})();

// --- Dashboard ---

async function loadModelInfo() {
    try {
        const res = await fetch("/api/model-info");
        if (!res.ok) return;
        const data = await res.json();

        document.getElementById("stat-model").textContent = formatModelName(data.best_model);
        document.getElementById("stat-features").textContent = data.n_features;

        const bestResult = data.results_summary[data.best_model];
        if (bestResult && bestResult.f1 != null) {
            document.getElementById("stat-f1").textContent = bestResult.f1.toFixed(4);
        }
    } catch (e) {
        console.log("Model info not available:", e.message);
    }
}

function formatModelName(name) {
    return name.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
}

// --- Prediction ---

let currentActualLabel = null;

async function loadSample() {
    try {
        const res = await fetch("/api/sample-data");
        if (!res.ok) throw new Error("Failed to load sample");
        const data = await res.json();

        document.getElementById("sensor-input").value = JSON.stringify(data.sensors, null, 2);
        currentActualLabel = data.actual_label;
    } catch (e) {
        alert("Could not load sample: " + e.message);
    }
}

function clearInput() {
    document.getElementById("sensor-input").value = "";
    document.getElementById("result-card").style.display = "none";
    currentActualLabel = null;
}

async function runPrediction() {
    const raw = document.getElementById("sensor-input").value.trim();
    if (!raw) {
        alert("Please enter sensor data or load a sample.");
        return;
    }

    let sensors;
    try {
        sensors = JSON.parse(raw);
    } catch {
        alert("Invalid JSON. Please check the format.");
        return;
    }

    try {
        const res = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sensors }),
        });

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || "Prediction failed");
        }

        const result = await res.json();
        showResult(result);
    } catch (e) {
        alert("Prediction error: " + e.message);
    }
}

function showResult(result) {
    const card = document.getElementById("result-card");
    card.style.display = "block";

    const badge = document.getElementById("result-badge");
    badge.textContent = result.label;
    badge.className = "result-badge " + result.label.toLowerCase();

    document.getElementById("result-confidence").textContent =
        (result.confidence * 100).toFixed(1) + "%";

    const passPct = result.pass_probability * 100;
    const failPct = result.fail_probability * 100;

    document.getElementById("pass-bar").style.width = passPct + "%";
    document.getElementById("fail-bar").style.width = failPct + "%";
    document.getElementById("pass-prob").textContent = passPct.toFixed(1) + "%";
    document.getElementById("fail-prob").textContent = failPct.toFixed(1) + "%";

    const actualRow = document.getElementById("actual-label-row");
    if (currentActualLabel !== null) {
        actualRow.style.display = "flex";
        const actualText = currentActualLabel === 1 ? "FAIL" : "PASS";
        const el = document.getElementById("actual-label");
        el.textContent = actualText;
        el.style.color = currentActualLabel === 1 ? "var(--danger)" : "var(--success)";
    } else {
        actualRow.style.display = "none";
    }
}

// --- Training Results ---

async function loadTrainingResults() {
    const container = document.getElementById("results-content");
    try {
        const res = await fetch("/api/training-results");
        if (!res.ok) {
            container.innerHTML = `<div class="card"><p style="text-align:center;color:var(--text-muted);">No training results yet. Run the training pipeline first.</p></div>`;
            return;
        }
        const data = await res.json();
        renderResults(data, container);
    } catch (e) {
        container.innerHTML = `<div class="card"><p style="text-align:center;color:var(--text-muted);">Could not load results.</p></div>`;
    }
}

function renderResults(data, container) {
    const bestModel = data.best_model;
    const results = data.results;
    const metrics = ["accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "training_time_seconds"];

    let html = `
        <div class="card" style="margin-bottom:1.5rem;">
            <h3>Best Model: <span style="color:var(--primary)">${formatModelName(bestModel)}</span></h3>
        </div>
        <div class="card results-table-wrapper">
            <table class="results-table">
                <thead><tr>
                    <th>Model</th>
                    ${metrics.map(m => `<th>${formatMetricName(m)}</th>`).join("")}
                </tr></thead>
                <tbody>
    `;

    for (const [name, vals] of Object.entries(results)) {
        const isBest = name === bestModel;
        html += `<tr class="${isBest ? "best-row" : ""}">`;
        html += `<td><strong>${formatModelName(name)}</strong>${isBest ? ' <span class="metric-badge metric-good">BEST</span>' : ''}</td>`;
        for (const m of metrics) {
            const v = vals[m];
            if (v == null) {
                html += `<td>--</td>`;
            } else if (m === "training_time_seconds") {
                html += `<td>${v.toFixed(2)}s</td>`;
            } else {
                const cls = v >= 0.7 ? "metric-good" : v >= 0.4 ? "metric-ok" : "metric-bad";
                html += `<td><span class="metric-badge ${cls}">${v.toFixed(4)}</span></td>`;
            }
        }
        html += `</tr>`;
    }

    html += `</tbody></table></div>`;

    // Confusion matrices
    html += `<div class="card-grid" style="margin-top:1.5rem;">`;
    for (const [name, vals] of Object.entries(results)) {
        if (vals.confusion_matrix) {
            const cm = vals.confusion_matrix;
            html += `
                <div class="card">
                    <h3>${formatModelName(name)} - Confusion Matrix</h3>
                    <div class="cm-grid">
                        <table class="results-table" style="max-width:300px;margin:1rem auto;">
                            <thead><tr><th></th><th>Pred Pass</th><th>Pred Fail</th></tr></thead>
                            <tbody>
                                <tr><td><strong>Actual Pass</strong></td><td>${cm[0][0]}</td><td>${cm[0][1]}</td></tr>
                                <tr><td><strong>Actual Fail</strong></td><td>${cm[1][0]}</td><td>${cm[1][1]}</td></tr>
                            </tbody>
                        </table>
                    </div>
                </div>
            `;
        }
    }
    html += `</div>`;

    container.innerHTML = html;
}

function formatMetricName(name) {
    const map = {
        accuracy: "Accuracy",
        precision: "Precision",
        recall: "Recall",
        f1: "F1",
        mcc: "MCC",
        roc_auc: "ROC AUC",
        training_time_seconds: "Time",
    };
    return map[name] || name;
}

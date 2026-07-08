document.addEventListener('DOMContentLoaded', () => {
    // Theme Toggle
    const themeToggle = document.getElementById('theme-toggle');
    const htmlEl = document.documentElement;
    
    themeToggle.addEventListener('change', (e) => {
        if (e.target.checked) {
            htmlEl.setAttribute('data-theme', 'dark');
        } else {
            htmlEl.setAttribute('data-theme', 'light');
        }
    });

    // Navigation logic (simple scroll/focus)
    const navLinks = document.querySelectorAll('.nav-links a');
    navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            document.querySelectorAll('.nav-links li').forEach(li => li.classList.remove('active'));
            link.parentElement.classList.add('active');
        });
    });

    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const configSection = document.getElementById('configure-section');
    const resultsSection = document.getElementById('results-section');
    const predictSection = document.getElementById('predict-section');
    
    let currentColumns = [];
    let currentNumericCols = [];
    let currentRegressionType = 'linear';
    
    // --- File Upload ---
    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            handleFileUpload();
        }
    });
    
    fileInput.addEventListener('change', handleFileUpload);
    
    function handleFileUpload() {
        if (!fileInput.files.length) return;
        
        const file = fileInput.files[0];
        if (!file.name.endsWith('.csv')) {
            Swal.fire({icon: 'error', title: 'Invalid File', text: 'Please upload a CSV file.'});
            return;
        }

        const formData = new FormData();
        formData.append('file', file);
        
        dropZone.innerHTML = `<div class="loader"></div><p class="mt-10">Uploading & Analyzing...</p>`;
        
        fetch('/upload', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                // Restore drop zone
                dropZone.innerHTML = `
                    <i class='bx bx-check-circle' style="font-size: 3rem; margin-bottom: 10px; color: var(--primary-color);"></i>
                    <p class="highlight">${data.filename}</p>
                    <p style="font-size: 0.8rem; color: var(--text-secondary); margin-top: 5px;">Click to change file</p>
                `;
                
                // Show Dataset Info
                document.getElementById('info-rows').textContent = data.rows;
                document.getElementById('info-cols').textContent = data.cols;
                document.getElementById('info-missing').textContent = data.missing_values;
                document.getElementById('dataset-info').classList.remove('hidden');
                
                currentColumns = data.columns;
                currentNumericCols = data.numeric_columns;
                
                populateSelects();
                configSection.classList.remove('hidden');
                
                // Hide results if re-uploading
                resultsSection.classList.add('hidden');
                predictSection.classList.add('hidden');
                
                Swal.fire({icon: 'success', title: 'Uploaded!', text: 'Dataset analyzed successfully.', timer: 1500, showConfirmButton: false});
            } else {
                dropZone.innerHTML = `<i class='bx bx-error' style="font-size: 3rem; color: var(--danger-color);"></i><p>Upload failed</p>`;
                Swal.fire({icon: 'error', title: 'Error', text: data.error});
            }
        })
        .catch(err => {
            dropZone.innerHTML = `<i class='bx bx-error' style="font-size: 3rem; color: var(--danger-color);"></i><p>Upload failed</p>`;
            Swal.fire({icon: 'error', title: 'Network Error', text: 'Could not connect to server.'});
        });
    }
    
    // --- Configuration Logic ---
    const radioBtns = document.querySelectorAll('input[name="regression_type"]');
    const targetSelect = document.getElementById('target-select');
    const singleFeatureSelect = document.getElementById('feature-single-select');
    const multiFeaturesContainer = document.getElementById('multi-features-container');
    const linearGroup = document.getElementById('feature-linear-group');
    const multipleGroup = document.getElementById('feature-multiple-group');
    
    radioBtns.forEach(btn => {
        btn.addEventListener('change', (e) => {
            currentRegressionType = e.target.value;
            if (currentRegressionType === 'linear') {
                linearGroup.classList.remove('hidden');
                multipleGroup.classList.add('hidden');
            } else {
                linearGroup.classList.add('hidden');
                multipleGroup.classList.remove('hidden');
            }
        });
    });
    
    function populateSelects() {
        // Clear existing
        targetSelect.innerHTML = '<option value="">Select Target (Y)...</option>';
        singleFeatureSelect.innerHTML = '<option value="">Select Feature (X)...</option>';
        multiFeaturesContainer.innerHTML = '';
        
        currentColumns.forEach(col => {
            // Target options (prefer numeric but allow categorical for classification disguised as regression, though usually target is numeric)
            let isNum = currentNumericCols.includes(col);
            targetSelect.innerHTML += `<option value="${col}">${col} ${isNum ? '(Num)' : '(Cat)'}</option>`;
            singleFeatureSelect.innerHTML += `<option value="${col}">${col} ${isNum ? '(Num)' : '(Cat)'}</option>`;
            
            multiFeaturesContainer.innerHTML += `
                <label class="checkbox-item">
                    <input type="checkbox" value="${col}" class="feature-cb">
                    <span>${col}</span>
                </label>
            `;
        });
    }
    
    // --- Training Logic ---
    const trainBtn = document.getElementById('train-btn');
    const trainLoader = document.getElementById('train-loader');
    
    trainBtn.addEventListener('click', () => {
        const target = targetSelect.value;
        let features = [];
        
        if (!target) {
            Swal.fire({icon: 'warning', title: 'Missing Info', text: 'Please select a target variable.'});
            return;
        }
        
        if (currentRegressionType === 'linear') {
            const feat = singleFeatureSelect.value;
            if (!feat) {
                Swal.fire({icon: 'warning', title: 'Missing Info', text: 'Please select an independent variable.'});
                return;
            }
            if (feat === target) {
                Swal.fire({icon: 'warning', title: 'Invalid Selection', text: 'Feature and Target cannot be the same.'});
                return;
            }
            features.push(feat);
        } else {
            document.querySelectorAll('.feature-cb:checked').forEach(cb => features.push(cb.value));
            if (features.length < 2) {
                Swal.fire({icon: 'warning', title: 'Missing Info', text: 'Please select at least two features for Multiple Regression.'});
                return;
            }
            if (features.includes(target)) {
                Swal.fire({icon: 'warning', title: 'Invalid Selection', text: 'Target variable cannot be in the features list.'});
                return;
            }
        }
        
        // UI Loading State
        trainBtn.classList.add('hidden');
        trainLoader.classList.remove('hidden');
        
        fetch('/train', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                regression_type: currentRegressionType,
                features: features,
                target: target
            })
        })
        .then(res => res.json())
        .then(data => {
            trainBtn.classList.remove('hidden');
            trainLoader.classList.add('hidden');
            
            if (data.success) {
                displayResults(data, features);
                setupPredictUI(features);
                Swal.fire({icon: 'success', title: 'Training Complete!', timer: 1500, showConfirmButton: false});
            } else {
                Swal.fire({icon: 'error', title: 'Training Failed', text: data.error});
            }
        })
        .catch(err => {
            trainBtn.classList.remove('hidden');
            trainLoader.classList.add('hidden');
            Swal.fire({icon: 'error', title: 'Network Error', text: 'Could not connect to server.'});
        });
    });
    
    function displayResults(data, features) {
        resultsSection.classList.remove('hidden');
        
        // Metrics
        document.getElementById('metric-r2').textContent = data.metrics.r2.toFixed(4);
        document.getElementById('metric-mse').textContent = data.metrics.mse.toFixed(4);
        document.getElementById('metric-rmse').textContent = data.metrics.rmse.toFixed(4);
        document.getElementById('metric-mae').textContent = data.metrics.mae.toFixed(4);
        document.getElementById('metric-adj-r2').textContent = data.metrics.adj_r2.toFixed(4);
        document.getElementById('metric-accuracy').textContent = data.metrics.accuracy.toFixed(2) + '%';
        
        // Summary
        document.getElementById('model-equation').textContent = data.summary.equation;
        document.getElementById('model-intercept').textContent = data.summary.intercept.toFixed(4);
        
        document.getElementById('stat-total').textContent = data.samples.total;
        document.getElementById('stat-train').textContent = data.samples.train;
        document.getElementById('stat-test').textContent = data.samples.test;
        document.getElementById('stat-features').textContent = data.samples.features;
        
        // Plots
        const plotsContainer = document.getElementById('plots-container');
        plotsContainer.innerHTML = ''; // Clear old
        
        for (const [name, b64] of Object.entries(data.plots)) {
            const title = name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            plotsContainer.innerHTML += `
                <div class="plot-card">
                    <img src="data:image/png;base64,${b64}" alt="${title}" id="img-${name}">
                    <div class="plot-actions">
                        <a href="data:image/png;base64,${b64}" download="${name}.png" title="Download"><i class='bx bx-download'></i></a>
                    </div>
                </div>
            `;
        }
    }
    
    // --- Prediction Logic ---
    function setupPredictUI(features) {
        predictSection.classList.remove('hidden');
        const predictInputs = document.getElementById('predict-inputs');
        predictInputs.innerHTML = '';
        
        features.forEach(feat => {
            let type = currentNumericCols.includes(feat) ? 'number' : 'text';
            predictInputs.innerHTML += `
                <div class="form-group">
                    <label>${feat}</label>
                    <input type="${type}" step="any" class="custom-input predict-input-field" data-feature="${feat}" placeholder="Enter value...">
                </div>
            `;
        });
        
        document.getElementById('prediction-result').classList.add('hidden');
    }
    
    document.getElementById('predict-btn').addEventListener('click', () => {
        const inputs = document.querySelectorAll('.predict-input-field');
        let input_values = {};
        let isValid = true;
        
        inputs.forEach(inp => {
            if (inp.value === '') {
                isValid = false;
                inp.style.borderColor = 'var(--danger-color)';
            } else {
                inp.style.borderColor = 'var(--border-color)';
                input_values[inp.dataset.feature] = inp.value;
            }
        });
        
        if (!isValid) {
            Swal.fire({icon: 'warning', title: 'Incomplete', text: 'Please fill all fields to predict.'});
            return;
        }
        
        fetch('/predict', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({input_values: input_values})
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                const resCard = document.getElementById('prediction-result');
                resCard.classList.remove('hidden');
                
                let val = data.prediction;
                if (typeof val === 'number') val = val.toFixed(4);
                
                document.getElementById('pred-value').textContent = val;
                resCard.classList.remove('slide-up');
                void resCard.offsetWidth; // trigger reflow
                resCard.classList.add('slide-up');
            } else {
                Swal.fire({icon: 'error', title: 'Prediction Failed', text: data.error});
            }
        })
        .catch(err => {
            Swal.fire({icon: 'error', title: 'Network Error', text: 'Could not connect to server.'});
        });
    });

    // --- Download Features ---
    document.getElementById('download-plots').addEventListener('click', () => {
        // Trigger download for all plots
        document.querySelectorAll('.plot-actions a').forEach(a => a.click());
    });
});

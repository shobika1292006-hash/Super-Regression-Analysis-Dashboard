import os
import io
import base64
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables to store dataset and models for the session
# (In a real production app, use sessions or a database, but for this demo, global vars suffice)
current_df = None
current_model = None
current_features = None
current_target = None
current_feature_encoders = {}
current_target_encoder = None
current_scaler = None

def get_base64_plot(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    buf.seek(0)
    plot_data = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return plot_data

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    global current_df
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
        
    if file and file.filename.endswith('.csv'):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        try:
            current_df = pd.read_csv(filepath)
            
            # Identify columns
            columns = current_df.columns.tolist()
            num_rows, num_cols = current_df.shape
            missing_values = int(current_df.isnull().sum().sum())
            
            numeric_cols = current_df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = current_df.select_dtypes(exclude=[np.number]).columns.tolist()
            
            return jsonify({
                'success': True,
                'filename': file.filename,
                'rows': num_rows,
                'cols': num_cols,
                'columns': columns,
                'numeric_columns': numeric_cols,
                'categorical_columns': categorical_cols,
                'missing_values': missing_values
            })
            
        except Exception as e:
            return jsonify({'error': str(e)})
            
    return jsonify({'error': 'Invalid file format. Please upload a CSV.'})

@app.route('/train', methods=['POST'])
def train_model():
    global current_df, current_model, current_features, current_target, current_feature_encoders, current_target_encoder, current_scaler
    
    if current_df is None:
        return jsonify({'error': 'No dataset uploaded'})
        
    data = request.json
    regression_type = data.get('regression_type')
    features = data.get('features', [])
    target = data.get('target')
    
    if not features or not target:
        return jsonify({'error': 'Please select features and target'})
        
    current_features = features
    current_target = target
    
    try:
        # Data Preprocessing
        df_subset = current_df[features + [target]].copy()
        
        # Handle missing values - simple imputation (mean for numeric, mode for categorical)
        for col in df_subset.columns:
            if df_subset[col].isnull().any():
                if df_subset[col].dtype == np.number:
                    df_subset[col].fillna(df_subset[col].mean(), inplace=True)
                else:
                    df_subset[col].fillna(df_subset[col].mode()[0], inplace=True)
        
        # Encode categorical columns
        current_feature_encoders = {}
        for col in features:
            if df_subset[col].dtype == 'object' or str(df_subset[col].dtype) == 'category':
                le = LabelEncoder()
                df_subset[col] = le.fit_transform(df_subset[col].astype(str))
                current_feature_encoders[col] = le
                
        if df_subset[target].dtype == 'object' or str(df_subset[target].dtype) == 'category':
            current_target_encoder = LabelEncoder()
            df_subset[target] = current_target_encoder.fit_transform(df_subset[target].astype(str))
        else:
            current_target_encoder = None
            
        X = df_subset[features]
        y = df_subset[target]
        
        # Feature Scaling (Standardization)
        current_scaler = StandardScaler()
        X_scaled = current_scaler.fit_transform(X)
        
        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Train Model
        model = LinearRegression()
        model.fit(X_train, y_train)
        current_model = model
        
        # Predict
        y_pred = model.predict(X_test)
        
        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        n = len(y_test)
        p = len(features)
        adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1)) if (n - p - 1) > 0 else r2
        accuracy = max(0, r2 * 100)
        
        # Visualizations
        sns.set_theme(style="darkgrid", rc={"axes.facecolor": "#1e1e2d", "figure.facecolor": "none", "text.color": "white", "axes.labelcolor": "white", "xtick.color": "white", "ytick.color": "white"})
        plots = {}
        
        if regression_type == 'linear':
            # Scatter Plot & Regression Line (only works well for 1 feature)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(X_test[:, 0], y_test, color='#4ecca3', alpha=0.6, label='Actual')
            ax.plot(X_test[:, 0], y_pred, color='#ff6b6b', linewidth=2, label='Regression Line')
            ax.set_xlabel(features[0])
            ax.set_ylabel(target)
            ax.set_title('Scatter Plot with Regression Line')
            ax.legend()
            plots['scatter_plot'] = get_base64_plot(fig)
            
        else:
            # Feature Importance (Coefficients)
            fig, ax = plt.subplots(figsize=(6, 4))
            importance = pd.Series(model.coef_, index=features).sort_values()
            importance.plot(kind='barh', ax=ax, color='#4ecca3')
            ax.set_title('Feature Importance (Coefficients)')
            plots['feature_importance'] = get_base64_plot(fig)
            
            # Correlation Heatmap
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(df_subset.corr(), annot=True, cmap='coolwarm', ax=ax, fmt='.2f')
            ax.set_title('Correlation Heatmap')
            plots['correlation_heatmap'] = get_base64_plot(fig)

        # Actual vs Predicted Plot (for both)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(y_test, y_pred, color='#4ecca3', alpha=0.6)
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title('Actual vs Predicted')
        plots['actual_vs_predicted'] = get_base64_plot(fig)
        
        # Residual Plot (for both)
        residuals = y_test - y_pred
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(y_pred, residuals, color='#4ecca3', alpha=0.6)
        ax.axhline(y=0, color='r', linestyle='--')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Residuals')
        ax.set_title('Residual Plot')
        plots['residual_plot'] = get_base64_plot(fig)
        
        # Model Equation
        equation = f"Y = {model.intercept_:.4f}"
        for i, coef in enumerate(model.coef_):
            equation += f" + ({coef:.4f} * {features[i]})"

        return jsonify({
            'success': True,
            'metrics': {
                'mse': float(mse),
                'rmse': float(rmse),
                'mae': float(mae),
                'r2': float(r2),
                'adj_r2': float(adj_r2),
                'accuracy': float(accuracy)
            },
            'samples': {
                'total': len(current_df),
                'train': len(X_train),
                'test': len(X_test),
                'features': len(features)
            },
            'summary': {
                'intercept': float(model.intercept_),
                'coefficients': {features[i]: float(model.coef_[i]) for i in range(len(features))},
                'equation': equation
            },
            'plots': plots
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)})

@app.route('/predict', methods=['POST'])
def predict_value():
    global current_model, current_features, current_feature_encoders, current_target_encoder, current_scaler
    
    if current_model is None:
        return jsonify({'error': 'Model not trained yet'})
        
    data = request.json
    input_values = data.get('input_values', {})
    
    try:
        # Prepare input array
        input_array = []
        for feature in current_features:
            val = input_values.get(feature)
            if feature in current_feature_encoders:
                # Need to handle unseen labels gracefully, but for simplicity we try to transform
                try:
                    val = current_feature_encoders[feature].transform([str(val)])[0]
                except:
                    val = 0 # default fallback for unseen category
            else:
                val = float(val)
            input_array.append(val)
            
        input_df = pd.DataFrame([input_array], columns=current_features)
        
        # Scale
        input_scaled = current_scaler.transform(input_df)
        
        # Predict
        prediction = current_model.predict(input_scaled)[0]
        
        # Decode target if needed
        if current_target_encoder:
            prediction = current_target_encoder.inverse_transform([int(round(prediction))])[0]
            
        return jsonify({
            'success': True,
            'prediction': float(prediction) if not isinstance(prediction, str) else prediction
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)

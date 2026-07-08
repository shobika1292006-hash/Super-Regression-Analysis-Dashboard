# Super-Regression-Analysis-Dashboard

A modern, interactive Flask web application that performs regression analysis on user-uploaded CSV datasets. This dashboard allows users to upload their data, choose target and feature columns, train a linear regression model, and visualize the performance through various plots and metrics.

## Features

- **Data Upload**: Upload any CSV dataset directly through the web interface.
- **Automated Preprocessing**:
  - Handles missing values (mean imputation for numeric data, mode for categorical data).
  - Automatically encodes categorical variables using Label Encoding.
  - Scales features using StandardScaler.
- **Model Training**: Trains a Linear Regression model with an 80/20 train-test split.
- **Comprehensive Metrics**: Calculates Mean Squared Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute Error (MAE), R-squared (R²), and Adjusted R-squared.
- **Visualizations**: 
  - Scatter Plots with Regression Lines (for single-feature linear regression).
  - Feature Importance (Coefficients) bar charts.
  - Correlation Heatmaps.
  - Actual vs Predicted Scatter plots.
  - Residual plots.

## Technologies Used

- **Backend**: Python, Flask, Werkzeug
- **Machine Learning**: Scikit-Learn (LinearRegression, metrics, preprocessing)
- **Data Manipulation**: Pandas, NumPy
- **Data Visualization**: Matplotlib, Seaborn

## Prerequisites

Make sure you have Python 3 installed on your system.

## Installation and Setup

1. **Clone the repository** (if applicable) or download the source code:
   ```bash
   git clone <repository_url>
   cd Super-Regression-Analysis-Dashboard
   ```

2. **Create a virtual environment (optional but recommended)**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies**:
   Run the following command to install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**:
   Start the Flask development server:
   ```bash
   python app.py
   ```
   *Note: Ensure `app.py` is configured to run the Flask app (e.g., using `app.run()`).*

5. **Access the Dashboard**:
   Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000/
   ```

## Usage

1. On the home page, use the file uploader to upload a `.csv` file containing your dataset.
2. The application will parse the data and allow you to select which columns are the **Features** and which is the **Target**.
3. Choose the regression type (e.g., linear or multiple regression, depending on feature count).
4. Click to train the model.
5. View the resulting performance metrics and data visualizations on the dashboard.

## Project Structure

- `app.py`: The main Flask application containing routes and ML logic.
- `requirements.txt`: List of Python dependencies.
- `static/`: Contains static assets like CSS stylesheets and JavaScript files.
- `templates/`: Contains HTML templates for the web interface (e.g., `index.html`).
- `uploads/`: Directory where uploaded CSV files are temporarily stored.

## License
This project is open-source and available for educational and analytical purposes.

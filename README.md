# Streamlit App Deployment Handbook

A repo show-casing easy public deployment of Streamlit app (using LightBGM model used in Kaggle Playground S5E9).


## Project Structure

```
├── app.py                     # Streamlit web application
├── bpm_predict.py             # Command-line prediction script
├── bpm_pred_lgbm_model.joblib # Trained LightGBM model
├── test.csv                   # Sample test data
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Features

### Web Application (`app.py`)
- Interactive Streamlit interface
- CSV file upload functionality
- User-friendly data format requirements
- Downloadable prediction results

### Command-Line Script (`bpm_predict.py`)
- Batch processing of CSV files
- Feature engineering pipeline
- Direct model inference
- Console output of predictions

## Requirements

The project requires Python 3.11+ and the following key dependencies:

- `streamlit==1.49.1` - Web application framework
- `lightgbm==4.0.0` - Machine learning model
- `polars==1.33.1` - Data processing
- `pandas==2.3.2` - Data manipulation
- `numpy==1.26.4` - Numerical computations
- `joblib==1.5.2` - Model serialization

See `requirements.txt` for the complete list of dependencies.

## Installation

1. **Clone or download the project files**

2. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment:**
   - Windows (PowerShell):
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - Windows (Command Prompt):
     ```cmd
     .venv\Scripts\activate.bat
     ```
   - macOS/Linux:
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Web Application

1. **Start the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** and navigate to:
   - Local: http://localhost:8501
   - Network: http://your-ip:8501

3. **Upload your CSV file** with the required audio features

4. **Get predictions** and download results

### Running with Virtual Environment

Always use the virtual environment Python executable:

**Windows PowerShell:**
```powershell
& ".venv/Scripts/python.exe" bpm_predict.py
& ".venv/Scripts/streamlit.exe" run app.py
```

## Developer

**Zane Zhe An Wu**

## License

This project is based on the Kaggle Playground Series Season 5 Episode 9 competition.

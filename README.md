# 🌾 Crop Yield Prediction System

A Machine Learning-based Crop Yield Prediction System that analyzes agricultural data to identify crop production patterns and predict crop yield. The project uses multiple machine learning algorithms and an interactive dashboard to visualize agricultural insights and compare model performance.

## 📌 Project Overview

The Crop Yield Prediction System is designed to analyze historical agricultural data and understand the factors influencing crop production and yield.

It uses data preprocessing, feature engineering, and machine learning algorithms to build predictive models. An interactive dashboard developed using Dash and Plotly presents agricultural insights through visualizations and model comparisons.

## 🎯 Objectives

- Analyze historical crop production data.
- Understand agricultural production and yield patterns.
- Apply machine learning algorithms for crop yield prediction.
- Compare the performance of different regression models.
- Visualize agricultural insights through an interactive dashboard.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Plotly
- **Web Framework:** Dash

## 🤖 Machine Learning Algorithms

The system implements three regression algorithms:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

Model performance is evaluated using:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)

## 📊 Dataset

The project uses a crop production dataset containing agricultural information.

Dataset features include:

- State Name
- District Name
- Crop Year
- Season
- Crop
- Area
- Production

The dataset is processed to prepare the information for machine learning.

## ✨ Key Features

- Agricultural data preprocessing.
- Crop yield calculation and analysis.
- Outlier handling.
- Categorical feature encoding.
- Multiple machine learning models.
- Model performance comparison.
- Feature importance visualization.
- Interactive dashboard with Plotly charts.

## 📂 Project Structure

```text
Crop-Yield-Prediction-System/
│
├── application.py
├── crop_production.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hastijethwa/Crop-Yield-Prediction-System.git
```

### 2. Navigate to the Project Folder

```bash
cd Crop-Yield-Prediction-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python application.py
```

### 7. Open the Dashboard

Open your browser and visit:

```text
http://127.0.0.1:8050
```

## 📈 Dashboard

The interactive dashboard provides visual insights into crop production data, model performance, and feature importance.

## 🚀 Future Enhancements

- Integrate real-time weather information.
- Explore additional agricultural parameters.
- Improve prediction accuracy through model optimization.
- Add more interactive analytical features.
- Deploy the dashboard for public access.

## 👩‍💻 Developer

**Hasti Jethwa**

B.Tech Computer Science and Engineering

GitHub: https://github.com/hastijethwa

---

⭐ If you find this project interesting, consider giving the repository a star!

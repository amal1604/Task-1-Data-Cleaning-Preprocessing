# Task 1: Data Cleaning and Preprocessing

## Internship Project – AI & ML Internship

### 1. Project Overview
This project focuses on cleaning and preprocessing the Titanic dataset using Python. The objective is to transform raw data into a clean and structured format suitable for Machine Learning.

### 2. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

### 3. Steps Performed

**Data Exploration**
- Loaded the Titanic dataset.
- Examined rows, columns and data types.
- Identified missing values.

**Missing Value Handling**
- Filled missing Age values using median.
- Filled missing Embarked values using mode.
- Removed the Cabin column due to a large number of missing values.

**Categorical Encoding**
- Applied One-Hot Encoding to Sex and Embarked columns.

**Feature Scaling**
- Applied StandardScaler to selected numerical features.

**Outlier Detection**
- Visualized outliers using boxplots.
- Applied the Interquartile Range (IQR) method to filter potential outliers in Age and Fare.

### 4. Output
The cleaned dataset was saved as `cleaned_titanic.csv`.

- Original records: 891
- Remaining records: 721
- Records removed by IQR filtering: 170

### 5. Project Structure
- `main.py` – Python preprocessing code.
- `Data/Titanic-Dataset.csv` – Original dataset.
- `Data/cleaned_titanic.csv` – Processed dataset.
- `screenshots/` – Project execution and visualization screenshots.

### 6. Conclusion
This project provided practical experience in data cleaning, handling missing values, categorical encoding, feature scaling and outlier detection using Python libraries.

The task demonstrates the importance of data preprocessing in preparing datasets for Machine Learning applications.
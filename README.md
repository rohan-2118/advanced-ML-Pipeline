# Advanced ML Pipeline

An end-to-end, interactive **AutoML web application** built with Streamlit. Upload a CSV dataset, preprocess it, train and tune multiple machine learning models (supervised and unsupervised), evaluate and compare them with rich visualizations, generate predictions, and export professional reports — all without writing a single line of code.

## Features

### 📁 Upload & Data Preparation
- Upload any CSV dataset.
- Automatic data summary: row/column counts, missing values, memory usage, data types.
- Missing value analysis with visual breakdown of top affected features.
- Numerical statistics and categorical value-count breakdowns.
- Select target column, test set size, and feature selection strategy (all features or a reduced set with low-variance/highly-correlated features removed).
- Automatic detection of **classification vs. regression** problem type.
- Optional stratified train/test split with configurable random seed.
- Built-in sample data generator (classification or regression) for trying the app without a dataset.

### 🤖 Model Training
Choose from a wide range of models depending on the detected problem type:

**Classification**
- Logistic Regression, Random Forest, Decision Tree, Gradient Boosting, K-Nearest Neighbors, Naive Bayes, SVM, Neural Network (MLP)

**Regression**
- Linear, Ridge, and Lasso Regression, Random Forest Regressor, Gradient Boosting Regressor, Decision Tree Regressor, KNN Regressor, Neural Network Regressor (MLP)

**Unsupervised / Clustering**
- K-Means (with automatic elbow-method cluster estimation), Hierarchical Clustering, DBSCAN

Additional training options:
- Optional `GridSearchCV` hyperparameter tuning with configurable CV folds (automatically adjusted to be safe for small/imbalanced classes).
- Configurable number of clusters, parallel jobs, and random state.
- Live progress bar and per-model summary cards during training.

### 🔮 Prediction
- Pick any trained model and generate predictions via:
  - **Manual input** — auto-generated input fields per feature, pre-filled with training-data statistics.
  - **CSV upload** — batch predictions from a file matching the selected features.
  - **Random sample** — draw random rows from the held-out test set.
- Displays predicted class/value, class probabilities (where supported), and cluster assignments for unsupervised models.

### 📊 Analytics & Evaluation
Organized into tabs:
- **Model Comparison** — side-by-side metrics table with best-score highlighting, ROC and Precision-Recall curve overlays, confusion matrix grid, performance bar charts, feature importance heatmap, and training time comparison.
- **Individual Analysis** — deep dive into a single model: full metrics table, cross-validation mean/std, model parameters, best GridSearch parameters, classification report, feature importance chart, ROC/PR curves, and confusion matrix.
- **Performance Dashboard** — consolidated evaluation table and interactive, user-selectable metric visualizations.

### 📤 Export Reports
Export training results and artifacts in multiple formats:
- **CSV** — zipped CSV files per report section (dataset summary, metrics, feature importance, etc.)
- **Excel** — multi-sheet workbook (dataset, metrics, feature importance, training times)
- **JSON** — full report as structured, serializable JSON
- **HTML Report** — styled, shareable HTML summary with best-model highlights and recommendations
- **Pickle** — download any trained model as a `.pkl` file via `joblib`

## Tech Stack

- **UI:** [Streamlit](https://streamlit.io/)
- **Data handling:** pandas, NumPy
- **Machine learning:** scikit-learn (models, preprocessing, metrics, model selection), SciPy (hierarchical clustering)
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Export:** openpyxl (Excel), joblib (model serialization)

## Requirements

```
streamlit
pandas
numpy
matplotlib
seaborn
plotly
scikit-learn
scipy
joblib
openpyxl
```

Install them with:

```bash
pip install streamlit pandas numpy matplotlib seaborn plotly scikit-learn scipy joblib openpyxl
```

## Getting Started

1. Clone or download this repository.
2. Install the dependencies above.
3. Run the app:

   ```bash
   streamlit run app.py
   ```

4. Open the local URL Streamlit prints in your terminal (usually `http://localhost:8501`).

## Usage Workflow

1. **Upload & Data Preparation** — upload a CSV, pick a target column, configure the train/test split, and click **Process Data**.
2. **Model Training** — select one or more models, optionally enable GridSearchCV, and click **Train Selected Models**.
3. **Prediction** — choose a trained model and an input method to generate predictions.
4. **Analytics & Evaluation** — explore comparison charts, per-model deep dives, and the performance dashboard.
5. **Export Reports** — choose a format and download your results.

## Notes

- The app determines the problem type (classification vs. regression) automatically based on the target column's data type and cardinality.
- Session state is used throughout, so data, trained models, and metrics persist as you navigate between pages within a session. Use **Clear Session** in the sidebar to start fresh.
- ROC and Precision-Recall curves are only available for binary classification models that support probability outputs.

## License

This project is provided as-is for educational purposes. Add a license of your choice (e.g. MIT) if you plan to distribute it.

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import io
import base64
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    silhouette_score, classification_report, mean_squared_error, r2_score,
    mean_absolute_error
)

# Supervised models
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor

# Unsupervised models
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster

# Ensembling
from sklearn.ensemble import VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor

# Export
import openpyxl
from io import BytesIO

# Set page configuration
st.set_page_config(
    page_title="Advanced ML Pipeline",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        padding: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e86c1;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #2e86c1;
        padding-bottom: 5px;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .info-box {
        background-color: #e3f2fd;
        border: 1px solid #bbdefb;
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        transition: transform 0.3s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .stButton>button {
        width: 100%;
        margin-top: 10px;
        border-radius: 8px;
        padding: 10px;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .model-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        border-left: 5px solid #4CAF50;
    }
    .neural-network-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        padding: 25px;
        margin: 20px 0;
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
    }
    .comparison-table {
        width: 100%;
        border-collapse: collapse;
        margin: 20px 0;
    }
    .comparison-table th {
        background-color: #4CAF50;
        color: white;
        padding: 12px;
        text-align: left;
    }
    .comparison-table td {
        padding: 10px;
        border-bottom: 1px solid #ddd;
    }
    .comparison-table tr:hover {
        background-color: #f5f5f5;
    }
    .best-metric {
        background-color: #90EE90 !important;
        font-weight: bold;
        padding: 5px 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'metrics' not in st.session_state:
    st.session_state.metrics = {}
if 'predictions' not in st.session_state:
    st.session_state.predictions = {}
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = []
if 'selected_features' not in st.session_state:
    st.session_state.selected_features = []
if 'target_name' not in st.session_state:
    st.session_state.target_name = None
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = None
if 'label_encoder' not in st.session_state:
    st.session_state.label_encoder = None
if 'problem_type' not in st.session_state:
    st.session_state.problem_type = None
if 'feature_importance' not in st.session_state:
    st.session_state.feature_importance = {}
if 'cv_scores' not in st.session_state:
    st.session_state.cv_scores = {}
if 'training_times' not in st.session_state:
    st.session_state.training_times = {}
if 'X_train_original' not in st.session_state:
    st.session_state.X_train_original = None
if 'X_test_original' not in st.session_state:
    st.session_state.X_test_original = None

# ====================================================
# HELPER FUNCTIONS
# ====================================================

def load_data(uploaded_file):
    """Load CSV file into pandas DataFrame"""
    try:
        data = pd.read_csv(uploaded_file)
        return data
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None

def determine_problem_type(data, target_column):
    """Determine if the problem is classification or regression"""
    target_data = data[target_column]
    
    # Check if target is numeric
    if pd.api.types.is_numeric_dtype(target_data):
        unique_values = len(target_data.unique())
        
        # If few unique values, might be classification
        if unique_values <= 10:
            # Check if they look like categories
            if unique_values <= len(target_data) * 0.05:
                return 'classification'
            else:
                return 'regression'
        else:
            return 'regression'
    else:
        return 'classification'

def display_data_summary(data):
    """Display comprehensive data summary"""
    st.markdown('<div class="info-box">', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📊 Rows", f"{data.shape[0]:,}")
    with col2:
        st.metric("📈 Columns", data.shape[1])
    with col3:
        missing_values = data.isnull().sum().sum()
        st.metric("❓ Missing Values", missing_values)
    with col4:
        st.metric("💾 Memory Usage", f"{data.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Data types
    with st.expander("📋 Data Types", expanded=False):
        dtype_df = pd.DataFrame(data.dtypes, columns=['Data Type'])
        dtype_df['Count'] = dtype_df.groupby('Data Type').transform('size')
        st.dataframe(dtype_df, use_container_width=True)
    
    # Missing values
    with st.expander(" Missing Values Analysis", expanded=False):
        missing_df = pd.DataFrame(data.isnull().sum(), columns=['Missing Count'])
        missing_df['Percentage'] = (missing_df['Missing Count'] / len(data) * 100).round(2)
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        
        if len(missing_df) > 0:
            st.dataframe(missing_df.sort_values('Percentage', ascending=False), use_container_width=True)
            
            # Visualize missing values
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.barh(missing_df.index[:20], missing_df['Percentage'][:20])
            ax.set_xlabel('Missing Percentage')
            ax.set_title('Top 20 Features with Missing Values')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.success(" No missing values found!")
    
    # Numerical columns stats
    numerical_cols = data.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        with st.expander("📈 Numerical Statistics", expanded=False):
            st.dataframe(data[numerical_cols].describe().T, use_container_width=True)
    
    # Categorical columns
    categorical_cols = data.select_dtypes(exclude=[np.number]).columns
    if len(categorical_cols) > 0:
        with st.expander("📊 Categorical Analysis", expanded=False):
            for col in categorical_cols[:5]:  # Limit to first 5
                st.write(f"**{col}**")
                value_counts = data[col].value_counts()
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.dataframe(value_counts.head(), use_container_width=True)
                with col2:
                    fig, ax = plt.subplots(figsize=(8, 4))
                    value_counts.head(10).plot(kind='bar', ax=ax)
                    ax.set_title(f'Top 10 values for {col}')
                    ax.tick_params(axis='x', rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

def preprocess_data(data, target_column, feature_selection='All Features'):
    """Preprocess data with advanced feature engineering"""
    df = data.copy()
    
    # Determine problem type
    problem_type = determine_problem_type(df, target_column)
    st.session_state.problem_type = problem_type
    
    # Store original feature names before processing
    st.session_state.original_feature_names = df.drop(columns=[target_column]).columns.tolist()
    
    # Separate features and target
    if target_column in df.columns:
        y = df[target_column].copy()
        X = df.drop(columns=[target_column])
    else:
        st.error("Target column not found in data")
        return None, None, None, None
    
    # Store feature and target names
    st.session_state.feature_names = X.columns.tolist()
    st.session_state.target_name = target_column
    
    # Handle missing values
    st.info("🔧 Handling missing values...")
    
    numerical_cols = X.select_dtypes(include=[np.number]).columns
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns
    
    # Create imputers
    imputer_num = SimpleImputer(strategy='median')
    imputer_cat = SimpleImputer(strategy='most_frequent', fill_value='missing')
    
    if len(numerical_cols) > 0:
        X[numerical_cols] = imputer_num.fit_transform(X[numerical_cols])
    
    if len(categorical_cols) > 0:
        X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])
    
    # Encode categorical variables
    if len(categorical_cols) > 0:
        st.info("🔤 Encoding categorical variables...")
        label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        st.session_state.label_encoder = label_encoders
    
    # Store original X for prediction input reference
    st.session_state.X_original = X.copy()
    
    # Feature selection
    selected_features = X.columns.tolist()
    
    if feature_selection == 'Minimal Features':
        st.info("🎯 Performing feature selection...")
        
        # Remove low variance features
        selector = VarianceThreshold(threshold=0.01)
        X_selected = selector.fit_transform(X)
        selected_features = X.columns[selector.get_support()]
        X = pd.DataFrame(X_selected, columns=selected_features)
        
        # Remove highly correlated features
        if len(selected_features) > 1:
            corr_matrix = X.corr().abs()
            upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > 0.95)]
            if to_drop:
                X = X.drop(columns=to_drop)
                selected_features = X.columns.tolist()
        
        st.success(f" Selected {len(selected_features)} features")
    
    # Store selected features
    st.session_state.selected_features = selected_features
    
    # Scale numerical features
    if len(numerical_cols) > 0 and len(selected_features) > 0:
        st.info("⚖️ Scaling numerical features...")
        scaler = StandardScaler()
        num_features_to_scale = [col for col in numerical_cols if col in selected_features]
        if len(num_features_to_scale) > 0:
            X[num_features_to_scale] = scaler.fit_transform(X[num_features_to_scale])
    
    st.session_state.preprocessor = {
        'imputer_num': imputer_num,
        'imputer_cat': imputer_cat,
        'scaler': scaler if 'scaler' in locals() else None,
        'feature_selector': feature_selection
    }
    
    # Encode target if categorical
    if problem_type == 'classification' and (y.dtype == 'object' or len(y.unique()) < 20):
        le_target = LabelEncoder()
        y = le_target.fit_transform(y)
        st.session_state.label_encoder_target = le_target
    
    return X, y, selected_features, problem_type

def get_safe_cv_folds(y_train, requested_folds=5):
    """Determine safe number of CV folds based on class distribution"""
    if st.session_state.problem_type == 'classification':
        unique_classes, class_counts = np.unique(y_train, return_counts=True)
        min_class_count = np.min(class_counts)
        safe_folds = min(requested_folds, min_class_count)
        return max(2, safe_folds)
    else:
        return min(requested_folds, len(y_train) // 2)

def train_supervised_model(model_name, X_train, y_train, X_test, y_test, use_gridsearch=False, cv_folds=5):
    """Train supervised model with comprehensive metrics"""
    import time
    
    # Model configurations
    if st.session_state.problem_type == 'classification':
        model_configs = {
            'Logistic Regression': {
                'model': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
                'params': {'C': [0.1, 1, 10], 'penalty': ['l2']}
            },
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1),
                'params': {'n_estimators': [50, 100], 'max_depth': [5, 10, None]}
            },
            'Decision Tree': {
                'model': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
                'params': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]}
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1]}
            },
            'K-Nearest Neighbors': {
                'model': KNeighborsClassifier(n_jobs=-1),
                'params': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
            },
            'Naive Bayes': {
                'model': GaussianNB(),
                'params': {'var_smoothing': [1e-9, 1e-8, 1e-7]}
            },
            'SVM': {
                'model': SVC(probability=True, random_state=42, class_weight='balanced'),
                'params': {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
            },
            'Neural Network (MLP)': {
                'model': MLPClassifier(random_state=42, max_iter=500),
                'params': {'hidden_layer_sizes': [(50,), (100,)], 'alpha': [0.0001, 0.001]}
            }
        }
    else:  # regression
        model_configs = {
            'Linear Regression': {
                'model': LinearRegression(),
                'params': {'fit_intercept': [True, False]}
            },
            'Ridge Regression': {
                'model': Ridge(random_state=42),
                'params': {'alpha': [0.1, 1, 10]}
            },
            'Lasso Regression': {
                'model': Lasso(random_state=42),
                'params': {'alpha': [0.1, 1, 10]}
            },
            'Random Forest Regressor': {
                'model': RandomForestRegressor(random_state=42, n_jobs=-1),
                'params': {'n_estimators': [50, 100], 'max_depth': [5, 10, None]}
            },
            'Gradient Boosting Regressor': {
                'model': GradientBoostingRegressor(random_state=42),
                'params': {'n_estimators': [50, 100], 'learning_rate': [0.01, 0.1]}
            },
            'Decision Tree Regressor': {
                'model': DecisionTreeRegressor(random_state=42),
                'params': {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]}
            },
            'K-Nearest Neighbors Regressor': {
                'model': KNeighborsRegressor(n_jobs=-1),
                'params': {'n_neighbors': [3, 5, 7, 9], 'weights': ['uniform', 'distance']}
            },
            'Neural Network Regressor (MLP)': {
                'model': MLPRegressor(random_state=42, max_iter=500),
                'params': {'hidden_layer_sizes': [(50,), (100,)], 'alpha': [0.0001, 0.001]}
            }
        }
    
    if model_name not in model_configs:
        st.error(f"Model {model_name} not found in configurations")
        return None, {}
    
    config = model_configs[model_name]
    
    # Adjust CV folds
    if use_gridsearch:
        safe_cv_folds = get_safe_cv_folds(y_train, cv_folds)
        if safe_cv_folds < 2:
            use_gridsearch = False
            st.warning(f" Not enough samples for CV. Using default parameters for {model_name}")
    
    # Train model
    start_time = time.time()
    
    if use_gridsearch:
        try:
            scoring = 'accuracy' if st.session_state.problem_type == 'classification' else 'r2'
            grid_search = GridSearchCV(
                config['model'],
                config['params'],
                cv=safe_cv_folds,
                scoring=scoring,
                n_jobs=-1,
                verbose=0
            )
            grid_search.fit(X_train, y_train)
            model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
        except Exception as e:
            st.warning(f"GridSearch failed for {model_name}: {str(e)}. Using default parameters.")
            model = config['model']
            model.fit(X_train, y_train)
            best_params = {}
    else:
        model = config['model']
        try:
            model.fit(X_train, y_train)
            best_params = {}
        except Exception as e:
            st.error(f"Model training failed: {str(e)}")
            return None, {}
    
    training_time = time.time() - start_time
    
    # Make predictions
    try:
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Get probabilities if available
        y_pred_proba = None
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        return None, {}
    
    # Calculate metrics
    if st.session_state.problem_type == 'classification':
        metrics = {
            'train_accuracy': accuracy_score(y_train, y_pred_train),
            'test_accuracy': accuracy_score(y_test, y_pred_test),
            'precision': precision_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'f1_score': f1_score(y_test, y_pred_test, average='weighted', zero_division=0),
            'best_params': best_params,
            'predictions': {'train': y_pred_train, 'test': y_pred_test},
            'probabilities': y_pred_proba,
            'training_time': training_time
        }
        
        # For binary classification, add ROC AUC
        if y_pred_proba is not None and len(np.unique(y_test)) == 2:
            try:
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
                metrics['roc_auc'] = auc(fpr, tpr)
                metrics['fpr'] = fpr
                metrics['tpr'] = tpr
                
                # Calculate precision-recall curve
                precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
                metrics['precision_curve'] = precision_vals
                metrics['recall_curve'] = recall_vals
                metrics['pr_auc'] = auc(recall_vals, precision_vals)
            except:
                pass
        
        # Cross-validation scores
        try:
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=get_safe_cv_folds(y_train, 3),
                scoring='accuracy'
            )
            metrics['cv_mean'] = cv_scores.mean()
            metrics['cv_std'] = cv_scores.std()
            st.session_state.cv_scores[model_name] = cv_scores
        except:
            pass
            
    else:  # regression
        metrics = {
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'train_mse': mean_squared_error(y_train, y_pred_train),
            'test_mse': mean_squared_error(y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test),
            'best_params': best_params,
            'predictions': {'train': y_pred_train, 'test': y_pred_test},
            'training_time': training_time
        }
        
        # Cross-validation scores
        try:
            cv_scores = cross_val_score(
                model, X_train, y_train,
                cv=get_safe_cv_folds(y_train, 3),
                scoring='r2'
            )
            metrics['cv_mean'] = cv_scores.mean()
            metrics['cv_std'] = cv_scores.std()
            st.session_state.cv_scores[model_name] = cv_scores
        except:
            pass
    
    # Store feature importance
    if hasattr(model, 'feature_importances_'):
        try:
            feature_importance = pd.DataFrame({
                'feature': st.session_state.selected_features[:len(model.feature_importances_)],
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            st.session_state.feature_importance[model_name] = feature_importance
        except:
            pass
    
    # Store training time
    st.session_state.training_times[model_name] = training_time
    
    return model, metrics

def train_unsupervised_model(model_name, X_train, n_clusters=3):
    """Train unsupervised clustering model"""
    import time
    
    start_time = time.time()
    
    if model_name == 'K-Means Clustering':
        # Determine optimal clusters using elbow method
        if len(X_train) > 10:
            inertias = []
            K_range = range(1, min(11, len(X_train)))
            
            for k in K_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(X_train)
                inertias.append(kmeans.inertia_)
            
            # Find elbow point
            if len(inertias) > 2:
                diffs = np.diff(inertias)
                diff_ratios = diffs[1:] / diffs[:-1]
                optimal_k = np.argmin(diff_ratios) + 2 if len(diff_ratios) > 0 else 2
                n_clusters = optimal_k
        
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(X_train)
        
        # Calculate metrics
        silhouette = silhouette_score(X_train, labels) if len(set(labels)) > 1 else 0
        
        metrics = {
            'n_clusters': n_clusters,
            'silhouette_score': silhouette,
            'labels': labels,
            'inertia': model.inertia_,
            'training_time': time.time() - start_time
        }
        
        return model, metrics
    
    return None, {}

def plot_enhanced_confusion_matrix(y_true, y_pred, model_name):
    """Plot enhanced confusion matrix with annotations"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    # Add annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xlabel='Predicted label',
           ylabel='True label',
           title=f'Confusion Matrix - {model_name}')
    
    plt.tight_layout()
    return fig

def plot_roc_curves_comparison(models_data, model_names):
    """Plot ROC curves for multiple models"""
    fig = go.Figure()
    
    # Add ROC curve for each model
    for (fpr, tpr, roc_auc), name in zip(models_data, model_names):
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{name} (AUC = {roc_auc:.3f})',
            line=dict(width=3)
        ))
    
    # Add diagonal line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random',
        line=dict(color='black', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='ROC Curves Comparison',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=500,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ),
        hovermode='x unified'
    )
    
    return fig

def plot_precision_recall_curves(models_data, model_names, y_true):
    """Plot Precision-Recall curves for multiple models"""
    fig = go.Figure()
    
    # Add PR curve for each model
    for (precision, recall, pr_auc), name in zip(models_data, model_names):
        fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode='lines',
            name=f'{name} (AUC = {pr_auc:.3f})',
            line=dict(width=3)
        ))
    
    # Add baseline
    baseline = np.mean(y_true)
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[baseline, baseline],
        mode='lines',
        name=f'Baseline ({baseline:.3f})',
        line=dict(color='black', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='Precision-Recall Curves Comparison',
        xaxis_title='Recall',
        yaxis_title='Precision',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.05]),
        height=500,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        ),
        hovermode='x unified'
    )
    
    return fig

def plot_performance_comparison(metrics_df, metric_columns):
    """Plot performance comparison across models"""
    fig = go.Figure()
    
    for metric in metric_columns:
        if metric in metrics_df.columns:
            fig.add_trace(go.Bar(
                name=metric,
                x=metrics_df.index,
                y=metrics_df[metric],
                text=metrics_df[metric].round(3),
                textposition='auto'
            ))
    
    fig.update_layout(
        title='Model Performance Comparison',
        barmode='group',
        height=500,
        xaxis_tickangle=-45,
        yaxis_title='Score',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig

def plot_feature_importance_comparison(feature_importance_dict, top_n=10):
    """Plot feature importance comparison across models"""
    # Get top features across all models
    all_features = set()
    for model_name, importance_df in feature_importance_dict.items():
        if importance_df is not None and not importance_df.empty:
            top_features = importance_df.head(top_n)['feature'].tolist()
            all_features.update(top_features)
    
    if not all_features:
        return None
    
    # Create comparison matrix
    comparison_data = []
    for feature in all_features:
        row = {'Feature': feature}
        for model_name, importance_df in feature_importance_dict.items():
            if importance_df is not None and not importance_df.empty:
                importance = importance_df[importance_df['feature'] == feature]['importance'].values
                row[model_name] = importance[0] if len(importance) > 0 else 0
            else:
                row[model_name] = 0
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.set_index('Feature')
    
    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=comparison_df.values,
        x=comparison_df.columns,
        y=comparison_df.index,
        colorscale='Viridis',
        colorbar=dict(title="Importance"),
        hoverongaps=False
    ))
    
    fig.update_layout(
        title=f'Feature Importance Comparison (Top {len(all_features)} Features)',
        height=600,
        xaxis_title='Models',
        yaxis_title='Features'
    )
    
    return fig

def create_model_comparison_table(selected_models):
    """Create comprehensive model comparison table"""
    comparison_data = []
    
    for model_name in selected_models:
        if model_name in st.session_state.metrics:
            metrics = st.session_state.metrics[model_name]
            
            if st.session_state.problem_type == 'classification':
                row = {
                    'Model': model_name,
                    'Training Accuracy': f"{metrics.get('train_accuracy', 0):.4f}",
                    'Test Accuracy': f"{metrics.get('test_accuracy', 0):.4f}",
                    'Precision': f"{metrics.get('precision', 0):.4f}",
                    'Recall': f"{metrics.get('recall', 0):.4f}",
                    'F1 Score': f"{metrics.get('f1_score', 0):.4f}",
                }
                if 'roc_auc' in metrics:
                    row['ROC AUC'] = f"{metrics.get('roc_auc', 0):.4f}"
                if 'pr_auc' in metrics:
                    row['PR AUC'] = f"{metrics.get('pr_auc', 0):.4f}"
                if 'cv_mean' in metrics:
                    row['CV Mean'] = f"{metrics.get('cv_mean', 0):.4f}"
                row['Training Time (s)'] = f"{metrics.get('training_time', 0):.2f}"
            else:
                row = {
                    'Model': model_name,
                    'Train R²': f"{metrics.get('train_r2', 0):.4f}",
                    'Test R²': f"{metrics.get('test_r2', 0):.4f}",
                    'Train RMSE': f"{metrics.get('train_rmse', 0):.4f}",
                    'Test RMSE': f"{metrics.get('test_rmse', 0):.4f}",
                    'Train MAE': f"{metrics.get('train_mae', 0):.4f}",
                    'Test MAE': f"{metrics.get('test_mae', 0):.4f}",
                }
                if 'cv_mean' in metrics:
                    row['CV Mean'] = f"{metrics.get('cv_mean', 0):.4f}"
                row['Training Time (s)'] = f"{metrics.get('training_time', 0):.2f}"
            
            comparison_data.append(row)
    
    if comparison_data:
        return pd.DataFrame(comparison_data).set_index('Model')
    return pd.DataFrame()

# ====================================================
# PAGE 1: UPLOAD & DATA PREPARATION
# ====================================================

def page_upload_data():
    st.markdown('<h1 class="main-header">📁 Upload & Data Preparation</h1>', unsafe_allow_html=True)
    
    # File uploader
    st.subheader("📤 Upload Your Dataset")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload your dataset in CSV format"
    )
    
    if uploaded_file is not None:
        # Load data
        data = load_data(uploaded_file)
        if data is not None:
            st.session_state.data = data
            
            # Display success message
            st.success(f" File uploaded successfully: {uploaded_file.name}")
            
            # Display data summary
            display_data_summary(data)
            
            # Data preparation options
            st.markdown('<h2 class="sub-header">⚙️ Data Preparation</h2>', unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # Target column selection
                target_column = st.selectbox(
                    " Select Target Column",
                    options=data.columns.tolist(),
                    help="Choose the column you want to predict"
                )
            
            with col2:
                # Train-test split
                test_size = st.slider(
                    "📊 Test Set Size (%)",
                    min_value=10,
                    max_value=50,
                    value=20,
                    help="Percentage of data to use for testing"
                ) / 100
            
            with col3:
                # Feature selection
                feature_selection = st.selectbox(
                    "🔍 Feature Selection",
                    options=["All Features", "Minimal Features"],
                    help="Minimal Features removes low variance and highly correlated features"
                )
            
            # Advanced options
            with st.expander(" Advanced Options"):
                col1, col2 = st.columns(2)
                with col1:
                    random_seed = st.number_input(
                        "Random Seed",
                        min_value=0,
                        max_value=1000,
                        value=42,
                        help="Random seed for reproducibility"
                    )
                with col2:
                    stratify_split = st.checkbox(
                        "Use Stratified Split",
                        value=True,
                        help="Maintain class distribution in train/test splits"
                    )
            
            # Process data button
            if st.button(" Process Data", type="primary", use_container_width=True):
                with st.spinner("Processing data..."):
                    # Preprocess data
                    X, y, selected_features, problem_type = preprocess_data(
                        data, target_column, feature_selection
                    )
                    
                    if X is not None and y is not None:
                        # Split data
                        try:
                            if problem_type == 'classification' and stratify_split:
                                X_train, X_test, y_train, y_test = train_test_split(
                                    X, y,
                                    test_size=test_size,
                                    random_state=random_seed,
                                    stratify=y
                                )
                            else:
                                X_train, X_test, y_train, y_test = train_test_split(
                                    X, y,
                                    test_size=test_size,
                                    random_state=random_seed
                                )
                            
                            # Store in session state
                            st.session_state.X_train = X_train
                            st.session_state.X_test = X_test
                            st.session_state.y_train = y_train
                            st.session_state.y_test = y_test
                            st.session_state.selected_features = selected_features
                            
                            # Store original versions for prediction reference
                            if hasattr(X_train, 'columns'):
                                st.session_state.X_train_original = X_train.copy()
                                st.session_state.X_test_original = X_test.copy()
                            
                            # Display processed data info
                            st.markdown('<div class="success-box">', unsafe_allow_html=True)
                            st.success(" Data processed successfully!")
                            
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Problem Type", problem_type.upper())
                            with col2:
                                st.metric("Training Samples", f"{len(X_train):,}")
                            with col3:
                                st.metric("Testing Samples", f"{len(X_test):,}")
                            with col4:
                                st.metric("Features", len(selected_features))
                            
                            if problem_type == 'classification':
                                unique_classes = len(np.unique(y_train))
                                st.info(f"📊 Target has {unique_classes} unique classes")
                            
                            st.markdown('</div>', unsafe_allow_html=True)
                            
                        except Exception as e:
                            st.error(f"Error splitting data: {str(e)}")
    else:
        st.info(" Please upload a CSV file to get started")
        
        # Sample data option
        with st.expander("Try with sample data"):
            sample_type = st.selectbox("Sample data type", ["Classification", "Regression"])
            
            if st.button("Generate Sample Data"):
                if sample_type == "Classification":
                    from sklearn.datasets import make_classification
                    X, y = make_classification(
                        n_samples=1000,
                        n_features=10,
                        n_classes=3,
                        n_clusters_per_class=1,
                        random_state=42
                    )
                    feature_names = [f'feature_{i}' for i in range(10)]
                    target_name = 'target'
                else:
                    from sklearn.datasets import make_regression
                    X, y = make_regression(
                        n_samples=1000,
                        n_features=10,
                        noise=10,
                        random_state=42
                    )
                    feature_names = [f'feature_{i}' for i in range(10)]
                    target_name = 'target'
                
                data = pd.DataFrame(X, columns=feature_names)
                data[target_name] = y
                
                st.session_state.data = data
                st.success(" Sample data generated!")
                st.dataframe(data.head())

# ====================================================
# PAGE 2: MODEL TRAINING
# ====================================================

def page_model_training():
    st.markdown('<h1 class="main-header">🤖 Model Training</h1>', unsafe_allow_html=True)
    
    # Check if data is processed
    if st.session_state.X_train is None:
        st.warning(" Please upload and process data first (Page 1)")
        return
    
    problem_type = st.session_state.problem_type
    
    st.markdown(f"### 📊 Current Problem Type: **{problem_type.upper()}**")
    
    # Model selection
    st.markdown('<h2 class="sub-header"> Select Models to Train</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#####  Supervised Models")
        if problem_type == 'classification':
            supervised_models = {
                'Logistic Regression': st.checkbox("Logistic Regression", value=True),
                'Random Forest': st.checkbox("Random Forest", value=True),
                'Decision Tree': st.checkbox("Decision Tree", value=True),
                'Gradient Boosting': st.checkbox("Gradient Boosting"),
                'K-Nearest Neighbors': st.checkbox("K-Nearest Neighbors (KNN)"),
                'Naive Bayes': st.checkbox("Naive Bayes"),
                'SVM': st.checkbox("Support Vector Machine (SVM)"),
                'Neural Network (MLP)': st.checkbox("Neural Network (MLP)")
            }
        else:
            supervised_models = {
                'Linear Regression': st.checkbox("Linear Regression", value=True),
                'Ridge Regression': st.checkbox("Ridge Regression"),
                'Lasso Regression': st.checkbox("Lasso Regression"),
                'Random Forest Regressor': st.checkbox("Random Forest", value=True),
                'Gradient Boosting Regressor': st.checkbox("Gradient Boosting"),
                'Decision Tree Regressor': st.checkbox("Decision Tree"),
                'K-Nearest Neighbors Regressor': st.checkbox("K-Nearest Neighbors (KNN)"),
                'Neural Network Regressor (MLP)': st.checkbox("Neural Network (MLP)")
            }
    
    with col2:
        st.markdown("#####  Unsupervised Models")
        unsupervised_models = {
            'K-Means Clustering': st.checkbox("K-Means Clustering"),
            'Hierarchical Clustering': st.checkbox("Hierarchical Clustering"),
            'DBSCAN': st.checkbox("DBSCAN Clustering")
        }
    
    # Training options
    st.markdown('<h2 class="sub-header">⚙️ Training Configuration</h2>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        use_gridsearch = st.checkbox(
            "Use GridSearchCV",
            value=False,
            help="Perform hyperparameter tuning for better performance"
        )
    
    with col2:
        cv_folds = st.number_input(
            "CV Folds",
            min_value=2,
            max_value=10,
            value=3,
            help="Number of cross-validation folds"
        )
    
    with col3:
        n_clusters = st.number_input(
            "Number of Clusters",
            min_value=2,
            max_value=20,
            value=3,
            help="For clustering models only"
        )
    
    # Additional options
    with st.expander(" Advanced Training Options"):
        col1, col2 = st.columns(2)
        with col1:
            n_jobs = st.selectbox(
                "Parallel Jobs",
                options=[-1, 1, 2, 4],
                index=0,
                help="Number of CPU cores to use (-1 for all)"
            )
        with col2:
            random_state = st.number_input(
                "Random State",
                min_value=0,
                max_value=1000,
                value=42,
                help="Random seed for reproducibility"
            )
    
    # Train models button
    if st.button(" Train Selected Models", type="primary", use_container_width=True):
        selected_supervised = [name for name, selected in supervised_models.items() if selected]
        selected_unsupervised = [name for name, selected in unsupervised_models.items() if selected]
        all_selected = selected_supervised + selected_unsupervised
        
        if not all_selected:
            st.error("Please select at least one model to train")
            return
        
        # Initialize progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Clear previous models if retraining
        if st.checkbox("Clear previous models", value=False):
            st.session_state.models = {}
            st.session_state.metrics = {}
            st.session_state.feature_importance = {}
        
        # Train supervised models
        trained_count = 0
        total_models = len(all_selected)
        
        for idx, model_name in enumerate(selected_supervised):
            status_text.text(f"Training {model_name}... ({idx+1}/{len(selected_supervised)})")
            
            model, metrics = train_supervised_model(
                model_name,
                st.session_state.X_train,
                st.session_state.y_train,
                st.session_state.X_test,
                st.session_state.y_test,
                use_gridsearch,
                cv_folds
            )
            
            if model is not None:
                st.session_state.models[model_name] = model
                st.session_state.metrics[model_name] = metrics
                
                # Display model card
                with st.expander(f" {model_name}", expanded=False):
                    col1, col2 = st.columns(2)
                    
                    if problem_type == 'classification':
                        with col1:
                            st.metric("Test Accuracy", f"{metrics['test_accuracy']:.4f}")
                            st.metric("Precision", f"{metrics['precision']:.4f}")
                        with col2:
                            st.metric("Recall", f"{metrics['recall']:.4f}")
                            st.metric("F1 Score", f"{metrics['f1_score']:.4f}")
                    else:
                        with col1:
                            st.metric("Test R²", f"{metrics['test_r2']:.4f}")
                            st.metric("Test RMSE", f"{metrics['test_rmse']:.4f}")
                        with col2:
                            st.metric("Train R²", f"{metrics['train_r2']:.4f}")
                            st.metric("Train RMSE", f"{metrics['train_rmse']:.4f}")
                    
                    if 'best_params' in metrics and metrics['best_params']:
                        st.write("**Best Parameters:**", metrics['best_params'])
                    
                    st.write(f"**Training Time:** {metrics.get('training_time', 0):.2f} seconds")
            
            progress_bar.progress((idx + 1) / total_models)
            trained_count += 1
        
        # Train unsupervised models
        for idx, model_name in enumerate(selected_unsupervised):
            status_text.text(f"Training {model_name}... ({idx+1}/{len(selected_unsupervised)})")
            
            model, metrics = train_unsupervised_model(
                model_name,
                st.session_state.X_train,
                n_clusters
            )
            
            if model is not None:
                st.session_state.models[model_name] = model
                st.session_state.metrics[model_name] = metrics
                
                with st.expander(f" {model_name}", expanded=False):
                    col1, col2 = st.columns(2)
                    col1.metric("Silhouette Score", f"{metrics['silhouette_score']:.4f}")
                    col2.metric("Number of Clusters", metrics['n_clusters'])
            
            progress_bar.progress((len(selected_supervised) + idx + 1) / total_models)
            trained_count += 1
        
        status_text.text(f" {trained_count} models trained successfully!")
        progress_bar.empty()
        
        # Display training summary
        if st.session_state.models:
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.subheader(" Training Summary")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Models", len(st.session_state.models))
            with col2:
                if st.session_state.training_times:
                    avg_time = np.mean(list(st.session_state.training_times.values()))
                    st.metric("Avg Training Time", f"{avg_time:.2f}s")
            with col3:
                if problem_type == 'classification':
                    best_acc = 0
                    best_model = ""
                    for model_name, metrics in st.session_state.metrics.items():
                        if 'test_accuracy' in metrics and metrics['test_accuracy'] > best_acc:
                            best_acc = metrics['test_accuracy']
                            best_model = model_name
                    if best_model:
                        st.metric("Best Model", best_model)
                else:
                    best_r2 = -float('inf')
                    best_model = ""
                    for model_name, metrics in st.session_state.metrics.items():
                        if 'test_r2' in metrics and metrics['test_r2'] > best_r2:
                            best_r2 = metrics['test_r2']
                            best_model = model_name
                    if best_model:
                        st.metric("Best Model", best_model)
            
            st.write("**Trained Models:**", list(st.session_state.models.keys()))
            st.markdown('</div>', unsafe_allow_html=True)

# ====================================================
# PAGE 3: PREDICTION
# ====================================================

def page_prediction():
    st.markdown('<h1 class="main-header">🔮 Prediction</h1>', unsafe_allow_html=True)
    
    # Check if models are trained
    if not st.session_state.models:
        st.warning(" Please train models first (Page 2)")
        return
    
    if not st.session_state.selected_features:
        st.warning(" Please process data first (Page 1)")
        return
    
    problem_type = st.session_state.problem_type
    
    # Model selection
    st.subheader(" Select Model for Prediction")
    model_names = list(st.session_state.models.keys())
    selected_model_name = st.selectbox("Choose a model", model_names)
    
    if selected_model_name not in st.session_state.models:
        st.error("Selected model not found in trained models")
        return
    
    selected_model = st.session_state.models[selected_model_name]
    
    # Input method selection
    input_method = st.radio(
        "Input Method",
        ["Manual Input", "Upload CSV", "Use Random Sample"],
        horizontal=True
    )
    
    input_data = None
    
    if input_method == "Manual Input":
        st.subheader(" Input Features")
        
        # Create input fields organized in columns
        input_values = {}
        cols_per_row = 3
        features = st.session_state.selected_features
        
        for i in range(0, len(features), cols_per_row):
            cols = st.columns(cols_per_row)
            for j, col in enumerate(cols):
                idx = i + j
                if idx < len(features):
                    feature = features[idx]
                    with col:
                        # Get statistics from training data
                        try:
                            if hasattr(st.session_state.X_train, 'iloc'):
                                feature_idx = list(st.session_state.X_train.columns).index(feature)
                                min_val = float(st.session_state.X_train.iloc[:, feature_idx].min())
                                max_val = float(st.session_state.X_train.iloc[:, feature_idx].max())
                                mean_val = float(st.session_state.X_train.iloc[:, feature_idx].mean())
                            else:
                                feature_idx = features.index(feature)
                                min_val = float(np.min(st.session_state.X_train[:, feature_idx]))
                                max_val = float(np.max(st.session_state.X_train[:, feature_idx]))
                                mean_val = float(np.mean(st.session_state.X_train[:, feature_idx]))
                        except:
                            min_val = 0
                            max_val = 100
                            mean_val = 50
                        
                        input_values[feature] = st.number_input(
                            f"{feature}",
                            value=float(mean_val),
                            min_value=float(min_val),
                            max_value=float(max_val),
                            step=float((max_val - min_val) / 100),
                            help=f"Range: [{min_val:.2f}, {max_val:.2f}]"
                        )
        
        if input_values:
            input_data = np.array([list(input_values.values())]).reshape(1, -1)
    
    elif input_method == "Upload CSV":
        uploaded_file = st.file_uploader("Upload CSV file with features", type=["csv"])
        if uploaded_file:
            try:
                input_df = pd.read_csv(uploaded_file)
                # Check if we have all the selected features
                missing_features = set(st.session_state.selected_features) - set(input_df.columns)
                if missing_features:
                    st.error(f"Missing features: {missing_features}")
                    # Try to match with original features if available
                    if hasattr(st.session_state, 'original_feature_names'):
                        st.info("Try using these feature names:")
                        st.write(st.session_state.selected_features)
                else:
                    # Ensure columns are in correct order
                    input_df = input_df[st.session_state.selected_features]
                    input_data = input_df.values
                    st.success(f" Loaded {len(input_df)} samples")
                    st.dataframe(input_df.head())
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    else:  # Random Sample
        num_samples = st.slider("Number of samples", 1, 100, 5)
        if st.session_state.X_test is not None:
            sample_size = min(num_samples, len(st.session_state.X_test))
            indices = np.random.choice(len(st.session_state.X_test), sample_size, replace=False)
            
            if hasattr(st.session_state.X_test, 'iloc'):
                input_data = st.session_state.X_test.iloc[indices].values
                sample_df = st.session_state.X_test.iloc[indices].copy()
            else:
                input_data = st.session_state.X_test[indices]
                sample_df = pd.DataFrame(input_data, columns=st.session_state.selected_features)
            
            st.dataframe(sample_df)
    
    # Prediction button
    col1, col2 = st.columns(2)
    
    with col1:
        predict_clicked = st.button("🔮 Make Prediction", type="primary",
                                    use_container_width=True, disabled=input_data is None)
    
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.experimental_rerun()
    
    if predict_clicked and input_data is not None:
        try:
            # Make prediction
            is_clustering = selected_model_name in ['K-Means Clustering', 'Hierarchical Clustering', 'DBSCAN']
            
            if is_clustering:
                if hasattr(selected_model, 'predict'):
                    predictions = selected_model.predict(input_data)
                else:
                    predictions = [0] * len(input_data)
            else:
                predictions = selected_model.predict(input_data)
            
            # Display results
            st.markdown('<div class="success-box">', unsafe_allow_html=True)
            st.subheader("Prediction Results")
            
            if len(predictions) == 1:
                # Single prediction
                if is_clustering:
                    st.metric("Assigned Cluster", int(predictions[0]))
                else:
                    if problem_type == 'classification' and hasattr(st.session_state, 'label_encoder_target'):
                        decoded_pred = st.session_state.label_encoder_target.inverse_transform([predictions[0]])[0]
                        st.metric("Predicted Class", decoded_pred)
                    else:
                        st.metric("Predicted Value", f"{predictions[0]:.4f}")
                
                # Show probabilities if available
                if hasattr(selected_model, 'predict_proba') and not is_clustering:
                    probabilities = selected_model.predict_proba(input_data)[0]
                    st.write("**Class Probabilities:**")
                    for i, prob in enumerate(probabilities):
                        col1, col2 = st.columns([1, 3])
                        with col1:
                            class_label = f"Class {i}"
                            if hasattr(st.session_state, 'label_encoder_target'):
                                try:
                                    class_label = st.session_state.label_encoder_target.inverse_transform([i])[0]
                                except:
                                    pass
                            st.write(f"{class_label}:")
                        with col2:
                            st.progress(float(prob), text=f"{prob:.2%}")
            else:
                # Multiple predictions
                results_df = pd.DataFrame({
                    'Sample': range(1, len(predictions) + 1),
                    'Prediction': predictions
                })
                
                if problem_type == 'classification' and hasattr(st.session_state, 'label_encoder_target'):
                    results_df['Prediction'] = st.session_state.label_encoder_target.inverse_transform(results_df['Prediction'])
                
                st.dataframe(results_df, use_container_width=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Store prediction
            st.session_state.last_prediction = {
                'model': selected_model_name,
                'input': input_data.tolist(),
                'predictions': predictions.tolist()
            }
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

# ====================================================
# PAGE 4: ANALYTICS & EVALUATION (ENHANCED)
# ====================================================

def page_analytics():
    st.markdown('<h1 class="main-header">📊 Analytics & Evaluation</h1>', unsafe_allow_html=True)
    
    # Check if models are trained
    if not st.session_state.models:
        st.warning(" Please train models first (Page 2)")
        return
    
    problem_type = st.session_state.problem_type
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Model Comparison",
        "🎯 Individual Analysis",
        "📊 Performance Dashboard",
        "🧠 Neural Networks",
        "🔍 Advanced Analytics"
    ])
    
    # ==============================================
    # TAB 3: PERFORMANCE DASHBOARD - ENHANCED
    # ==============================================
    with tab3:
        st.subheader("📊 Performance Dashboard")
        
        if not st.session_state.metrics:
            st.warning("No metrics available. Please train models first.")
        else:
            # Create metrics dashboard
            dashboard_data = []
            
            for model_name, metrics in st.session_state.metrics.items():
                if problem_type == 'classification':
                    if 'test_accuracy' in metrics:
                        row = {
                            'Model': model_name,
                            'Type': 'Supervised' if model_name not in ['K-Means Clustering', 'Hierarchical Clustering', 'DBSCAN'] else 'Unsupervised',
                            'Training Accuracy': metrics.get('train_accuracy', 0),
                            'Test Accuracy': metrics.get('test_accuracy', 0),
                            'Precision': metrics.get('precision', 0),
                            'Recall': metrics.get('recall', 0),
                            'F1 Score': metrics.get('f1_score', 0),
                            'Training Time (s)': metrics.get('training_time', 0)
                        }
                        if 'roc_auc' in metrics:
                            row['ROC AUC'] = metrics['roc_auc']
                        if 'pr_auc' in metrics:
                            row['PR AUC'] = metrics['pr_auc']
                        dashboard_data.append(row)
                else:
                    if 'test_r2' in metrics:
                        row = {
                            'Model': model_name,
                            'Type': 'Supervised',
                            'Test R²': metrics.get('test_r2', 0),
                            'Test RMSE': metrics.get('test_rmse', 0),
                            'Train R²': metrics.get('train_r2', 0),
                            'Training Time (s)': metrics.get('training_time', 0)
                        }
                        dashboard_data.append(row)
            
            if dashboard_data:
                dashboard_df = pd.DataFrame(dashboard_data)
                
                # Display evaluation metrics table
                st.markdown("### 📋 Model Evaluation Metrics Table")
                
                if problem_type == 'classification':
                    # Create table with all classification metrics
                    eval_metrics = dashboard_df[dashboard_df['Type'] == 'Supervised'][
                        ['Model', 'Training Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score']
                    ].copy()
                    
                    # Format the metrics
                    for col in ['Training Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score']:
                        eval_metrics[col] = eval_metrics[col].apply(lambda x: f"{x:.4f}")
                    
                    st.dataframe(eval_metrics.set_index('Model'), use_container_width=True)
                else:
                    # Create table with all regression metrics
                    eval_metrics = dashboard_df[dashboard_df['Type'] == 'Supervised'][
                        ['Model', 'Train R²', 'Test R²', 'Test RMSE']
                    ].copy()
                    
                    # Format the metrics
                    for col in ['Train R²', 'Test R²']:
                        eval_metrics[col] = eval_metrics[col].apply(lambda x: f"{x:.4f}")
                    eval_metrics['Test RMSE'] = eval_metrics['Test RMSE'].apply(lambda x: f"{x:.4f}")
                    
                    st.dataframe(eval_metrics.set_index('Model'), use_container_width=True)
                
                # ROC Curves for each model
                if problem_type == 'classification':
                    st.markdown("### 📈 ROC Curves for Each Model")
                    
                    # Filter models that have ROC curve data
                    roc_models = []
                    roc_data = []
                    
                    for model_name in dashboard_df[dashboard_df['Type'] == 'Supervised']['Model']:
                        if model_name in st.session_state.metrics:
                            metrics = st.session_state.metrics[model_name]
                            if 'fpr' in metrics and 'tpr' in metrics and 'roc_auc' in metrics:
                                roc_models.append(model_name)
                                roc_data.append((metrics['fpr'], metrics['tpr'], metrics['roc_auc']))
                    
                    if roc_data:
                        fig_roc = plot_roc_curves_comparison(roc_data, roc_models)
                        st.plotly_chart(fig_roc, use_container_width=True)
                    else:
                        st.info("ROC curves require binary classification models with probability predictions.")
                
                # Precision-Recall Curves for each model
                if problem_type == 'classification':
                    st.markdown("### 📊 Precision-Recall Curves for Each Model")
                    
                    # Filter models that have PR curve data
                    pr_models = []
                    pr_data = []
                    
                    for model_name in dashboard_df[dashboard_df['Type'] == 'Supervised']['Model']:
                        if model_name in st.session_state.metrics:
                            metrics = st.session_state.metrics[model_name]
                            if 'precision_curve' in metrics and 'recall_curve' in metrics and 'pr_auc' in metrics:
                                pr_models.append(model_name)
                                pr_data.append((metrics['precision_curve'], metrics['recall_curve'], metrics['pr_auc']))
                    
                    if pr_data:
                        fig_pr = plot_precision_recall_curves(pr_data, pr_models, st.session_state.y_test)
                        st.plotly_chart(fig_pr, use_container_width=True)
                    else:
                        st.info("Precision-Recall curves require binary classification models with probability predictions.")
                
                # Confusion Matrices for each model
                if problem_type == 'classification':
                    st.markdown("### 🎯 Confusion Matrices for Each Model")
                    
                    # Get supervised classification models
                    supervised_models = dashboard_df[dashboard_df['Type'] == 'Supervised']['Model'].tolist()
                    
                    if supervised_models:
                        # Create subplots
                        n_models = len(supervised_models)
                        cols = min(2, n_models)
                        rows = (n_models + 1) // 2
                        
                        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
                        if n_models > 1:
                            axes = axes.flatten()
                        else:
                            axes = [axes]
                        
                        for idx, model_name in enumerate(supervised_models[:n_models]):
                            if model_name in st.session_state.metrics:
                                metrics = st.session_state.metrics[model_name]
                                if 'predictions' in metrics:
                                    y_pred = metrics['predictions']['test']
                                    cm = confusion_matrix(st.session_state.y_test, y_pred)
                                    
                                    ax = axes[idx]
                                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                                    ax.set_xlabel('Predicted')
                                    ax.set_ylabel('Actual')
                                    ax.set_title(f'{model_name}')
                        
                        # Hide empty subplots
                        for idx in range(n_models, len(axes)):
                            axes[idx].set_visible(False)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                
                # Interactive visualization
                st.markdown("### 📈 Interactive Visualization")
                
                if problem_type == 'classification':
                    available_metrics = ['Training Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score']
                    if any('ROC AUC' in row for row in dashboard_data):
                        available_metrics.append('ROC AUC')
                else:
                    available_metrics = ['Test R²', 'Test RMSE', 'Train R²']
                
                selected_metrics = st.multiselect(
                    "Select metrics to visualize:",
                    options=available_metrics,
                    default=available_metrics[:min(3, len(available_metrics))]
                )
                
                if selected_metrics:
                    # Filter to supervised models only for consistent comparison
                    supervised_df = dashboard_df[dashboard_df['Type'] == 'Supervised']
                    
                    if not supervised_df.empty:
                        fig = go.Figure()
                        
                        for metric in selected_metrics:
                            if metric in supervised_df.columns:
                                fig.add_trace(go.Bar(
                                    name=metric,
                                    x=supervised_df['Model'],
                                    y=supervised_df[metric],
                                    text=supervised_df[metric].round(3),
                                    textposition='auto'
                                ))
                        
                        fig.update_layout(
                            title='Model Performance Comparison',
                            barmode='group',
                            height=500,
                            xaxis_tickangle=-45,
                            yaxis_title='Score',
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="right",
                                x=1
                            )
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
    
    # ==============================================
    # TAB 2: INDIVIDUAL MODEL ANALYSIS - ENHANCED
    # ==============================================
    with tab2:
        st.subheader(" Individual Model Deep Analysis")
        
        # Model selection
        available_models = list(st.session_state.models.keys())
        selected_model = st.selectbox(
            "Select a model for detailed analysis:",
            options=available_models,
            help="Choose one model to see detailed analysis"
        )
        
        if selected_model and selected_model in st.session_state.metrics:
            metrics = st.session_state.metrics[selected_model]
            model = st.session_state.models[selected_model]
            
            is_clustering = selected_model in ['K-Means Clustering', 'Hierarchical Clustering', 'DBSCAN']
            
            if not is_clustering:
                # Display comprehensive metrics table
                st.markdown("###  Comprehensive Evaluation Metrics")
                
                if problem_type == 'classification':
                    # Create metrics table
                    metrics_table = pd.DataFrame({
                        'Metric': ['Training Accuracy', 'Test Accuracy', 'Precision', 'Recall', 'F1 Score'],
                        'Value': [
                            metrics.get('train_accuracy', 0),
                            metrics.get('test_accuracy', 0),
                            metrics.get('precision', 0),
                            metrics.get('recall', 0),
                            metrics.get('f1_score', 0)
                        ]
                    })
                    
                    # Add ROC AUC if available
                    if 'roc_auc' in metrics:
                        metrics_table = pd.concat([
                            metrics_table,
                            pd.DataFrame({
                                'Metric': ['ROC AUC', 'PR AUC'],
                                'Value': [metrics.get('roc_auc', 0), metrics.get('pr_auc', 0)]
                            })
                        ], ignore_index=True)
                    
                    # Format values
                    metrics_table['Value'] = metrics_table['Value'].apply(lambda x: f"{x:.4f}")
                    
                else:
                    # Create metrics table for regression
                    metrics_table = pd.DataFrame({
                        'Metric': ['Train R²', 'Test R²', 'Train RMSE', 'Test RMSE', 'Train MAE', 'Test MAE'],
                        'Value': [
                            metrics.get('train_r2', 0),
                            metrics.get('test_r2', 0),
                            metrics.get('train_rmse', 0),
                            metrics.get('test_rmse', 0),
                            metrics.get('train_mae', 0),
                            metrics.get('test_mae', 0)
                        ]
                    })
                    
                    # Format values
                    def format_metric(val):
                        if 'R²' in val['Metric']:
                            return f"{val['Value']:.4f}"
                        else:
                            return f"{val['Value']:.4f}"
                    
                    metrics_table['Value'] = metrics_table.apply(format_metric, axis=1)
                
                # Display the table
                st.dataframe(metrics_table.set_index('Metric'), use_container_width=True)
                
                # Cross-validation scores
                if 'cv_mean' in metrics:
                    st.markdown("###  Cross-Validation Results")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("CV Mean Score", f"{metrics.get('cv_mean', 0):.4f}")
                    with col2:
                        st.metric("CV Std Dev", f"{metrics.get('cv_std', 0):.4f}")
                
                # Model parameters
                st.markdown("###  Model Parameters")
                if hasattr(model, 'get_params'):
                    with st.expander("View All Parameters"):
                        params = model.get_params()
                        param_df = pd.DataFrame(list(params.items()), columns=['Parameter', 'Value'])
                        st.dataframe(param_df.set_index('Parameter'), use_container_width=True)
                
                # Best parameters from grid search
                if 'best_params' in metrics and metrics['best_params']:
                    st.markdown("###  Best Parameters (GridSearch)")
                    best_params_df = pd.DataFrame(list(metrics['best_params'].items()), columns=['Parameter', 'Value'])
                    st.dataframe(best_params_df.set_index('Parameter'), use_container_width=True)
                
                # Classification report for classification models
                if problem_type == 'classification' and 'predictions' in metrics:
                    st.markdown("###  Detailed Classification Report")
                    with st.expander("View Classification Report"):
                        y_pred = metrics['predictions']['test']
                        report = classification_report(st.session_state.y_test, y_pred, output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
                
                # Feature importance for tree-based models
                if selected_model in st.session_state.feature_importance:
                    st.markdown("###  Feature Importance")
                    with st.expander("View Feature Importance"):
                        importance_df = st.session_state.feature_importance[selected_model]
                        
                        # Display top features
                        top_n = min(15, len(importance_df))
                        top_features = importance_df.head(top_n)
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        y_pos = np.arange(len(top_features))
                        ax.barh(y_pos, top_features['importance'])
                        ax.set_yticks(y_pos)
                        ax.set_yticklabels(top_features['feature'])
                        ax.invert_yaxis()
                        ax.set_xlabel('Importance')
                        ax.set_title(f'Top {top_n} Feature Importances - {selected_model}')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                        
                        # Display as table
                        st.dataframe(top_features, use_container_width=True)
                
                # Individual ROC and PR curves
                if problem_type == 'classification' and 'fpr' in metrics and 'tpr' in metrics:
                    st.markdown("###  ROC Curve")
                    fig_roc_ind = go.Figure()
                    fig_roc_ind.add_trace(go.Scatter(
                        x=metrics['fpr'],
                        y=metrics['tpr'],
                        mode='lines',
                        name=f'{selected_model} (AUC = {metrics.get("roc_auc", 0):.3f})',
                        line=dict(width=3)
                    ))
                    fig_roc_ind.add_trace(go.Scatter(
                        x=[0, 1], y=[0, 1],
                        mode='lines',
                        name='Random',
                        line=dict(color='black', width=2, dash='dash')
                    ))
                    fig_roc_ind.update_layout(
                        title=f'ROC Curve - {selected_model}',
                        xaxis_title='False Positive Rate',
                        yaxis_title='True Positive Rate',
                        height=400
                    )
                    st.plotly_chart(fig_roc_ind, use_container_width=True)
                
                if problem_type == 'classification' and 'precision_curve' in metrics and 'recall_curve' in metrics:
                    st.markdown("### 📊 Precision-Recall Curve")
                    fig_pr_ind = go.Figure()
                    fig_pr_ind.add_trace(go.Scatter(
                        x=metrics['recall_curve'],
                        y=metrics['precision_curve'],
                        mode='lines',
                        name=f'{selected_model} (AUC = {metrics.get("pr_auc", 0):.3f})',
                        line=dict(width=3)
                    ))
                    baseline = np.mean(st.session_state.y_test)
                    fig_pr_ind.add_trace(go.Scatter(
                        x=[0, 1], y=[baseline, baseline],
                        mode='lines',
                        name=f'Baseline ({baseline:.3f})',
                        line=dict(color='black', width=2, dash='dash')
                    ))
                    fig_pr_ind.update_layout(
                        title=f'Precision-Recall Curve - {selected_model}',
                        xaxis_title='Recall',
                        yaxis_title='Precision',
                        height=400
                    )
                    st.plotly_chart(fig_pr_ind, use_container_width=True)
                
                # Confusion matrix for individual model
                if problem_type == 'classification' and 'predictions' in metrics:
                    st.markdown("###  Confusion Matrix")
                    y_pred = metrics['predictions']['test']
                    cm = confusion_matrix(st.session_state.y_test, y_pred)
                    
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                    ax.set_xlabel('Predicted')
                    ax.set_ylabel('Actual')
                    ax.set_title(f'Confusion Matrix - {selected_model}')
                    st.pyplot(fig)
                    plt.close(fig)
    
    # ==============================================
    # TAB 1: MODEL COMPARISON - ENHANCED
    # ==============================================
    with tab1:
        st.subheader("📊 Compare Multiple Models")
        
        # Filter supervised models
        supervised_models = [m for m in st.session_state.models.keys()
                           if m not in ['K-Means Clustering', 'Hierarchical Clustering', 'DBSCAN']]
        
        if len(supervised_models) < 2:
            st.warning(" Need at least 2 supervised models for comparison")
        else:
            # Model selection
            selected_models = st.multiselect(
                "Select models to compare:",
                options=supervised_models,
                default=supervised_models[:min(4, len(supervised_models))],
                help="Choose 2-5 models for detailed comparison"
            )
            
            if len(selected_models) >= 2:
                # Comparison button
                if st.button(" Generate Comparison Report", type="primary"):
                    with st.spinner("Generating comprehensive comparison..."):
                        
                        # ==============================================
                        # 1. PERFORMANCE METRICS TABLE
                        # ==============================================
                        st.markdown("### 📋 Model Evaluation Metrics Table")
                        
                        # Create comparison table
                        comparison_df = create_model_comparison_table(selected_models)
                        
                        if not comparison_df.empty:
                            # Display with highlighting
                            def highlight_max(s):
                                is_max = s == s.max()
                                return ['background-color: #90EE90' if v else '' for v in is_max]
                            
                            # Convert to styled DataFrame
                            styled_df = comparison_df.style.apply(highlight_max, axis=0)
                            
                            # Display the table
                            st.dataframe(styled_df, use_container_width=True)
                            
                            # ==============================================
                            # 2. ROC CURVES COMPARISON
                            # ==============================================
                            if problem_type == 'classification':
                                st.markdown("###  ROC Curves Comparison")
                                
                                # Collect ROC data
                                roc_data = []
                                valid_models = []
                                
                                for model_name in selected_models:
                                    if (model_name in st.session_state.models and
                                        model_name in st.session_state.metrics):
                                        metrics = st.session_state.metrics[model_name]
                                        
                                        if 'fpr' in metrics and 'tpr' in metrics and 'roc_auc' in metrics:
                                            roc_data.append((metrics['fpr'], metrics['tpr'], metrics['roc_auc']))
                                            valid_models.append(model_name)
                                
                                if len(roc_data) >= 2:
                                    fig_roc = plot_roc_curves_comparison(roc_data, valid_models)
                                    st.plotly_chart(fig_roc, use_container_width=True)
                                else:
                                    st.info("ROC curves require binary classification models with probability predictions")
                            
                            # ==============================================
                            # 3. PRECISION-RECALL CURVES COMPARISON
                            # ==============================================
                            if problem_type == 'classification':
                                st.markdown("### 📊 Precision-Recall Curves Comparison")
                                
                                pr_data = []
                                valid_models = []
                                
                                for model_name in selected_models:
                                    if (model_name in st.session_state.models and
                                        model_name in st.session_state.metrics):
                                        metrics = st.session_state.metrics[model_name]
                                        
                                        if ('precision_curve' in metrics and 'recall_curve' in metrics and
                                            'pr_auc' in metrics):
                                            pr_data.append((metrics['precision_curve'], metrics['recall_curve'], metrics['pr_auc']))
                                            valid_models.append(model_name)
                                
                                if len(pr_data) >= 2:
                                    fig_pr = plot_precision_recall_curves(pr_data, valid_models, st.session_state.y_test)
                                    st.plotly_chart(fig_pr, use_container_width=True)
                            
                            # ==============================================
                            # 4. CONFUSION MATRICES COMPARISON
                            # ==============================================
                            if problem_type == 'classification':
                                st.markdown("###  Confusion Matrices Comparison")
                                
                                n_models = len(selected_models)
                                cols = min(2, n_models)
                                rows = (n_models + 1) // 2
                                
                                fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
                                if n_models > 1:
                                    axes = axes.flatten()
                                else:
                                    axes = [axes]
                                
                                for idx, model_name in enumerate(selected_models[:n_models]):
                                    if model_name in st.session_state.metrics:
                                        metrics = st.session_state.metrics[model_name]
                                        if 'predictions' in metrics:
                                            y_pred = metrics['predictions']['test']
                                            cm = confusion_matrix(st.session_state.y_test, y_pred)
                                            
                                            ax = axes[idx]
                                            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                                            ax.set_xlabel('Predicted')
                                            ax.set_ylabel('Actual')
                                            ax.set_title(f'{model_name}')
                                
                                # Hide empty subplots
                                for idx in range(n_models, len(axes)):
                                    axes[idx].set_visible(False)
                                
                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close(fig)
                            
                            # ==============================================
                            # 5. PERFORMANCE COMPARISON CHART
                            # ==============================================
                            st.markdown("###  Performance Comparison Chart")
                            
                            # Prepare metrics for comparison
                            if problem_type == 'classification':
                                metric_cols = ['Test Accuracy', 'Precision', 'Recall', 'F1 Score']
                                if any('ROC AUC' in str(col) for col in comparison_df.columns):
                                    metric_cols.append('ROC AUC')
                                if any('PR AUC' in str(col) for col in comparison_df.columns):
                                    metric_cols.append('PR AUC')
                            else:
                                metric_cols = ['Test R²', 'Test RMSE', 'Train R²']
                            
                            # Filter available metrics
                            available_metrics = [m for m in metric_cols if m in comparison_df.columns]
                            
                            if available_metrics:
                                # Convert string metrics to numeric for plotting
                                metrics_for_chart = comparison_df[available_metrics].apply(pd.to_numeric, errors='coerce')
                                fig_perf = plot_performance_comparison(metrics_for_chart, available_metrics)
                                st.plotly_chart(fig_perf, use_container_width=True)
                            
                            # ==============================================
                            # 6. FEATURE IMPORTANCE COMPARISON
                            # ==============================================
                            st.markdown("###  Feature Importance Comparison")
                            
                            # Collect feature importance data
                            importance_dict = {}
                            for model_name in selected_models:
                                if model_name in st.session_state.feature_importance:
                                    importance_dict[model_name] = st.session_state.feature_importance[model_name]
                            
                            if importance_dict:
                                fig_importance = plot_feature_importance_comparison(importance_dict, top_n=10)
                                if fig_importance:
                                    st.plotly_chart(fig_importance, use_container_width=True)
                            
                            # ==============================================
                            # 7. TRAINING TIME COMPARISON
                            # ==============================================
                            st.markdown("###  Training Time Comparison")
                            
                            training_times = []
                            model_names = []
                            for model_name in selected_models:
                                if model_name in st.session_state.metrics:
                                    training_time = st.session_state.metrics[model_name].get('training_time', 0)
                                    training_times.append(training_time)
                                    model_names.append(model_name)
                            
                            if training_times:
                                fig_time = go.Figure(data=[
                                    go.Bar(
                                        x=model_names,
                                        y=training_times,
                                        text=[f'{t:.2f}s' for t in training_times],
                                        textposition='auto',
                                        marker_color='lightblue'
                                    )
                                ])
                                
                                fig_time.update_layout(
                                    title='Training Time Comparison',
                                    xaxis_title='Model',
                                    yaxis_title='Time (seconds)',
                                    height=400
                                )
                                
                                st.plotly_chart(fig_time, use_container_width=True)

# ====================================================
# PAGE 5: EXPORT REPORTS
# ====================================================

def page_export():
    st.markdown('<h1 class="main-header"> Export Reports</h1>', unsafe_allow_html=True)
    
    # Check if models are trained
    if not st.session_state.models:
        st.warning(" Please train models first (Page 2)")
        return
    
    # Export options
    st.subheader(" Export Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        export_format = st.selectbox(
            "Select Export Format",
            options=["CSV", "Excel", "HTML Report", "Pickle Model", "JSON"]
        )
    
    with col2:
        if export_format == "Pickle Model":
            model_names = list(st.session_state.models.keys())
            selected_model = st.selectbox("Select Model to Export", model_names)
            export_content = ["Model"]
        else:
            export_content = st.multiselect(
                "Select Content to Export",
                options=["Dataset Summary", "Model Configurations", "Evaluation Metrics",
                        "Predictions", "Feature Importance", "Training Times"],
                default=["Dataset Summary", "Evaluation Metrics"]
            )
    
    # Generate report button
    if st.button(" Generate Export", type="primary", use_container_width=True):
        with st.spinner("Generating export..."):
            
            if export_format == "Pickle Model":
                # Export single model
                if selected_model in st.session_state.models:
                    model = st.session_state.models[selected_model]
                    model_bytes = joblib.dumps(model)
                    
                    st.success(f" Model '{selected_model}' ready for download!")
                    
                    st.download_button(
                        label=f"Download {selected_model}.pkl",
                        data=model_bytes,
                        file_name=f"{selected_model.replace(' ', '_')}.pkl",
                        mime="application/octet-stream"
                    )
            
            else:
                # Prepare data for export
                report_data = {}
                
                if "Dataset Summary" in export_content and st.session_state.data is not None:
                    report_data['dataset'] = {
                        'rows': st.session_state.data.shape[0],
                        'columns': st.session_state.data.shape[1],
                        'features': st.session_state.selected_features,
                        'target': st.session_state.target_name,
                        'problem_type': st.session_state.problem_type
                    }
                
                if "Model Configurations" in export_content:
                    model_configs = {}
                    for model_name, model in st.session_state.models.items():
                        if hasattr(model, 'get_params'):
                            model_configs[model_name] = model.get_params()
                    report_data['model_configs'] = model_configs
                
                if "Evaluation Metrics" in export_content:
                    report_data['metrics'] = st.session_state.metrics
                
                if "Training Times" in export_content:
                    report_data['training_times'] = st.session_state.training_times
                
                if "Feature Importance" in export_content and st.session_state.feature_importance:
                    report_data['feature_importance'] = {}
                    for model_name, importance_df in st.session_state.feature_importance.items():
                        report_data['feature_importance'][model_name] = importance_df.to_dict('records')
                
                if "Predictions" in export_content and st.session_state.metrics:
                    predictions_data = {}
                    for model_name, metrics in st.session_state.metrics.items():
                        if 'predictions' in metrics:
                            predictions_data[model_name] = {
                                'test': metrics['predictions']['test'].tolist() if hasattr(metrics['predictions']['test'], 'tolist') else metrics['predictions']['test'],
                                'train': metrics['predictions']['train'].tolist() if hasattr(metrics['predictions']['train'], 'tolist') else metrics['predictions']['train']
                            }
                    report_data['predictions'] = predictions_data
                
                # Export based on format
                if export_format == "CSV":
                    # Create CSV files for each section
                    import tempfile
                    import zipfile
                    import os
                    
                    with tempfile.TemporaryDirectory() as tmpdir:
                        zip_buffer = BytesIO()
                        
                        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                            for section, data in report_data.items():
                                if isinstance(data, dict):
                                    # Convert to DataFrame
                                    if section == 'dataset':
                                        df = pd.DataFrame([data])
                                    elif section == 'metrics':
                                        rows = []
                                        for model_name, metrics in data.items():
                                            for metric_name, metric_value in metrics.items():
                                                if metric_name not in ['predictions', 'probabilities', 'best_params', 'fpr', 'tpr', 'precision_curve', 'recall_curve']:
                                                    rows.append({
                                                        'model': model_name,
                                                        'metric': metric_name,
                                                        'value': str(metric_value)
                                                    })
                                        df = pd.DataFrame(rows)
                                    elif section == 'feature_importance':
                                        for model_name, importance_list in data.items():
                                            df = pd.DataFrame(importance_list)
                                            csv_content = df.to_csv(index=False)
                                            zip_file.writestr(f'feature_importance_{model_name}.csv', csv_content)
                                        continue
                                    else:
                                        # Convert nested dict to rows
                                        rows = []
                                        for key, value in data.items():
                                            if isinstance(value, dict):
                                                for subkey, subvalue in value.items():
                                                    rows.append({'key': key, 'subkey': subkey, 'value': str(subvalue)})
                                            else:
                                                rows.append({'key': key, 'value': str(value)})
                                        df = pd.DataFrame(rows)
                                    
                                    csv_content = df.to_csv(index=False)
                                    zip_file.writestr(f'{section}.csv', csv_content)
                        
                        zip_buffer.seek(0)
                        
                        st.success("CSV files zipped successfully!")
                        st.download_button(
                            label="Download All CSV Files (ZIP)",
                            data=zip_buffer,
                            file_name=f"ml_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                            mime="application/zip"
                        )
                
                elif export_format == "Excel":
                    # Create Excel workbook
                    output = BytesIO()
                    with pd.ExcelWriter(output, engine='openpyxl') as writer:
                        
                        # Dataset summary
                        if 'dataset' in report_data:
                            summary_df = pd.DataFrame([report_data['dataset']])
                            summary_df.to_excel(writer, sheet_name='Dataset', index=False)
                        
                        # Model metrics
                        if 'metrics' in report_data:
                            metrics_rows = []
                            for model_name, metrics in report_data['metrics'].items():
                                if st.session_state.problem_type == 'classification' and 'test_accuracy' in metrics:
                                    row = {'Model': model_name}
                                    row.update({k: v for k, v in metrics.items()
                                              if k not in ['predictions', 'probabilities', 'best_params', 'fpr', 'tpr', 'precision_curve', 'recall_curve']})
                                    metrics_rows.append(row)
                                elif st.session_state.problem_type == 'regression' and 'test_r2' in metrics:
                                    row = {'Model': model_name}
                                    row.update({k: v for k, v in metrics.items()
                                              if k not in ['predictions', 'probabilities', 'best_params', 'fpr', 'tpr', 'precision_curve', 'recall_curve']})
                                    metrics_rows.append(row)
                            
                            if metrics_rows:
                                metrics_df = pd.DataFrame(metrics_rows)
                                metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
                        
                        # Feature importance
                        if 'feature_importance' in report_data:
                            for model_name, importance_list in report_data['feature_importance'].items():
                                if importance_list:
                                    imp_df = pd.DataFrame(importance_list)
                                    sheet_name = f"{model_name[:25]}_Features"
                                    imp_df.to_excel(writer, sheet_name=sheet_name, index=False)
                        
                        # Training times
                        if 'training_times' in report_data:
                            times_df = pd.DataFrame(list(report_data['training_times'].items()),
                                                   columns=['Model', 'Training_Time'])
                            times_df.to_excel(writer, sheet_name='Training_Times', index=False)
                    
                    output.seek(0)
                    
                    st.success("Excel report generated!")
                    st.download_button(
                        label="Download Excel Report",
                        data=output,
                        file_name=f"ml_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                
                elif export_format == "JSON":
                    # Convert to JSON
                    import json
                    
                    # Convert numpy types to Python types
                    def convert_to_serializable(obj):
                        if isinstance(obj, (np.integer, np.floating)):
                            return float(obj)
                        elif isinstance(obj, np.ndarray):
                            return obj.tolist()
                        elif isinstance(obj, pd.DataFrame):
                            return obj.to_dict('records')
                        elif isinstance(obj, pd.Series):
                            return obj.tolist()
                        return obj
                    
                    # Recursively convert
                    def make_serializable(data):
                        if isinstance(data, dict):
                            return {k: make_serializable(v) for k, v in data.items()}
                        elif isinstance(data, list):
                            return [make_serializable(v) for v in data]
                        else:
                            return convert_to_serializable(data)
                    
                    serializable_data = make_serializable(report_data)
                    json_content = json.dumps(serializable_data, indent=2)
                    
                    st.success("JSON report generated!")
                    st.download_button(
                        label="Download JSON Report",
                        data=json_content,
                        file_name=f"ml_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        mime="application/json"
                    )
                
                elif export_format == "HTML Report":
                    # Generate HTML report
                    html_content = f"""
                    <!DOCTYPE html>
                    <html>
                    <head>
                        <title>Machine Learning Report</title>
                        <style>
                            body {{ font-family: Arial, sans-serif; margin: 40px; }}
                            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                                    color: white; padding: 30px; border-radius: 10px; text-align: center; }}
                            .section {{ margin: 30px 0; padding: 20px; background: #f8f9fa; border-radius: 10px; }}
                            table {{ width: 100%; border-collapse: collapse; }}
                            th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
                            th {{ background-color: #4CAF50; color: white; }}
                            .metric {{ display: inline-block; margin: 10px; padding: 15px; background: white; 
                                    border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
                        </style>
                    </head>
                    <body>
                        <div class="header">
                            <h1>🤖 Machine Learning Analysis Report</h1>
                            <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                        </div>
                        
                        <div class="section">
                            <h2> Dataset Summary</h2>
                            <p><strong>Problem Type:</strong> {st.session_state.problem_type.upper()}</p>
                            <p><strong>Target Variable:</strong> {st.session_state.target_name}</p>
                            <p><strong>Features:</strong> {len(st.session_state.selected_features)}</p>
                        </div>
                        
                        <div class="section">
                            <h2> Model Performance</h2>
                            <table>
                                <tr>
                                    <th>Model</th>
                                    <th>Test Accuracy/R²</th>
                                    <th>Precision</th>
                                    <th>Recall</th>
                                    <th>F1 Score</th>
                                    <th>Training Time</th>
                                </tr>
                    """
                    
                    # Add model rows
                    for model_name, metrics in st.session_state.metrics.items():
                        if st.session_state.problem_type == 'classification':
                            html_content += f"""
                            <tr>
                                <td>{model_name}</td>
                                <td>{metrics.get('test_accuracy', 0):.4f}</td>
                                <td>{metrics.get('precision', 0):.4f}</td>
                                <td>{metrics.get('recall', 0):.4f}</td>
                                <td>{metrics.get('f1_score', 0):.4f}</td>
                                <td>{metrics.get('training_time', 0):.2f}s</td>
                            </tr>
                            """
                        else:
                            html_content += f"""
                            <tr>
                                <td>{model_name}</td>
                                <td>{metrics.get('test_r2', 0):.4f}</td>
                                <td>-</td>
                                <td>-</td>
                                <td>-</td>
                                <td>{metrics.get('training_time', 0):.2f}s</td>
                            </tr>
                            """
                    
                    html_content += """
                            </table>
                        </div>
                        
                        <div class="section">
                            <h2> Best Model</h2>
                    """
                    
                    # Find best model
                    if st.session_state.problem_type == 'classification':
                        best_model = max(st.session_state.metrics.items(),
                                        key=lambda x: x[1].get('test_accuracy', 0))
                    else:
                        best_model = max(st.session_state.metrics.items(),
                                        key=lambda x: x[1].get('test_r2', 0))
                    
                    html_content += f"""
                            <p><strong>Model:</strong> {best_model[0]}</p>
                            <p><strong>Performance:</strong> {best_model[1].get('test_accuracy' if st.session_state.problem_type == 'classification' else 'test_r2', 0):.4f}</p>
                        </div>
                        
                        <div class="section">
                            <h2> Recommendations</h2>
                            <ul>
                                <li>Consider hyperparameter tuning for better performance</li>
                                <li>Try ensemble methods to combine model strengths</li>
                                <li>Collect more data if performance is low</li>
                                <li>Consider feature engineering for better representations</li>
                            </ul>
                        </div>
                    </body>
                    </html>
                    """
                    
                    st.success("HTML report generated!")
                    st.download_button(
                        label="Download HTML Report",
                        data=html_content,
                        file_name=f"ml_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html",
                        mime="text/html"
                    )

# ====================================================
# MAIN APPLICATION
# ====================================================

def main():
    # Sidebar navigation
    with st.sidebar:
        st.image("https://cdn-icons-png.flaticon.com/512/2103/2103655.png", width=100)
        st.title("🤖 Advanced ML Pipeline")
        st.markdown("---")
        
        # Navigation
        page = st.radio(
            "Navigate to:",
            [
                "📁 Upload & Data Preparation",
                "🤖 Model Training",
                "🔮 Prediction",
                "📊 Analytics & Evaluation",
                "📤 Export Reports"
            ]
        )
        
        st.markdown("---")
        
        # Status panel
        st.subheader(" Current Status")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.session_state.data is not None:
                st.success(" Data Loaded")
            else:
                st.warning(" No Data")
        
        with col2:
            if st.session_state.X_train is not None:
                st.success(" Data Processed")
            else:
                st.warning(" Not Processed")
        
        if st.session_state.models:
            st.info(f" Models: {len(st.session_state.models)}")
        
        if st.session_state.problem_type:
            st.info(f" Type: {st.session_state.problem_type.upper()}")
        
        st.markdown("---")
        
        # Quick actions
        st.subheader(" Quick Actions")
        
        if st.button(" Clear Session", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        
        if st.button(" View Session Info", use_container_width=True):
            session_info = {
                'Data Loaded': st.session_state.data is not None,
                'Data Processed': st.session_state.X_train is not None,
                'Models Trained': len(st.session_state.models),
                'Problem Type': st.session_state.problem_type,
                'Selected Features': len(st.session_state.selected_features) if st.session_state.selected_features else 0
            }
            st.json(session_info)
        
        st.markdown("---")
        
        # App info
        st.caption("Made with Streamlit")
        st.caption("v2.0 - Enhanced Analytics & Neural Networks")

    # Page routing
    if page == "📁 Upload & Data Preparation":
        page_upload_data()
    elif page == "🤖 Model Training":
        page_model_training()
    elif page == "🔮 Prediction":
        page_prediction()
    elif page == "📊 Analytics & Evaluation":
        page_analytics()
    elif page == "📤 Export Reports":
        page_export()

if __name__ == "__main__":
    main()

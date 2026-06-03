import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def handle_missing_values(df):
    """Fill missing values in dataset: numeric with median, categorical with mode."""
    df_clean = df.copy()
    
    # Fill numeric
    num_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
            
    # Fill categorical
    cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
            
    return df_clean

def remove_outliers(df, target_col='lead_time'):
    """Remove extreme outliers from training data using the IQR method on target variable."""
    df_clean = df.copy()
    
    Q1 = df_clean[target_col].quantile(0.25)
    Q3 = df_clean[target_col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Filter within bounds, but keep at least 0
    lower_bound = max(0, lower_bound)
    
    df_filtered = df_clean[(df_clean[target_col] >= lower_bound) & (df_clean[target_col] <= upper_bound)]
    print(f"Outlier removal: reduced rows from {len(df)} to {len(df_filtered)}")
    return df_filtered

def get_preprocessor(categorical_features, numerical_features):
    """Build scikit-learn ColumnTransformer for categorical and numerical features."""
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor

def prepare_data_for_modeling(df_feat, target_col='lead_time'):
    """Prepare features and target, perform outlier removal (on train set), and return train/test split."""
    
    # Define features required for ML models
    feature_cols = [
        'Product Name', 'Division', 'Ship Mode', 'Region', 
        'estimated_distance', 'Units', 'Sales', 'Gross Profit', 'Cost', 'Factory'
    ]
    
    # Remove rows with null targets
    df_model = df_feat.dropna(subset=[target_col]).copy()
    
    # Train-test split first (to prevent data leakage during outlier removal)
    train_df, test_df = train_test_split(df_model, test_size=0.2, random_state=42)
    
    # Clean training outliers
    train_df = remove_outliers(train_df, target_col=target_col)
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    # Features lists
    categorical_features = ['Product Name', 'Division', 'Ship Mode', 'Region', 'Factory']
    numerical_features = ['estimated_distance', 'Units', 'Sales', 'Gross Profit', 'Cost']
    
    return X_train, X_test, y_train, y_test, categorical_features, numerical_features

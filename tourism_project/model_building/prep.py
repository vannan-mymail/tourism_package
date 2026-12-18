import os
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare_data():
    csv_path = 'tourism_project/data/tourism.csv'
    
    # 1. Load dataset
    df = pd.read_csv(csv_path)
    print(f"Loaded dataset from {csv_path} with shape {df.shape}")
    
    # 2. Drop unnecessary / non-predictive columns
    # 'CustomerID' is a unique identifier, and 'Unnamed: 0' is an index column
    cols_to_drop = [col for col in ['Unnamed: 0', 'CustomerID'] if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"Dropped columns: {cols_to_drop}")
    
    # 3. Separate Features (X) and Target (y)
    target_col = 'ProdTaken'
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset!")
        
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 4. Split into Train and Test (80-20 split, stratified on target due to potential imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 5. Save locally as CSV files
    X_train.to_csv('Xtrain.csv', index=False)
    X_test.to_csv('Xtest.csv', index=False)
    y_train.to_csv('ytrain.csv', index=False)
    y_test.to_csv('ytest.csv', index=False)
    
    print("Data split complete.")
    print(f"Train size: {X_train.shape[0]} samples, Test size: {X_test.shape[0]} samples")
    print("Saved local files: Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")

if __name__ == '__main__':
    prepare_data()

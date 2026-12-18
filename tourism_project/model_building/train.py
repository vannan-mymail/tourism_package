import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, recall_score, f1_score

def train_model():
    # 1. Load the splits produced by the preparation script
    X_train = pd.read_csv('Xtrain.csv')
    X_test = pd.read_csv('Xtest.csv')
    y_train = pd.read_csv('ytrain.csv').values.ravel()
    y_test = pd.read_csv('ytest.csv').values.ravel()
    
    print("Splits successfully loaded.")

    # 2. Identify numeric and categorical columns for preprocessing
    # Exclude non-predictive columns from data types if they are still present
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    numeric_cols = X_train.select_dtypes(exclude=['object']).columns.tolist()
    
    # 3. Create preprocessor pipeline
    # Standard scaler for numeric features, OneHotEncoder handling unknown values for categories
    preprocessor = make_column_transformer(
        (StandardScaler(), numeric_cols),
        (OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    )
    
    # 4. Construct complete training pipeline with XGBoost
    # Scale-pos-weight can help if there is a mild target imbalance
    model_pipeline = make_pipeline(
        preprocessor,
        xgb.XGBClassifier(eval_metric='logloss', random_state=42)
    )
    
    # 5. Define a hyperparameter grid for tuning
    # Keys must be prefixed with 'xgbclassifier__' due to the Pipeline design
    param_grid = {
        'xgbclassifier__max_depth': [3, 5, 7],
        'xgbclassifier__n_estimators': [50, 100],
        'xgbclassifier__learning_rate': [0.05, 0.1, 0.2]
    }
    
    print("Starting Grid Search hyperparameter tuning...")
    grid_search = GridSearchCV(
        model_pipeline, 
        param_grid, 
        cv=3, 
        scoring='f1', 
        n_jobs=-1
    )
    
    # 6. Initialize MLflow experiment run
    mlflow.set_experiment("Wellness_Tourism_Experiment")
    with mlflow.start_run():
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        
        # Predict on validation/test set
        y_pred = best_model.predict(X_test)
        
        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Log best parameters and metrics to MLflow
        print("\nLogging parameters and metrics to MLflow...")
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metric("test_accuracy", acc)
        mlflow.log_metric("test_recall", rec)
        mlflow.log_metric("test_f1", f1)
        
        # Log the scikit-learn pipeline model
        mlflow.sklearn.log_model(best_model, artifact_path="model")
        
        # 7. Print local evaluation metrics
        print("\nBest parameters found:", grid_search.best_params_)
        print("\nTest Set Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # 8. Save the best pipeline locally in the deployment folder
        os.makedirs("tourism_project/deployment", exist_ok=True)
        model_save_path = 'tourism_project/deployment/best_model.joblib'
        joblib.dump(best_model, model_save_path)
        print(f"Best model successfully saved to {model_save_path}!")

if __name__ == '__main__':
    train_model()

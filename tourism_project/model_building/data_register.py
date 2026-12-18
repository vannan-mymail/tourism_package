import os
import pandas as pd

def register_dataset():
    csv_path = 'tourism_project/data/tourism.csv'
    
    # 1. Check if the file exists
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at expected path: {csv_path}")
    
    # 2. Load the dataset
    df = pd.read_csv(csv_path)
    print("Dataset successfully loaded.")
    
    # 3. Define the expected columns based on the specifications
    expected_columns = [
        'CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier', 
        'Occupation', 'Gender', 'NumberOfPersonVisiting', 'PreferredPropertyStar', 
        'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar', 
        'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome', 
        'PitchSatisfactionScore', 'ProductPitched', 'NumberOfFollowups', 'DurationOfPitch'
    ]
    
    # 4. Check that columns are present
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        print(f"Warning: The following expected columns are missing: {missing_cols}")
    else:
        print("All expected columns are present in the dataset.")
        
    # 5. Print a short summary of the dataset
    print(f"\n--- Dataset Summary ---")
    print(f"Total Rows: {df.shape[0]}")
    print(f"Total Columns: {df.shape[1]}")
    print("\nData Types and Null Counts:")
    print(df.info())
    
    print("\nFirst 5 rows preview:")
    print(df.head())

if __name__ == '__main__':
    register_dataset()

import pandas as pd
from config import get_config


try:
    # Attempt to load the Parquet file
    df = pd.read_parquet(get_config()["pd.read_parquet"])
    
    if df.empty:
        print("DataFrame is empty. Check if the file contains data.")
        with open("output.txt", "w") as file:
            file.write("DataFrame is empty. Check if the file contains data.\n")
    else:
        print("DataFrame loaded successfully:")
        with open("output.txt", "w") as file:
            file.write("DataFrame loaded successfully:\n")
            file.write("First 10 rows of the DataFrame:\n")
            file.write(df.head(10).to_string())  # Write the first 10 rows to the file
        print(df.head(10))  # Print first 10 rows to the console as well
except Exception as e:
    print("Failed to read Parquet file:")
    print(e)
    with open("output.txt", "w") as file:
        file.write("Failed to read Parquet file:\n")
        file.write(str(e) + "\n")


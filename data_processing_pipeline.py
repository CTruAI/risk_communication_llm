import pandas as pd
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from collections import defaultdict
import math
from math import log
import json
from datetime import datetime


# Compute Canada folder paths:
folder_path = ''
my_data = pd.read_csv('')
output_folder_path = ''

# Model groups to consider (these originate from CC file names, which are in turn HF repository names).

model_prefixes_global = ['Llama_3.1_8B_Instruct',
                         'Mistral_7B_Instruct_v0.2',
                         'Qwen3_4B_Instruct',
			 'Qwen3_32B',
                         'DeepSeek_R1_Distill_Qwen_7B',
                         'Olmo_3_1025_7B',
			 'gemma_3_4b_it',
#                         'gpt_4.1_mini',
                         ]

# Iterate through folder_path, display .csv finds, perform len() & NaN sanity checks

all_files = os.listdir(folder_path)
csv_files = [f for f in all_files if f.endswith('.csv') and f.startswith('df_')]
print(f"Found {len(csv_files)} CSV files in '{folder_path}'")

dfs = {}
for file_name in csv_files:
    df_name = file_name.replace('.csv', '')
    file_path = os.path.join(folder_path, file_name)
    dfs[df_name] = pd.read_csv(file_path)

all_dfs_are_18k = True
for df_name, df_content in dfs.items():
    df_length = len(df_content)
    is_18k = (df_length == 18000)
    if not is_18k:
        all_dfs_are_18k = False

print(f"All 40 DataFrames have exactly 18,000 rows: {all_dfs_are_18k}")


# Merging with distribution dataset.

#my_data = my_data.drop(columns=['prompt']) # Suspicious because I don't know where this came from...

csv_files = [f for f in all_files if f.endswith('.csv') and f.startswith('df_')]
#csv_files = [f for f in all_files if f.endswith('.csv')]
dfs = {}

# Creating Keys.
for csv_file in csv_files:
    file_path = os.path.join(folder_path, csv_file)
    df_temp = pd.read_csv(file_path)

    # New column 'df_origin'
    df_temp['df_origin'] = csv_file

    # Get base name
    df_name = os.path.splitext(csv_file)[0]

    # Extract 'temperature'
    temp_match = re.search(r'temp(\d+\.?\d*)', df_name)
    if temp_match:
        df_temp['temperature'] = temp_match.group(1)
    else:
        df_temp['temperature'] = 'UNKNOWN'

    # Extract 'repetition_number'
    seed_match = re.search(r'seed\d{2}(\d{2})', df_name)
    if seed_match:
        df_temp['repetition_number'] = seed_match.group(1)
    else:
        df_temp['repetition_number'] = 'UNKNOWN'

    # Create 'context' column
    df_temp['context'] = df_temp['key'].apply(lambda x: x.split('_')[0])

    dfs[df_name] = df_temp

# Merge with my_data
merged_dfs_with_my_data = {}

# Loop through each DataFrame
for df_name, df_content in dfs.items():
    merged_df_temp = pd.merge(df_content, my_data, on='key', suffixes=('_df', '_my_data'))
    merged_dfs_with_my_data[df_name] = merged_df_temp

# Display keys of new dictionary
print(f"Created {len(merged_dfs_with_my_data)} new DataFrames after merging with my_data.")

# Function to create universal key
def create_universal_key(row):
    # Extract model name
    model_name_match = re.search(r'df_(.+?)_seed', row['df_origin'])
    model_name = model_name_match.group(1) if model_name_match else 'UNKNOWN_MODEL'

    # Extract temp info
    temp_match = re.search(r'(temp\d+\.?\d*)', row['df_origin'])
    temp_info = temp_match.group(1) if temp_match else  'UNKNOWN_TEMP'

    # Extract dist info
    dist_match = re.search(r'(m\d+\.?\d+_k\d+)', row['dist_key'])
    dist_info = dist_match.group(1) if dist_match else 'UNKNOWN_DIST'

    # Combine parts
    return f"{model_name}_{row['key']}_{temp_info}_{dist_info}"

# Iterate through DataFrames
for df_name, df in merged_dfs_with_my_data.items():
    df['universal_key'] = df.apply(create_universal_key, axis=1)

# Reorder the columns
desired_column_order = ['row_id', 'universal_key', 'm_parameter', 'k_parameter', 'context',
                        'dist_key', 'key', 'temperature', 'repetition_number', 'df_origin',
                        'prompt', 'dist_values', 'raw_output', 'likelihood', 'uncertainty']

for df_name, df in merged_dfs_with_my_data.items():
    existing_columns = [col for col in desired_column_order if col in df.columns]
    merged_dfs_with_my_data[df_name] = df[existing_columns]

# Sanity: print one key
if merged_dfs_with_my_data:
    first_df_name = list(merged_dfs_with_my_data.keys())[0]
    first_df = merged_dfs_with_my_data[first_df_name]
    if 'universal_key' in first_df.columns:
        print(f"First 'universal_key' from '{first_df_name}':\n{first_df['universal_key'].iloc[0]}")
    else:
        print(f"The 'universal_key' column was not found in '{first_df_name}'.")
else:
    print("No merged DataFrames found in 'merged_dfs_with_my_data'.")


# Concatenate all DataFrames
pipeline_df = pd.concat(merged_dfs_with_my_data.values(), ignore_index=True)
print(f"Length of the concatenated DataFrame (pipeline_df): {len(pipeline_df)}")

print(f"Contexts: {pipeline_df['context'].unique()}")
print(f"Rep numbers: {pipeline_df['repetition_number'].unique()}") # CHANGE: make increasing!
print(f"First raw 'universal_key' value: {pipeline_df['universal_key'].iloc[0]}")

# Polishing key
dist_pattern = r'_dist\d+_'
pipeline_df['universal_key'] = pipeline_df['universal_key'].str.replace(dist_pattern, '_', regex=True)
pipeline_df['universal_key'] = pipeline_df.apply(lambda row: f"{row['universal_key']}_rep{row['repetition_number']}", axis=1)
print(f"First polished 'universal_key value:' {pipeline_df['universal_key'].iloc[0]}")

# Creating 'base_key'
pipeline_df['base_key'] = pipeline_df['universal_key'].str.replace(r'_rep\d{2}$', '', regex=True)
print(f"First 'base_key' (consistency) from {pipeline_df['base_key'].iloc[0]}")

def get_model_group_global(base_key, prefixes):
    for prefix in prefixes:
        if base_key.startswith(prefix):
            return prefix
    return 'Other'

pipeline_df['model_group'] = pipeline_df['base_key'].apply(lambda x: get_model_group_global(x, model_prefixes_global))
print(f"Calculating on the following models: {pipeline_df['model_group'].unique()}")

# Sanity check: NaN values in 'likelihood' and 'uncertainty' in pipeline_df
nan_likelihood_uncertainty = pipeline_df[pipeline_df['likelihood'].isna() | pipeline_df['uncertainty'].isna()]

if not nan_likelihood_uncertainty.empty:
    # Get the original df_origin names that contributed to these NaNs
    problematic_origins = nan_likelihood_uncertainty['df_origin'].unique()
    if len(problematic_origins) > 0:
        print("There are original CSV files contain NaN values in 'likelihood' or 'uncertainty' columns after processing!")
        #for origin in problematic_origins:
            #print(f"- {origin}")
    else:
        print("No original CSV files found with NaN values in 'likelihood' or 'uncertainty'.")
    print(f"Total cumulative rows with NaN in 'likelihood' or 'uncertainty' columns: {len(nan_likelihood_uncertainty)}")
    # Save these rows to a CSV for further inspection

    current_date_str = datetime.now().strftime('%Y_%m_%d')
    nan_output_file_name = f'nan_likelihood_uncertainty_report_{current_date_str}.csv'
    nan_output_file_path = os.path.join(output_folder_path, nan_output_file_name)

    # Ensure the output directory exists
    os.makedirs(output_folder_path, exist_ok=True)

    nan_likelihood_uncertainty.to_csv(nan_output_file_path, index=False)
    print(f"Rows with NaN values saved to: {nan_output_file_path}")
else:
    print("Sanity Check: No NaN values found in 'likelihood' or 'uncertainty' columns of pipeline_df.")

# Export pipeline_df to CSV
current_date_str = datetime.now().strftime('%Y_%m_%d_%H%M%S')
pipeline_output_file_name = f'ground_truth_pipeline_df_{current_date_str}.csv'
pipeline_output_file_path = os.path.join(output_folder_path, pipeline_output_file_name)

os.makedirs(output_folder_path, exist_ok=True)
pipeline_df.to_csv(pipeline_output_file_path, index=False)
print(f"Pipeline DataFrame saved to: {pipeline_output_file_path}")

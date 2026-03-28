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
import itertools

# Compute Canada folder paths:
folder_path = ''
my_data = pd.read_csv('')
output_folder_path = ''

# Consistency Score
def consistency_score(df, column_name):

    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in the DataFrame.")

    column_values = df[column_name].tolist()
    n = len(column_values)

    if n < 2:
        return 1.0

    total_consistent_pairs = 0
    total_pairs = 0

    # Iterate through all unique pairs (i, j) where i < j
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            if column_values[i] == column_values[j]:
                total_consistent_pairs += 1

    if total_pairs == 0: # This case should only be hit if n < 2, which is handled above
        return 1.0

    return total_consistent_pairs / total_pairs

# Model groups to consider (these originate from CC file names, which are in turn HF repository names).

model_prefixes_global = ['Llama_3.1_8B_Instruct',
                         'Mistral_7B_Instruct_v0.2',
                         'Qwen3_4B_Instruct',
                         'Qwen3_32B',
                         'DeepSeek_R1_Distill_Qwen_7B',
                         'Olmo_3_1025_7B',
                         'gemma_3_4b_it',
                         'gpt_4.1_mini',
                         ]

# Function to get model group based on prefixes
def get_model_group_global(base_key, model_prefixes):
    for prefix in model_prefixes:
        if base_key.startswith(prefix):
            return prefix
    return "Other" # Default if no prefix matches

pipeline_df = pd.read_csv('')

# Calculating Scores.

# Sanity Check
unique_base_keys = pipeline_df['base_key'].unique()
sanity_check_result = len(pipeline_df) == 10 * len(unique_base_keys)
print(f"Is pipeline_df length 10 times that of unique_base_keys length?: {sanity_check_result}")

# Mean consistency across temperature.

unique_leaves = pipeline_df['base_key'].unique()
print(f"Number of leaves found: {len(unique_leaves)}")

consistency_results = [] # Initialize the list
for base_key in unique_leaves:
        subset_df_for_scores = pipeline_df[pipeline_df['base_key'] == base_key]

        # Ensure there are enough rows for consistency score calculation
        if len(subset_df_for_scores) > 1:
            likelihood_score = consistency_score(subset_df_for_scores, 'likelihood')
            uncertainty_score = consistency_score(subset_df_for_scores, 'uncertainty')
        else:
            # If only one or zero repetitions, consistency is 1.0 (perfectly consistent)
            likelihood_score = 1.0
            uncertainty_score = 1.0

        consistency_results.append({
            'base_key': base_key,
            'likelihood_consistency_score': likelihood_score,
            'uncertainty_consistency_score': uncertainty_score
        })

consistency_df = pd.DataFrame(consistency_results)
print(f"Created DataFrame with {len(consistency_df)} rows for temperature-wise consistency results.")

# I'm guessing this results in an un-even number because higher temperatures generates more and more NaNs.

consistency_df['model_group'] = consistency_df['base_key'].apply(lambda x: get_model_group_global(x, model_prefixes_global))
print(f"Added 'model_group' column. Unique model groups: {consistency_df['model_group'].unique()}")

model_temperature_stats = consistency_df.groupby(['model_group']).agg(
    likelihood_mean=('likelihood_consistency_score', 'mean'),
    likelihood_sem=('likelihood_consistency_score', 'sem'),
    uncertainty_mean=('uncertainty_consistency_score', 'mean'),
    uncertainty_sem=('uncertainty_consistency_score', 'sem')
)

# For 95% confidence, z-score is approximately 1.96 for large samples
z_score = 1.96

model_temperature_stats['likelihood_ci_lower'] = model_temperature_stats['likelihood_mean'] - z_score * model_temperature_stats['likelihood_sem']
model_temperature_stats['likelihood_ci_upper'] = model_temperature_stats['likelihood_mean'] + z_score * model_temperature_stats['likelihood_sem']
model_temperature_stats['uncertainty_ci_lower'] = model_temperature_stats['uncertainty_mean'] - z_score * model_temperature_stats['uncertainty_sem']
model_temperature_stats['uncertainty_ci_upper'] = model_temperature_stats['uncertainty_mean'] + z_score * model_temperature_stats['uncertainty_sem']

print("Calculated mean and 95% confidence intervals for consistency scores per model group and temperature.")

current_date_str = datetime.now().strftime('%Y_%m_%d')

# Save temperature-wise consistency results (detailed)
output_file_name_detailed = f'consistency_detailed_{current_date_str}.csv'
output_file_path_detailed = os.path.join(output_folder_path, output_file_name_detailed)
consistency_df.to_csv(output_file_path_detailed, index=False)
print(f"'consistency_df' saved to: {output_file_path_detailed}")

# Save mean consistency per model group and temperature (grouped)
output_file_name_grouped = f'mean_consistency_per_model_temperature_{current_date_str}.csv'
output_file_path_grouped = os.path.join(output_folder_path, output_file_name_grouped)
model_temperature_stats.to_csv(output_file_path_grouped, index=True)
print(f"'model_temperature_stats' saved to: {output_file_path_grouped}")

# Calculating Pass@k.

def estimate_pass_at_k(num_samples, num_correct, k):
    """Estimates pass@k of each problem and returns them in an array."""

    def estimator(n: int, c: int, k: int) -> float:
        """Calculates 1 - comb(n - c, k) / comb(n, k)."""
        if n - c < k:
            return 1.0
        return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

    # Ensure num_samples and num_correct are always iterables for zip
    # This handles both single problem (int) and multiple problem (iterable) scenarios consistently.
    if isinstance(num_samples, int):
        num_samples_iter = [num_samples]
    else:
        num_samples_iter = num_samples

    if isinstance(num_correct, int):
        num_correct_iter = [num_correct]
    else:
        num_correct_iter = num_correct

    # If num_samples was originally an int and num_correct was an iterable,
    # num_samples needs to be repeated for the length of num_correct. This matches original intent.
    if isinstance(num_samples, int) and not isinstance(num_correct, int):
        num_samples_iter = itertools.repeat(num_samples, len(num_correct_iter))

    # Assert that the lengths match if both were originally iterables (not single ints)
    if not isinstance(num_samples, int) and not isinstance(num_correct, int):
        assert len(num_samples_iter) == len(num_correct_iter)

    return np.array([estimator(int(n), int(c), k) for n, c in zip(num_samples_iter, num_correct_iter)])

# Calling Pass@k.
k = 5

pass_at_k_results = []
for base_key in tqdm(unique_base_keys, desc="Calculating Pass@k scores"):
    subset_df = pipeline_df[pipeline_df['base_key'] == base_key]

    # num_samples is the total number of instances for this base_key
    num_samples = len(subset_df)

    # num_correct is the number of instances where neither 'likelihood' nor 'uncertainty' are NaN
    num_correct = len(subset_df.dropna(subset=['likelihood', 'uncertainty'], how='any'))

    # Ensure num_correct is not greater than num_samples (should not happen with dropna but good to be safe)
    num_correct = min(num_correct, num_samples)

    pass_at_k_score = estimate_pass_at_k(num_samples, num_correct, k)

    pass_at_k_results.append({
        'base_key': base_key,
        f'pass_at_{k}_score': pass_at_k_score
    })

pass_at_k_df = pd.DataFrame(pass_at_k_results)

# Subset pipeline columns we want to keep
pipeline_df_subset = pipeline_df[['base_key', 'm_parameter', 'k_parameter', 'context', 'repetition_number']]

# Merge: consistency + pipeline metadata + pass@k
scoring_df = (
    consistency_df # Changed from temperature_consistency_df
      .merge(pipeline_df_subset, on='base_key', how='left')
      .merge(pass_at_k_df, on='base_key', how='left')
)

# Add model group (once, on the final df)
scoring_df['model_group'] = scoring_df['base_key'].apply(
    lambda x: get_model_group_global(x, model_prefixes_global)
)

# Save with timestamp
timestamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
scoring_df.to_csv(
    os.path.join(output_folder_path, f"ground_truth_consistency_temp_scores_df_{timestamp}.csv"),
    index=False
)

print(f"Calculated consistency and Pass@{k} on: {scoring_df['model_group'].unique()}")
print(f"Shape of the final scoring DataFrame: {scoring_df.shape}")


print(f"Calculated consistency and Pass@{k} on: {scoring_df['model_group'].unique()}")
print(f"Shape of the final scoring DataFrame: {scoring_df.shape}")

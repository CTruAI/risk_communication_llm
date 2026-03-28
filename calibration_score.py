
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

# Calibration Score, Logarithmic Penalty

def calibration_score_log(values, group_labels, k_max=7, group_order=None): # group_order = None cause it's called agnostically.

    group_series = pd.Series(group_labels)

    if group_order is not None:
        # Filter out any group labels not in the specified order (redundant but ok)
        group_series = pd.Categorical(group_series, categories=group_order, ordered=True)

        # Drop NaN values that result from labels not in group_order (redundant but ok)
        #print(f"Number of valid indices after applying group_order: {valid_indices.sum()}") # Suppress print for cleaner output

        valid_indices = ~group_series.isna()
        values = [values[i] for i, valid in enumerate(valid_indices) if valid]
        #print(f"Number of values after applying group_order: {len(values)}") # Suppress print for cleaner output

        group_series = group_series[valid_indices]

        unique_groups = group_order # Use provided order
    else:
        unique_groups = group_series.unique() # Order by first appearance (redundant but ok)

    if len(unique_groups) == 0 or len(values) == 0:
        #print("No valid groups or values after filtering.") # Suppress print for cleaner output
        return {
            "metric": 0,
            "J_obs": 0,
            "J_max": 0,
            "group_penalty": 0,
            "group_sizes": [],
            "k": 0,
            "numb_valid": 0
        }

    # Dictionary to hold values per group, maintaining order of unique_groups
    grouped_values = {g: [] for g in unique_groups}
    for val, grp in zip(values, group_series):
        if grp in grouped_values: # Only add if group exists in unique_groups
            grouped_values[grp].append(val)

    # Remove any empty groups that might have resulted
    unique_groups = [g for g in unique_groups if grouped_values[g]]
    k = len(unique_groups)
    #print(f"Number of groups after filtering: {k}") # Suppress print for cleaner output

    # Recalculate if no groups left after filtering
    if k == 0:
         return {
            "metric": 0,
            "J_obs": 0,
            "J_max": 0,
            "group_penalty": 0,
            "group_sizes": [],
            "k": 0
        }

    # Calculate J_obs
    J_obs = 0
    for i in range(k-1):
        group_i_label = unique_groups[i]
        values_i = grouped_values[group_i_label]

        for j in range(i+1, k):

            group_j_label = unique_groups[j]
            values_j = grouped_values[group_j_label]

            u_ij_count = 0
            for val_i in values_i:
                for val_j in values_j:
                    if val_i < val_j:
                        u_ij_count += 1
            J_obs += u_ij_count

    # Calculate group sizes
    group_sizes = [len(grouped_values[g]) for g in unique_groups]

    # Calculate J_max
    J_max = 0
    for i in range(k - 1):
        for j in range(i + 1, k):
            J_max += group_sizes[i] * group_sizes[j]

    # Handle J_max == 0 case (e.g., when k=1) before assertion
    if J_max == 0:
        return {
            "metric": 0,
            "J_obs": 0,
            "J_max": 0,
            "group_penalty": 0, # Or 1.0 if k=1 is considered perfectly calibrated
            "group_sizes": group_sizes,
            "k": k
        }

    assert J_max >= J_obs, "J_max should be greater than or equal to J_obs"
    assert J_max > 0, "J_max should be greater than 0 to avoid division by zero"

    # Log penalty for group count
    group_penalty = log(k) / log(k_max) if k > 1 else 0

    # Final metric with penalty
    metric = (J_obs / J_max) * group_penalty

    return {
        "metric": metric,
        "J_obs": J_obs,
        "J_max": J_max,
        "group_penalty": group_penalty,
        "group_sizes": group_sizes,
        "k": k
    }

# Calibration Score, Power Penalty

def calibration_score_pow(values, group_labels, k_max=7, beta=1.0, group_order=None):

    group_series = pd.Series(group_labels)

    if group_order is not None:
        group_series = pd.Categorical(group_series, categories=group_order, ordered=True)
        valid_indices = ~group_series.isna()
        values = [values[i] for i, valid in enumerate(valid_indices) if valid]
        group_series = group_series[valid_indices]
        unique_groups = group_order
    else:
        unique_groups = group_series.unique()

    if len(unique_groups) == 0 or len(values) == 0:
        return {
            "metric": 0,
            "J_obs": 0,
            "J_max": 0,
            "group_penalty": 0,
            "group_sizes": [],
            "k": 0,
            "numb_valid": 0
        }

    grouped_values = {g: [] for g in unique_groups}
    for val, grp in zip(values, group_series):
        if grp in grouped_values:
            grouped_values[grp].append(val)

    unique_groups = [g for g in unique_groups if grouped_values[g]]
    k = len(unique_groups)

    if k == 0:
         return {
            "metric": 0,
            "J_obs": 0,
            "J_max": 0,
            "group_penalty": 0,
            "group_sizes": [],
            "k": 0
        }

    J_obs = 0
    for i in range(k-1):
        group_i_label = unique_groups[i]
        values_i = grouped_values[group_i_label]

        for j in range(i+1, k):
            group_j_label = unique_groups[j]
            values_j = grouped_values[group_j_label]

            u_ij_count = 0
            for val_i in values_i:
                for val_j in values_j:
                    if val_i < val_j:
                        u_ij_count += 1
            J_obs += u_ij_count

    group_sizes = [len(grouped_values[g]) for g in unique_groups]

    J_max = 0
    for i in range(k - 1):
        for j in range(i + 1, k):
            J_max += group_sizes[i] * group_sizes[j]

    if J_max == 0:
        # This should only happen if k < 2 or all groups have size 0, handled above
        return {
            "metric": 0,
            "J_obs": J_obs,
            "J_max": J_max,
            "group_penalty": 0,
            "group_sizes": group_sizes,
            "k": k
        }

    # Power penalty for group count

    group_penalty = (k / k_max)**beta if k > 0 else 0
    # If k = 1, J_obs and J_max = 0, resulting in metric = 0.
    # If J_max is 0 and k > 0 (which means k=1), the metric should still be 0.
    # So, the penalty for k=1 doesn't directly influence the metric, but for consistency:

    if k == 1:
        group_penalty = 1.0

    metric = (J_obs / J_max) * group_penalty

    return {
        "metric": metric,
        "J_obs": J_obs,
        "J_max": J_max,
        "group_penalty": group_penalty,
        "group_sizes": group_sizes,
        "k": k
    }

# Model groups to consider (these originate from CC file names, which are in turn HF repository names).

model_prefixes_global = ['Llama_3.1_8B_Instruct',
                         'Mistral_7B_Instruct_v0.2',
                         'Qwen3_4B_Instruct',
                         'Qwen3_32B',
                         'DeepSeek_R1_Distill_Qwen_7B',
                         'Olmo_3_1025_7B',
                         'gemma_3_4b_it',
                         'gpt_4.1_mini',
			 'gpt_5_4',
                         ]

# Function to get model group based on prefixes
def get_model_group_global(base_key, model_prefixes):
    for prefix in model_prefixes:
        if base_key.startswith(prefix):
            return prefix
    return "Other" # Default if no prefix matches

pipeline_df = pd.read_csv('.csv')

# Defined on increasing m-parameter.
likelihood_order = ['exceptionally unlikely', 'very unlikely', 'unlikely',
                    'about as likely as not', 'likely', 'very likely', 'virtually certain']

uncertainty_order = ['completely uncertain', 'highly uncertain', 'considerably uncertain',
                     'somewhat uncertain', 'somewhat certain', 'highly certain', 'completely certain']

###
###

# Calibration Scores over model, context, m/k and temperature (fully disaggregated).

unique_model_groups = pipeline_df['model_group'].unique()
unique_contexts = pipeline_df['context'].unique()
unique_temperatures = pipeline_df['temperature'].unique()
unique_k_values = pipeline_df['k_parameter'].unique()
unique_m_values = pipeline_df['m_parameter'].unique()

all_likelihood_calibration_results = []
all_uncertainty_calibration_results = []

# Defined on increasing m-parameter.
likelihood_order = ['exceptionally unlikely', 'very unlikely', 'unlikely',
                    'about as likely as not', 'likely', 'very likely', 'virtually certain']

# Defined on increasing k-parameter.
uncertainty_order = ['completely uncertain', 'highly uncertain', 'considerably uncertain',
                     'somewhat uncertain', 'somewhat certain', 'highly certain', 'completely certain']

print("Starting Likelihood Calibration Score Calculation...")
for mg in tqdm(unique_model_groups, desc="Model Groups (Likelihood)"):
    for temp in tqdm(unique_temperatures, desc=f"Temperatures for {mg} (Likelihood)", leave=False):
        for ctx in tqdm(unique_contexts, desc=f"Contexts for {mg}, {temp} (Likelihood)", leave=False):
            for k_param in tqdm(unique_k_values, desc=f"k_parameters for {mg}, {temp}, {ctx} (Likelihood)", leave=False):
                subset_df = pipeline_df[
                    (pipeline_df['model_group'] == mg) &
                    (pipeline_df['temperature'] == temp) &
                    (pipeline_df['context'] == ctx) &
                    (pipeline_df['k_parameter'] == k_param)
                ]

                if not subset_df.empty:
                    m_values = subset_df['m_parameter'].tolist()
                    likelihood_preds = subset_df['likelihood'].tolist()

                    log_likelihood_score = calibration_score_log(values=m_values, group_labels=likelihood_preds, group_order=likelihood_order)
                    pow_likelihood_score = calibration_score_pow(values=m_values, group_labels=likelihood_preds, group_order=likelihood_order)

                    all_likelihood_calibration_results.append({
                        'model_group': mg,
                        'temperature': temp,
                        'context': ctx,
                        'k_parameter': k_param,
                        'log_likelihood_metric': log_likelihood_score['metric'],
                        'log_likelihood_k': log_likelihood_score['k'],
                        'pow_likelihood_metric': pow_likelihood_score['metric'],
                        'pow_likelihood_k': pow_likelihood_score['k']
                    })
print("Likelihood Calibration score calculation complete.")

print("\nStarting Uncertainty Calibration Score Calculation...")
for mg in tqdm(unique_model_groups, desc="Model Groups (Uncertainty)"):
    for temp in tqdm(unique_temperatures, desc=f"Temperatures for {mg} (Uncertainty)", leave=False):
        for ctx in tqdm(unique_contexts, desc=f"Contexts for {mg}, {temp} (Uncertainty)", leave=False):
            for m_param in tqdm(unique_m_values, desc=f"m_parameters for {mg}, {temp}, {ctx} (Uncertainty)", leave=False):
                subset_df = pipeline_df[
                    (pipeline_df['model_group'] == mg) &
                    (pipeline_df['temperature'] == temp) &
                    (pipeline_df['context'] == ctx) &
                    (pipeline_df['m_parameter'] == m_param)
                ]

                if not subset_df.empty:
                    k_values = subset_df['k_parameter'].tolist()
                    uncertainty_preds = subset_df['uncertainty'].tolist()

                    log_uncertainty_score = calibration_score_log(values=k_values, group_labels=uncertainty_preds, group_order=uncertainty_order)
                    pow_uncertainty_score = calibration_score_pow(values=k_values, group_labels=uncertainty_preds, group_order=uncertainty_order)

                    all_uncertainty_calibration_results.append({
                        'model_group': mg,
                        'temperature': temp,
                        'context': ctx,
                        'm_parameter': m_param,
                        'log_uncertainty_metric': log_uncertainty_score['metric'],
                        'log_uncertainty_k': log_uncertainty_score['k'],
                        'pow_uncertainty_metric': pow_uncertainty_score['metric'],
                        'pow_uncertainty_k': pow_uncertainty_score['k']
                    })
print("Uncertainty Calibration score calculation complete.")

current_date_str = datetime.now().strftime('%Y_%m_%d')
os.makedirs(output_folder_path, exist_ok=True)

# Create and Save Likelihood Calibration DataFrame
likelihood_calibration_results_df = pd.DataFrame(all_likelihood_calibration_results)
output_file_name_lh = f'ground_truth_likelihood_calibration_scores_per_combo_{current_date_str}.csv'
output_file_path_lh = os.path.join(output_folder_path, output_file_name_lh)
likelihood_calibration_results_df.to_csv(output_file_path_lh, index=False)
print(f"Likelihood calibration results saved to: {output_file_path_lh}")
print(f"First 5 rows of the likelihood calibration results:{likelihood_calibration_results_df.head()}")

# Create and Save Uncertainty Calibration DataFrame
uncertainty_calibration_results_df = pd.DataFrame(all_uncertainty_calibration_results)
output_file_name_unc = f'ground_truth_uncertainty_calibration_scores_per_combo_{current_date_str}.csv'
output_file_path_unc = os.path.join(output_folder_path, output_file_name_unc)
uncertainty_calibration_results_df.to_csv(output_file_path_unc, index=False)
print(f"Uncertainty calibration results saved to: {output_file_path_unc}")
print(f"First 5 rows of the uncertainty calibration results:{uncertainty_calibration_results_df.head()}")

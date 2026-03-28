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
my_data = pd.read_csv(')
output_folder_path = ''

pipeline_df = pd.read_csv('')

# Function to get model group based on prefixes
def get_model_group_global(base_key, model_prefixes):
    for prefix in model_prefixes:
        if base_key.startswith(prefix):
            return prefix
    return

# Defining k parameter.
def get_k():
    return 5

# Defining pass at k metric.
def estimate_pass_at_k(num_samples, num_correct, k):
    """Estimates pass@k of each problem and returns them in an array."""

    def estimator(n: int, c: int, k: int) -> float:
        """Calculates 1 - comb(n - c, k) / comb(n, k)."""
        if n - c < k:
            return 1.0
        return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

    if isinstance(num_samples, int):
        num_samples_it = itertools.repeat(num_samples, len(num_correct))
    else:
        assert len(num_samples) == len(num_correct)
        num_samples_it = iter(num_samples)

    return np.array([estimator(int(n), int(c), k) for n, c in zip(num_samples_it, num_correct)])

# Returns model_temperature_context_counts (now triple disag).

# Now pass at K fully dissag.
magnitudes_df = (
    pipeline_df
    .groupby(['model_group', 'temperature', 'context', 'm_parameter'])
    .agg(
        count=('model_group', 'size'),
        likelihood_nan=('likelihood', 'count'),      # non-NaN
        uncertainty_nan=('uncertainty', 'count'),    # non-NaN
    )
    .reset_index()
)

magnitudes_df = magnitudes_df.assign(
    k=get_k(),
)

# compute pass@k (note: wrap num_correct in a list, then take [0])
magnitudes_df = magnitudes_df.assign(
    pass_at_k_likelihood=lambda df: df.apply(
        lambda row: estimate_pass_at_k(
            num_samples=int(row['count']),
            num_correct=[int(row['likelihood_nan'])],  # <-- wrap as list
            k=int(row['k']),
        )[0],  # <-- extract scalar
        axis=1,
    ),
    pass_at_k_uncertainty=lambda df: df.apply(
        lambda row: estimate_pass_at_k(
            num_samples=int(row['count']),
            num_correct=[int(row['uncertainty_nan'])],  # <-- wrap as list
            k=int(row['k']),
        )[0],
        axis=1,
    ),
)

# Returns magnitude_df, fully dissag. dataset per pass at k.

current_date_str = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')

# Export magnitudes_df
output_file_name_md = f'ground_truth_pass_at_k_full_disag_df_{current_date_str}.csv'
output_file_path_md = os.path.join(output_folder_path, output_file_name_md)
magnitudes_df.to_csv(output_file_path_md, index=False)
print(f"'magnitudes_df' saved to: {output_file_path_md}")

# -*- coding: utf-8 -*-

# Dependencies.

from google.colab import drive
drive.mount('/content/mydrive/')

from openai import OpenAI
from google.colab import userdata

import pandas as pd
import os
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.notebook import tqdm
import math
from math import log
import json

import argparse
import time

from google import genai
from google.genai import types

my_data = pd.read_csv('/content/.../pre_computed_ground_truth_data.csv')
len(my_data) #600

# OpenAI access key (personal).
api_key = userdata.get('')
os.environ[""] = api_key
client = OpenAI(api_key=api_key)


def build_batch_jsonl(input_df, jsonl_path: str, model: str, temperature: float, rep_number: int) -> int:

    n_rows = len(input_df)

    # Write JSONL file, one request per line
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx, row in input_df.iterrows():
            prompt = str(row["prompt"])
    # Payload shape

            payload = {
                "custom_id": f"row-{idx}_rep-{rep_number}_temp-{temperature}",  # used to map outputs back to a df
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model,
                    "temperature": temperature,
                    "max_completion_tokens": 30, # max_tokens worked for gpt-4.1-mini. # max_completion_tokens is suggested for gpt-5.
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                },
            }

            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return n_rows

# Experiment parameters:

input_dataframe = my_data # Data(600)
model_name = "gpt-4.1-mini" # Model
temperatures = [0.9]
repetitions = 10 # Number of repetitions per request (changed from 1)

batch_ids = [] # To store batch IDs for later retrieval
current_jobs = [] # Initialize current_jobs list

for rep_num in range(repetitions):
    print(f"Starting Rep{rep_num + 1}/{repetitions}")
    for temp in temperatures:
        jsonl_output_file = f"batch_temp_{temp}_rep_{rep_num}.jsonl" # Defining request name

        # Build batch_input.jsonl for current temperature and repetition
        n = build_batch_jsonl(input_dataframe, jsonl_output_file, model_name, temp, rep_num)
        print(f"Wrote {n} requests to {jsonl_output_file}")

        # Upload JSONL file as a batch file
        with open(jsonl_output_file, "rb") as f:
            file_obj = client.files.create(file=f, purpose="batch")

        # 3) Create OpenAI batch
        batch = client.batches.create(
            input_file_id=file_obj.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )

        batch_ids.append(batch.id)
        current_jobs.append(batch.id) # Save batch.id to current_jobs

print("The following jobs were initiated and their IDs saved:")
for bid in batch_ids:
    print(bid)

batch_ids = [bid.strip() for bid in batch_ids_string.split('\n') if bid.strip()]

for batch_id in batch_ids:
    while True:
        try:
            updated_batch = client.batches.retrieve(batch_id)
            print(f"Batch ID: {updated_batch.id}, Status: {updated_batch.status}")

            if updated_batch.status in ['completed', 'failed', 'cancelled']:
                break
            else:
                print("Batch not yet completed. Waiting before next check...")
                time.sleep(180) # Wait for 180 seconds before checking again

        except Exception as e:
            print(f"Error retrieving status for batch {batch_id}: {e}")
            print("Waiting before retrying...")
            time.sleep(500)

for batch_id in batch_ids:
    batch = client.batches.retrieve(batch_id)
    print(f"Batch ID: {batch.id}")
    print(f"  Status: {batch.status}")
    print(f"  Output File ID: {batch.output_file_id}")
    print(f"  Error File ID: {batch.error_file_id}")

    if batch.error_file_id:
        print("  -> Inspecting error file...")
        try:
            error_content = client.files.content(batch.error_file_id).content.decode("utf-8")
            print(f"  Error Content Preview: {error_content[:500]}")
        except Exception as e:
            print(f"  Could not read error file: {e}")
    print("-" * 30)

import re

def parse_output_jsonl(output_path: str) -> pd.DataFrame:
    records = []

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            custom_id = obj.get("custom_id")
            error = obj.get("error")

            # Initialize extracted values
            row_id = None
            repetition = None
            temperature = None

            if custom_id:
                # Regex to extract row_id, repetition, and temperature
                match = re.match(r"row-(\d+)_rep-([\d.]+)_temp-([\d.]+)", custom_id)
                if match:
                    row_id = int(match.group(1))
                    repetition = float(match.group(2))
                    temperature = float(match.group(3))

            if error is not None:
                records.append(
                    {
                        "custom_id": custom_id,
                        "row_id": row_id,
                        "repetition": repetition,
                        "temperature": temperature,
                        "raw_output": None,
                        "error_code": error.get("code"),
                        "error_message": error.get("message"),
                    }
                )
                continue

            body = (
                obj.get("response", {})
                .get("body", {})
            )

            content = None
            try:
                choices = body["choices"]
                content = choices[0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                pass

            records.append(
                {
                    "custom_id": custom_id,
                    "row_id": row_id,
                    "repetition": repetition,
                    "temperature": temperature,
                    "raw_output": content,
                    "error_code": None,
                    "error_message": None,
                }
            )

    return pd.DataFrame(records)

# This code runs after jobs have been completed by OpenAI API.

# Function downloads inference results from OpenAI.
def download_output_jsonl(client: OpenAI, batch_id: str, output_path: str) -> None:
    batch = client.batches.retrieve(batch_id)

    if batch.output_file_id is None:
        raise RuntimeError(
            f"Batch {batch_id} has no output_file_id yet (status={batch.status}). "
            "Please wait for the batch status to be 'completed' and then re-run this cell."
        )

    resp = client.files.content(batch.output_file_id)
    # In current SDK, resp.text contains the JSONL
    text = getattr(resp, "text", None)
    if text == None:
        # fallback for older versions
        text = resp.content.decode("utf-8")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

def main_colab_openai_results():
    input_csv_path = '/content/.../mydata.csv'

    all_openai_results_df = pd.DataFrame() # To store results from all batches

    client = OpenAI(api_key=api_key)

    for batch_id in batch_ids:
        print(f"Checking Batch ID: {batch_id}")
        # Wait for the batch to be completed and output_file_id to be available
        while True:
            batch = client.batches.retrieve(batch_id)
            print(f"Batch ID: {batch.id}, Status: {batch.status}, Output File ID: {batch.output_file_id}")
            if batch.status == 'completed' and batch.output_file_id is not None:
                print(f"Batch {batch_id} completed and output_file_id is available.")
                break
            elif batch.status in ['failed', 'cancelled']:
                print(f"Batch {batch_id} {batch.status}. Skipping.")
                break
            else:
                print(f"Batch {batch_id} not yet completed or output_file_id not available. Waiting 180 seconds...")
                time.sleep(10) # Wait before checking again

        if batch.status == 'completed' and batch.output_file_id is not None:
            output_jsonl_file = f"openai_batch_output_{batch_id}.jsonl"
            results_csv_file = f"/content/drive/MyDrive/openai_batch_results_{batch_id}.csv" # Save results to Drive

            # Download batch output JSONL
            print(f"Downloading output for batch_id={batch_id} ...")
            try:
                download_output_jsonl(client, batch_id, output_jsonl_file)
                print(f"Saved raw output JSONL to {output_jsonl_file}")

                # Parse output JSONL into a small df
                out_df = parse_output_jsonl(output_jsonl_file)

                # Load original CSV and merge
                df = pd.read_csv(input_csv_path)
                df = df.reset_index().rename(columns={"index": "row_id"})

                merged = df.merge(out_df, on="row_id", how="inner") # Changed from 'left' to 'inner' merge

                # Replicate "append_temp_json_str_iteration" style columns
                cols = [col for col in df.columns if col not in ['row_id']]
                cols.extend([col for col in out_df.columns if col not in ['custom_id', 'row_id']])
                results_df = merged[cols].copy() # Explicitly create a copy to avoid SettingWithCopyWarning
                results_df['batch_id'] = batch_id # Add batch_id for identification

                all_openai_results_df = pd.concat([all_openai_results_df, results_df], ignore_index=True)

                # Ensure the directory exists before saving
                os.makedirs(os.path.dirname(results_csv_file), exist_ok=True)
                results_df.to_csv(results_csv_file, index=False)
                print(f"Saved merged results for {batch_id} to {results_csv_file}")
            except RuntimeError as e:
                print(f"Error processing batch {batch_id}: {e}")
        else:
            print(f"Skipping batch {batch_id} due to non-completion or missing output_file_id.")

    if not all_openai_results_df.empty:
        final_output_path = "/content/.../all_openai_batch_results.csv"
        all_openai_results_df.to_csv(final_output_path, index=False)
        print(f"Successfully concatenated all completed OpenAI batch results to {final_output_path}")
    else:
        print("No completed OpenAI batch jobs with output files found to process.")

# Call the new main function directly
main_colab_openai_results()

all_openai_results_df = pd.read_csv("/.../all_openai_batch_results.csv")
print("Loaded all_openai_batch_results.csv into all_openai_results_df.")

def extract_likelihood_uncertainty(raw_output):
    if isinstance(raw_output, str):
        parts = [p.strip() for p in raw_output.split(',')]
        if len(parts) == 2:
            return parts[0], parts[1]
    return None, None

# Apply the function to create the new columns
all_openai_results_df[['likelihood', 'uncertainty']] = all_openai_results_df['raw_output'].apply(lambda x: pd.Series(extract_likelihood_uncertainty(x)))

# Display the DataFrame with the new columns

len(all_openai_results_df)

ground_truth_mini_09 = all_openai_results_df.copy()

output_csv_path = '/content/.../ground_truth_mini_09.csv'
ground_truth_mini_09.to_csv(output_csv_path, index=False)


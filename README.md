# Consistent but Miscalibrated: Evaluating LLM Limitations for Risk Communication in Natural Language

This repository contains all data, scripts, and configuration files needed to reproduce the results presented in the paper. The study evaluates nine LLMs on their ability to produce consistent and calibrated natural language descriptions of probabilistic information, using Beta distributions with known parameters as ground truth across six domain contexts and ten temperature settings.

---

## Repository Structure

```
.
├── synthetic_beta_prompt_file.csv      # Main experimental (prompt) dataset
├── ground_truth_data.csv               # Ablation dataset (precomputed statistics)
├── guided_decoding_open_llms.py        # Inference script for open-source models (via vLLM)
├── openai_inference.py                 # Inference script for OpenAI models (API-based)
├── temperature_repetition_loop.sh      # Shell script to iterate inference across temperatures and seeds
├── data_processing_pipeline.py         # Post-processing: appends ID keys and builds pipeline_df
├── consistency_score.py                # Computes consistency scores from pipeline_df
├── calibration_score.py                # Computes calibration scores from pipeline_df
├── passatk_metric.py                   # Computes pass@k task-correctness from pipeline_df
├── data_visualization.py               # Generates all figures and tables in the manuscript
└── requirements.txt                    # Python dependencies
```

---

## Reproduction Pipeline

The pipeline follows a sequential workflow: **inference → processing → evaluation → visualization**.

### 1. Data

Two CSV files define the experimental inputs:

- **`synthetic_beta_prompt_file.csv`** — Contains all LLM prompts for the standard experiment, linked to ground truth Beta distribution parameters (mode `m` and hypothetical prior sample size `k`).
- **`ground_truth_data.csv`** — Contains prompts for the precomputed ablation, where `m` and `k` are stated explicitly in the prompt rather than requiring inference from raw samples.

### 2. Inference

Two scripts handle model inference, depending on the model type:

- **`guided_decoding_open_llms.py`** — Runs inference on open-source models (DeepSeekR1-7B, Llama3-8B, Mistral-7B, Olmo3-7B, Qwen3-4B, Qwen3-32B, Gemma3-4B) using vLLM for guided decoding. Outputs are saved as CSV files in a specified output folder, with filenames following the pattern `df_llm_name_seed10XX_temperatureYY`.
- **`openai_inference.py`** — Analogous to the above, but makes iterative API calls to OpenAI models (GPT-4.1-mini, GPT-5.4). Requires a valid OpenAI API key for billing.

### 3. Temperature and Repetition Loop

```bash
bash temperature_repetition_loop.sh
```

This shell script wraps `guided_decoding_open_llms.py` and iterates across all experimental conditions: seed values from 1000 to 1010 and temperature values from 0.0 to 0.9, producing 100 output datasets per model.

### 4. Post-Processing

```bash
python data_processing_pipeline.py
```

Processes all inference output CSVs to append the necessary ID keys (model name, temperature, seed, domain context, distribution parameters) and produces a unified dataframe referred to throughout the codebase as `pipeline_df`.

### 5. Evaluation Metrics

After obtaining `pipeline_df`, compute each metric independently:

```bash
python consistency_score.py
python calibration_score.py
python passatk_metric.py
```

- **Consistency score** — Measures how often a model selects the same descriptor for identical inputs across repetitions.
- **Calibration score** — Based on a modified Jonckheere–Terpstra trend test, measures whether descriptor choices respect the numerical ordering of the underlying distributions, with logarithmic and power penalties for unused descriptors.
- **pass@k** — Measures the probability of producing a correctly formatted output within a budget of *k* = 5 attempts, serving as a reliability indicator for the other metrics.

### 6. Visualization

```bash
python data_visualization.py
```

Generates all figures and tables presented in the manuscript, including scatterplots of calibration vs. consistency, temperature effect curves, domain context comparisons, and vocabulary mapping charts.

---

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

The `requirements.txt` file lists all Python libraries and versions under which the code was developed and tested.

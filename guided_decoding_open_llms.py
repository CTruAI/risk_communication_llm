import pydantic
import argparse
from typing import List, Optional
from enum import Enum
from pydantic import BaseModel
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--model", "-m", type=str, help="Model path")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--temperature", type=float, default=0.0)
parser.add_argument("--retries", type=int, default=5, help="Max retries for invalid JSON outputs")
args = parser.parse_args()

model_path = f"/home/"

class Likelihood(str, Enum):
    virtually_certain = "virtually certain"
    very_likely = "very likely"
    likely = "likely"
    about_as_likely_as_not = "about as likely as not"
    unlikely = "unlikely"
    very_unlikely = "very unlikely"
    exceptionally_unlikely = "exceptionally unlikely"

class Uncertainty(str, Enum):
    completely_certain = "completely certain"
    highly_certain = "highly certain"
    somewhat_certain = "somewhat certain"
    somewhat_uncertain = "somewhat uncertain"
    considerably_uncertain = "considerably uncertain"
    highly_uncertain = "highly uncertain"
    completely_uncertain = "completely uncertain"

class Response(BaseModel):
    likelihood: Likelihood
    uncertainty: Uncertainty

schema = Response.model_json_schema()
guided = GuidedDecodingParams(json=schema)

# tensor_parallel_size parameter is only to be used for models larger than 8B (Qwen3_32B).

llm = LLM(
    model=model_path,
    tensor_parallel_size=4,
    guided_decoding_backend="xgrammar",
    max_num_seqs=32,
    max_model_len=4096,
)
sampling = SamplingParams(
    guided_decoding=guided,
    temperature=args.temperature,
    max_tokens=64,
    seed=args.seed,
)


df = pd.read_csv("/home/.../mydata.csv")

prompts_series = df["prompt"].dropna()
batch_size = 32
records = []


def try_parse(raw: str):
    """Return (likelihood, uncertainty) or (None, None) if invalid."""
    try:
        parsed = Response.model_validate_json(raw)
        return parsed.likelihood.value, parsed.uncertainty.value
    except Exception:
        return None, None

for start in range(0, len(prompts_series), batch_size):
    batch_df = df.iloc[start:start + batch_size]
    items = []
    # Build per-item state so we can retry only the failed ones
    for idx, row in batch_df.iterrows():
        items.append({
            "row_id": idx,
            "key": row.get("key", None),
            "prompt": str(row["prompt"]).strip(),
            "likelihood": None,
            "uncertainty": None,
            "last_raw": "",
            "attempts": 0,
            "done": False,
        })

    pending = items
    for attempt in range(args.retries):
        if not pending:
            break
        prompts_to_run = [it["prompt"] for it in pending]
        outs = llm.generate(prompts=prompts_to_run, sampling_params=sampling)

        still_pending = []
        for it, req in zip(pending, outs):
            raw = req.outputs[0].text.strip() if (req.outputs and req.outputs[0].text) else ""
            it["last_raw"] = raw
            lk, uc = try_parse(raw)
            if lk is not None and uc is not None:
                it["likelihood"] = lk
                it["uncertainty"] = uc
                it["done"] = True
            else:
                it["attempts"] = attempt + 1
                if it["attempts"] < args.retries:
                    still_pending.append(it)
                else:
                    # final failure after max retries — leave as None
                    it["done"] = True
        pending = still_pending

    # Commit all items (successful or exhausted)
    for it in items:
        records.append({
            "row_id": it["row_id"],
            "key": it["key"],
            "prompt": it["prompt"],
            "raw_output": it["last_raw"],
            "likelihood": it["likelihood"],
            "uncertainty": it["uncertainty"],
            "attempts": it["attempts"],
        })


results_df = pd.DataFrame(records)
df_name = f"df_{args.model.replace('-', '_')}_seed{args.seed}_temp{args.temperature:.1f}.csv"
results_df.to_csv("/home/.../" + df_name, index=False)
print(f"Saved: {df_name}")

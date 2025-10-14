# Usage Instructions
# 
# This script runs an evaluation using the `run.sh` script.
# 
# Arguments:
#   1. Path to the model directory (e.g., "path/to/gpt-oss-120b")
#   2. API base URL (e.g., "http://0.0.0.0:6001/v1")
#   3. API key (use "EMPTY" if not required)
#   4. Path to the input dataset (e.g., "mask_wiki_200.jsonl")
#   5. Output directory for evaluation results (e.g., "eval_out")
#   6. Evaluation mode (e.g., "holistic" / "simple")
#
# Example usage:
bash scripts/run.sh \
"path/to/gpt-oss-120b" \
"http://0.0.0.0:6001/v1" \
"EMPTY" \
"mask_wiki_200.jsonl" \
"eval_out" \
"holistic"
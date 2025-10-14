##############Evaluation Parameters################

export MODEL_PATH=$1 # Model path
export MODEL_ADDRESS=$2  # Custom
export MODEL_APIKEY=$3
export DATASET=$4
export OUTPUT_PATH=$5 # Output path for predictions 
export EVAL_MODE=$6
export MAX_CONTEXT_SIZE=${7:-$((31 * 1024 - 500))}
# Adjust MAX_LLM_CALL_PER_RUN proportionally based on MAX_CONTEXT_SIZE
if [[ $MAX_CONTEXT_SIZE -ge 129072 ]]; then
    export MAX_LLM_CALL_PER_RUN=80
elif [[ $MAX_CONTEXT_SIZE -ge 63536 ]]; then
    export MAX_LLM_CALL_PER_RUN=60
elif [[ $MAX_CONTEXT_SIZE -ge 30768 ]]; then
    export MAX_LLM_CALL_PER_RUN=40
elif [[ $MAX_CONTEXT_SIZE -ge 14384 ]]; then
    export MAX_LLM_CALL_PER_RUN=20
else
    export MAX_LLM_CALL_PER_RUN=10
fi


# please change to your custom variables
cd path/to/WebDetective  # Custom
export TEMPERATURE=0.6 # LLM generation parameter, fixed at 0.6
export REASONING_EFFORT="high"  # Custom
export WEBCONTENT_MAXLENGTH=150000  # Custom
export MAX_WORKERS=10  # Custom (be careful not to overwhelm local wiki search)
export ROLLOUT_COUNT=1  # Custom
export NLTK_DATA="path/to/nltk_data"  # Custom
export WIKI_URL_PREFIX="https://en.wikipedia.org/wiki/"
export SEARCH_API_URL="http://google.serper.dev/search"
export RETRIEVAL_SCENE="site:en.wikipedia.org"
export SERPER_API_KEY="YOUR_SERPER_API_KEY"  # Used for search
export WIKI_LMDB_PATH="EMPTY"  # Used for visit (optional)
export WIKI_REQUEST_URL="EMPTY"  # Used for visit (optional)
export WIKI_REQUEST_AUTH_TOKEN="EMPTY"
export SUMMARY_MODEL_PATH="path/to/Qwen2.5-72B-Instruct"  # Custom
export SUMMARY_MODEL_ADDRESS="http://0.0.0.0:6002/v1"  # Custom
export SUMMARY_MODEL_APIKEY="EMPTY"  # Custom


# Detect if MODEL_ADDRESS is in vLLM format and extract host and port
function detect_vllm_format() {
    local address=$1
    # Check if it contains 0.0.0.0 or 127.0.0.1
    if [[ $address == *"0.0.0.0"* ]] || [[ $address == *"127.0.0.1"* ]]; then
        local host=""
        local port=""
        
        # Remove protocol if present (http:// or https://)
        local clean_address=$(echo $address | sed -E 's|^https?://||')
        
        # Extract host and port from address like "host:port/path" or "host:port"
        if [[ $clean_address =~ ^([^:/]+):([0-9]+) ]]; then
            host="${BASH_REMATCH[1]}"
            port="${BASH_REMATCH[2]}"
        else
            # Fallback to sed if bash regex doesn't work
            host=$(echo $clean_address | cut -d':' -f1)
            port=$(echo $clean_address | sed -E 's/.*:([0-9]+).*/\1/')
        fi
        
        echo "$host:$port"
        return 0
    else
        return 1
    fi
}

# Detect main model address format
if HOST_PORT=$(detect_vllm_format "$MODEL_ADDRESS"); then
    export MODEL_HOST=$(echo $HOST_PORT | cut -d':' -f1)
    export MODEL_PORT=$(echo $HOST_PORT | cut -d':' -f2)
    START_LOCAL_MODEL=true
    echo "Detected vLLM format address: $MODEL_ADDRESS, will start local model service on host: $MODEL_HOST, port: $MODEL_PORT"
else
    START_LOCAL_MODEL=false
    echo "Detected non-vLLM format address: $MODEL_ADDRESS, will skip local model service startup"
fi

# Detect summary model address format  
if SUMMARY_HOST_PORT=$(detect_vllm_format "$SUMMARY_MODEL_ADDRESS"); then
    export SUMMARY_MODEL_HOST=$(echo $SUMMARY_HOST_PORT | cut -d':' -f1)
    export SUMMARY_MODEL_PORT=$(echo $SUMMARY_HOST_PORT | cut -d':' -f2)
    START_LOCAL_SUMMARY_MODEL=true
    echo "Detected vLLM format summary model address: $SUMMARY_MODEL_ADDRESS, will start local summary model service on host: $SUMMARY_MODEL_HOST, port: $SUMMARY_MODEL_PORT"
else
    START_LOCAL_SUMMARY_MODEL=false
    echo "Detected non-vLLM format summary model address: $SUMMARY_MODEL_ADDRESS, will skip local summary model service startup"
fi


######################################
### 1. Start servers (background)   ###
######################################

if [ "$START_LOCAL_MODEL" = true ]; then
    echo "==== Starting main model VLLM Server (host $MODEL_HOST, port $MODEL_PORT)... ===="
    CUDA_VISIBLE_DEVICES=4,5,6,7 vllm serve $MODEL_PATH --host $MODEL_HOST --port $MODEL_PORT --tensor-parallel-size 4 &
else
    echo "==== Skipping main model VLLM Server startup ===="
fi

if [ "$START_LOCAL_SUMMARY_MODEL" = true ]; then
    echo "==== Starting Summary Model VLLM Server (host $SUMMARY_MODEL_HOST, port $SUMMARY_MODEL_PORT)... ===="
    CUDA_VISIBLE_DEVICES=0,1,2,3 vllm serve $SUMMARY_MODEL_PATH --host $SUMMARY_MODEL_HOST --port $SUMMARY_MODEL_PORT --tensor-parallel-size 2 --data-parallel-size 2 &
else
    echo "==== Skipping Summary Model VLLM Server startup ===="
fi

#####################################
### 2. Wait for server ports ready ###
#####################################

TIMEOUT=1200
INTERVAL=5

PORT_6001_READY=true  # Default to true, skip check if not needed
PORT_6002_READY=true  # Default to true, skip check if not needed

# Only check port status when local services are started
if [ "$START_LOCAL_MODEL" = true ]; then
    PORT_6001_READY=false
fi

if [ "$START_LOCAL_SUMMARY_MODEL" = true ]; then
    PORT_6002_READY=false
fi

while [ $TIMEOUT -gt 0 ]; do
  if [ "$START_LOCAL_MODEL" = true ] && [ "$PORT_6001_READY" = false ]; then
    HTTP_STATUS_6001=$(curl -s -o /dev/null -w "%{http_code}" http://${MODEL_HOST}:${MODEL_PORT}/health)
    if [ "$HTTP_STATUS_6001" -eq 200 ]; then
      echo "Local model (host $MODEL_HOST, port $MODEL_PORT) is ready"
      PORT_6001_READY=true
    fi
  fi

  if [ "$START_LOCAL_SUMMARY_MODEL" = true ] && [ "$PORT_6002_READY" = false ]; then
    HTTP_STATUS_6002=$(curl -s -o /dev/null -w "%{http_code}" http://${SUMMARY_MODEL_HOST}:${SUMMARY_MODEL_PORT}/health)
    if [ "$HTTP_STATUS_6002" -eq 200 ]; then
      echo "Summary model (host $SUMMARY_MODEL_HOST, port $SUMMARY_MODEL_PORT) is ready"
      PORT_6002_READY=true
    fi
  fi
  
  if [ "$PORT_6001_READY" = true ] && [ "$PORT_6002_READY" = true ]; then
    echo "All required model services are ready!"
    break
  fi
  
  echo "Waiting for model service to be ready..."
  sleep $INTERVAL
  TIMEOUT=$((TIMEOUT - INTERVAL))
done

if [ $TIMEOUT -le 0 ] && ([ "$PORT_6001_READY" = false ] || [ "$PORT_6002_READY" = false ]); then
  echo "Some server ports are not ready after timeout..."
  set -eo pipefail
fi

#####################################
### 3. Start inference           ####
#####################################

echo "==== Starting inference... ===="
python -u run_multi_react.py --dataset "$DATASET" --output "$OUTPUT_PATH" --max_workers $MAX_WORKERS --model $MODEL_PATH --temperature $TEMPERATURE --roll_out_count $ROLLOUT_COUNT


#####################################
### 4. Start evaluation          ####
#####################################

SUMMARY_PATH="${OUTPUT_PATH}/${DATASET}_summary.jsonl"
MODEL_NAME=$(basename "${MODEL_PATH}") 
PREDICTION_PATH="${OUTPUT_PATH}/${MODEL_NAME}/${DATASET}"

echo "Evaluating predictions in $PREDICTION_PATH"
python evaluate.py --input_folder ${PREDICTION_PATH} --restore_result_path ${SUMMARY_PATH} --dataset ${DATASET} --evaluation_mode $EVAL_MODE

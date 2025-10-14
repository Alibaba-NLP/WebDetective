#!/usr/bin/env bash
# kill_vllm.sh —— 安全结束 vLLM / MCP 相关服务并释放端口
# 仅使用 netstat 查询占用端口

set -euo pipefail

kill_by_pattern() {
    local pattern="$1"
    local desc="$2"

    local pids
    pids=$(pgrep -f "$pattern" || true)

    if [[ -n "$pids" ]]; then
        echo "🔹 Killing $desc (pattern: $pattern)"
        echo "$pids" | xargs -r ps -fp
        echo "$pids" | xargs -r kill -9
    else
        echo "⭕ No process found for: $desc"
    fi
}

# ==== 按进程关键字杀进程 ====
kill_by_pattern "vllm serve" "vLLM Server"
kill_by_pattern "multiprocess" "vLLM Server"
kill_by_pattern "api_server.py" "API Proxy Server"
kill_by_pattern "deploy_server.sh" "MCP Deploy Script"
kill_by_pattern "mcp_server.py" "MCP Server"
kill_by_pattern "gunicorn.*mcp" "Gunicorn MCP Server"
kill_by_pattern "uvicorn.*mcp" "Uvicorn MCP Server"

# ==== 检测&释放端口（使用 netstat）====
PORTS_TO_CLEAR=(30008 1234)

for port in "${PORTS_TO_CLEAR[@]}"; do
    pid=$(netstat -tulnp 2>/dev/null | grep ":$port " | awk '{print $7}' | cut -d/ -f1 | grep -E '^[0-9]+$' || true)
    if [[ -n "$pid" ]]; then
        echo "🚫 Port $port in use by PID(s): $pid — killing..."
        kill -9 $pid || true
    else
        echo "✅ Port $port is free"
    fi
done

echo "🎯 All vLLM / MCP processes stopped and target ports freed."

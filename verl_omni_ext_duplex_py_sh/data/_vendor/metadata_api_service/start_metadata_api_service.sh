#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${METADATA_API_REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"

COMMAND="${1:-start}"

DATA_DIR="${METADATA_API_DATA_DIR:-/user/xubokai/metadata_service_data}"
HOST="${METADATA_API_HOST:-0.0.0.0}"
PORT="${METADATA_API_PORT:-8765}"
PYTHON_BIN="${METADATA_API_PYTHON_BIN:-python}"
INSTALL_DEPS="${METADATA_API_INSTALL_DEPS:-1}"
ACTIVATE_PATH="${METADATA_API_ACTIVATE_PATH:-/root/minicpmo/bin/activate}"
SERVICE_REQUIREMENTS_PATH="${METADATA_API_SERVICE_REQUIREMENTS_PATH:-${SCRIPT_DIR}/requirements-service.txt}"
DAEMONIZE="${METADATA_API_DAEMONIZE:-0}"

DB_PATH="${METADATA_API_DB_PATH:-${DATA_DIR}/metadata.sqlite3}"
LOG_DIR="${METADATA_API_LOG_DIR:-${DATA_DIR}/logs}"
RUN_DIR="${METADATA_API_RUN_DIR:-${DATA_DIR}/run}"
LOG_FILE="${METADATA_API_LOG_FILE:-${LOG_DIR}/metadata_api.log}"
PID_FILE="${METADATA_API_PID_FILE:-${RUN_DIR}/metadata_api.pid}"

HEALTH_HOST="${METADATA_API_HEALTH_HOST:-127.0.0.1}"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/healthz"
STARTUP_TIMEOUT_SEC="${METADATA_API_STARTUP_TIMEOUT_SEC:-30}"
LOG_TAIL_LINES="${METADATA_API_LOG_TAIL_LINES:-200}"

print_current_ip() {
    local current_ip=""

    if command -v hostname >/dev/null 2>&1; then
        current_ip="$(hostname -I 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i !~ /^127\./) {print $i; exit}}')"
    fi

    if [[ -z "${current_ip}" ]] && command -v ip >/dev/null 2>&1; then
        current_ip="$(ip route get 1 2>/dev/null | awk '{for (i = 1; i <= NF; i++) if ($i == "src") {print $(i + 1); exit}}')"
    fi

    if [[ -z "${current_ip}" ]]; then
        current_ip="unknown"
    fi

    echo "当前地址: ${current_ip}:${PORT}"
}

print_current_ip

usage() {
    cat <<'EOF'
Usage:
  metadata_api_service/start_metadata_api_service.sh start
  metadata_api_service/start_metadata_api_service.sh stop
  metadata_api_service/start_metadata_api_service.sh restart
  metadata_api_service/start_metadata_api_service.sh status
  metadata_api_service/start_metadata_api_service.sh logs
  metadata_api_service/start_metadata_api_service.sh run

Default data directory:
  /user/xubokai/metadata_service_data

Common overrides:
  METADATA_API_DATA_DIR=/path/to/data
  METADATA_API_DB_PATH=/path/to/metadata.sqlite3
  METADATA_API_HOST=0.0.0.0
  METADATA_API_PORT=8765
  METADATA_API_PYTHON_BIN=/path/to/python
  METADATA_API_REPO_ROOT=/path/to/modelbest-audio-dataset
  METADATA_API_INSTALL_DEPS=1
  METADATA_API_ACTIVATE_PATH=/root/minicpmo/bin/activate
  METADATA_API_SERVICE_REQUIREMENTS_PATH=/path/to/requirements-service.txt
  METADATA_API_DAEMONIZE=0
EOF
}

ensure_dirs() {
    mkdir -p "$(dirname -- "${DB_PATH}")" "${LOG_DIR}" "${RUN_DIR}"
    touch "${LOG_FILE}"
}

pid_from_file() {
    if [[ -f "${PID_FILE}" ]]; then
        tr -d '[:space:]' < "${PID_FILE}"
    fi
}

is_running() {
    local pid
    pid="$(pid_from_file)"
    if [[ -z "${pid}" ]]; then
        return 1
    fi
    kill -0 "${pid}" 2>/dev/null
}

cleanup_stale_pid() {
    if [[ -f "${PID_FILE}" ]] && ! is_running; then
        rm -f "${PID_FILE}"
    fi
}

print_config() {
    cat <<EOF
repo_root=${REPO_ROOT}
python_bin=${PYTHON_BIN}
install_deps=${INSTALL_DEPS}
activate_path=${ACTIVATE_PATH}
service_requirements_path=${SERVICE_REQUIREMENTS_PATH}
daemonize=${DAEMONIZE}
data_dir=${DATA_DIR}
db_path=${DB_PATH}
log_file=${LOG_FILE}
pid_file=${PID_FILE}
listen=${HOST}:${PORT}
health_url=${HEALTH_URL}
EOF
}

prepare_python_env() {
    if [[ "${INSTALL_DEPS}" != "1" ]]; then
        return 0
    fi

    if [[ ! -f "${ACTIVATE_PATH}" ]]; then
        echo "未找到 activate 脚本: ${ACTIVATE_PATH}" >&2
        return 1
    fi

    if [[ ! -f "${SERVICE_REQUIREMENTS_PATH}" ]]; then
        echo "未找到服务依赖文件: ${SERVICE_REQUIREMENTS_PATH}" >&2
        return 1
    fi

    # shellcheck disable=SC1090
    source "${ACTIVATE_PATH}"
    echo "开始安装 metadata api service 依赖: ${SERVICE_REQUIREMENTS_PATH}"
    "${PYTHON_BIN}" -m pip install -r "${SERVICE_REQUIREMENTS_PATH}"
}

health_check() {
    "${PYTHON_BIN}" - "${HEALTH_URL}" <<'PY'
import json
import sys
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=2) as resp:
        if resp.status != 200:
            raise RuntimeError(f"unexpected status: {resp.status}")
        payload = json.loads(resp.read().decode("utf-8"))
        if payload.get("status") != "ok":
            raise RuntimeError(f"unexpected payload: {payload}")
except Exception:
    sys.exit(1)
PY
}

wait_for_healthy() {
    local i
    for ((i=0; i<STARTUP_TIMEOUT_SEC; i++)); do
        if health_check; then
            return 0
        fi
        sleep 1
    done
    return 1
}

start_service() {
    cleanup_stale_pid
    if is_running; then
        echo "metadata api service 已经在运行, pid=$(pid_from_file)"
        print_config
        return 0
    fi

    ensure_dirs
    cd "${REPO_ROOT}"
    prepare_python_env

    if [[ "${DAEMONIZE}" == "1" ]]; then
        nohup env \
            METADATA_API_DB_PATH="${DB_PATH}" \
            METADATA_API_HOST="${HOST}" \
            METADATA_API_PORT="${PORT}" \
            "${PYTHON_BIN}" -m metadata_api_service >>"${LOG_FILE}" 2>&1 &

        local pid="$!"
        echo "${pid}" > "${PID_FILE}"

        if wait_for_healthy; then
            echo "metadata api service 启动成功, pid=${pid}"
            print_config
            return 0
        fi

        echo "metadata api service 启动失败，请检查日志: ${LOG_FILE}" >&2
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
        rm -f "${PID_FILE}"
        tail -n "${LOG_TAIL_LINES}" "${LOG_FILE}" || true
        return 1
    fi

    echo "$$" > "${PID_FILE}"
    echo "metadata api service 将以前台模式启动"
    print_config
    exec env \
        METADATA_API_DB_PATH="${DB_PATH}" \
        METADATA_API_HOST="${HOST}" \
        METADATA_API_PORT="${PORT}" \
        "${PYTHON_BIN}" -m metadata_api_service
}

stop_service() {
    cleanup_stale_pid
    if ! is_running; then
        echo "metadata api service 未运行"
        rm -f "${PID_FILE}"
        return 0
    fi

    local pid
    pid="$(pid_from_file)"
    kill "${pid}"

    local i
    for ((i=0; i<20; i++)); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            rm -f "${PID_FILE}"
            echo "metadata api service 已停止, pid=${pid}"
            return 0
        fi
        sleep 1
    done

    echo "metadata api service 停止超时, 请手动检查 pid=${pid}" >&2
    return 1
}

status_service() {
    cleanup_stale_pid
    if is_running; then
        echo "metadata api service 正在运行, pid=$(pid_from_file)"
    else
        echo "metadata api service 未运行"
    fi
    print_config
}

logs_service() {
    ensure_dirs
    tail -n "${LOG_TAIL_LINES}" -f "${LOG_FILE}"
}

run_foreground() {
    ensure_dirs
    cd "${REPO_ROOT}"
    prepare_python_env
    export METADATA_API_DB_PATH="${DB_PATH}"
    export METADATA_API_HOST="${HOST}"
    export METADATA_API_PORT="${PORT}"
    exec "${PYTHON_BIN}" -m metadata_api_service
}

case "${COMMAND}" in
    start)
        start_service
        ;;
    stop)
        stop_service
        ;;
    restart)
        stop_service || true
        start_service
        ;;
    status)
        status_service
        ;;
    logs)
        logs_service
        ;;
    run)
        run_foreground
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        echo "未知命令: ${COMMAND}" >&2
        usage >&2
        exit 1
        ;;
esac

#!/bin/bash

SESSION_NAME="whisper_server"
ENV_NAME="whisper"
DIR_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"

start_server() {
    # Check if session already exists
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[-] Server is already running in tmux session '$SESSION_NAME'."
        echo "    Use './run.sh stop' to terminate it, or 'tmux attach -t $SESSION_NAME' to view it."
        exit 1
    fi

    echo "[+] Starting Whisper Server in tmux session '$SESSION_NAME'..."
    
    # Create a new detached tmux session
    tmux new-session -d -s "$SESSION_NAME"
    
    # Send commands to activate conda and start the server
    tmux send-keys -t "$SESSION_NAME" "eval \"\$(conda shell.bash hook)\"" C-m
    tmux send-keys -t "$SESSION_NAME" "conda activate $ENV_NAME" C-m
    tmux send-keys -t "$SESSION_NAME" "cd $DIR_PATH" C-m
    tmux send-keys -t "$SESSION_NAME" "python server.py" C-m
    
    echo "[+] Server successfully started in the background!"
    echo "    To view logs, run:   tmux attach -t $SESSION_NAME"
    echo "    To detach from logs: press Ctrl+b, then d"
}

stop_server() {
    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[+] Stopping Whisper Server..."
        # Gently terminate the python process via Ctrl+C, just in case
        tmux send-keys -t "$SESSION_NAME" C-c
        sleep 2
        # Kill the tmux session entirely
        tmux kill-session -t "$SESSION_NAME"
        echo "[+] Server terminated."
    else
        echo "[-] Server is not currently running."
    fi
}

case "$1" in
    start)
        start_server
        ;;
    stop)
        stop_server
        ;;
    restart)
        stop_server
        sleep 1
        start_server
        ;;
    status)
        if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
            echo "[+] Server IS RUNNING (tmux session: $SESSION_NAME)"
        else
            echo "[-] Server IS DOWN"
        fi
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status}"
        exit 1
esac

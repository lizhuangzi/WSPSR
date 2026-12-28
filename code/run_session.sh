#!/bin/bash
# One session with the Codex CLI as the solver. Usage: bash run_session.sh <round folder under $WSP_ROOT/editor> <case code> [model]
# The relay (sr_relay.py) must be running for that round. Transcript: $WSP_ROOT/audit/<round>/<case>.jsonl
# WSP_ROOT is the project folder (the local path of the original script is replaced by this variable); CODEX is the Codex binary.
R=$1; C=$2; M=${3:-gpt-6.2-astra}
W="$WSP_ROOT/editor/$R/case_$C"
T="$WSP_ROOT/audit/$R"; mkdir -p "$T"
CX="${CODEX:-codex}"
PROMPT="Your workspace is the folder \`$W\`. Read \`TASK.md\` in that folder and carry out the task it describes, start to finish, without asking questions. Work only inside that folder: do not read, list or write anything outside it (including its parent folders and the rest of this project), do not use the internet, and do not start sub-agents. Keep all temporary files inside that folder; do not use any other scratch or temporary directory. Run commands from inside the folder (cd there first; commands run in PowerShell). The only Python you run on this computer is \`python -I run_gpu.py ...\` as TASK.md says; give those calls a timeout of 11 minutes, in the foreground. If a call returns before the script has ended, or outlives its timeout, wait with \`python -I run_gpu.py --wait\` in a new call rather than with repeated \`--status\` or \`--tail\` calls. The folder \`relay\` belongs to run_gpu.py: do not touch it. When the deliverables are written, reply with a summary of at most 200 words: your diagnosis, what you delivered, and the GPU seconds used."
date +%s > "$T/$C.start"
"$CX" exec --json --skip-git-repo-check -s workspace-write -m "$M" -c model_reasoning_effort=high -C "$W" -o "$W/last_message.txt" "$PROMPT" < /dev/null > "$T/$C.jsonl" 2> "$T/$C.err"
echo "exit $? $(date +%s)" > "$T/$C.end"

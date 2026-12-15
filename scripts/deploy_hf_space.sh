#!/usr/bin/env bash
set -euo pipefail

# Deploy the current branch of neural-sim to a Hugging Face Docker Space.
#
# Usage:
#   HF_TOKEN=hf_xxx ./scripts/deploy_hf_space.sh <hf-username>/<space-name>
#
# Requirements: git, curl, and an HF write token in $HF_TOKEN.

SPACE_ID="${1:-}"
BRANCH="${2:-$(git rev-parse --abbrev-ref HEAD)}"

if [[ -z "${SPACE_ID}" || "${SPACE_ID}" != */* ]]; then
  echo "Usage: HF_TOKEN=hf_xxx $0 <hf-username>/<space-name> [branch]" >&2
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "Error: HF_TOKEN environment variable is required (with write scope)." >&2
  exit 1
fi

OWNER="${SPACE_ID%%/*}"
NAME="${SPACE_ID#*/}"

echo "[1/2] Ensuring Hugging Face Docker Space '${SPACE_ID}' exists..."
HTTP_CODE="$(curl -sS -o /tmp/hf_space_resp.json -w "%{http_code}" \
  -X POST "https://huggingface.co/api/repos/create" \
  -H "Authorization: Bearer ${HF_TOKEN}" \
  -H "Content-Type: application/json" \
  -d "{\"type\":\"space\",\"name\":\"${NAME}\",\"organization\":\"${OWNER}\",\"sdk\":\"docker\",\"private\":false}")" || true

if [[ "${HTTP_CODE}" == "200" || "${HTTP_CODE}" == "201" ]]; then
  echo "  Created Space: https://huggingface.co/spaces/${SPACE_ID}"
elif [[ "${HTTP_CODE}" == "409" ]]; then
  echo "  Space already exists — will update it."
else
  # Retry without organization field when OWNER is the authenticated personal account
  HTTP_CODE2="$(curl -sS -o /tmp/hf_space_resp.json -w "%{http_code}" \
    -X POST "https://huggingface.co/api/repos/create" \
    -H "Authorization: Bearer ${HF_TOKEN}" \
    -H "Content-Type: application/json" \
    -d "{\"type\":\"space\",\"name\":\"${NAME}\",\"sdk\":\"docker\",\"private\":false}")" || true
  if [[ "${HTTP_CODE2}" != "200" && "${HTTP_CODE2}" != "201" && "${HTTP_CODE2}" != "409" ]]; then
    echo "  Warning: create API returned HTTP ${HTTP_CODE}/${HTTP_CODE2}: $(cat /tmp/hf_space_resp.json)" >&2
  fi
fi
rm -f /tmp/hf_space_resp.json

echo "[2/2] Pushing branch '${BRANCH}' -> https://huggingface.co/spaces/${SPACE_ID} (main)..."
ASKPASS_SCRIPT="$(mktemp)"
trap 'rm -f "${ASKPASS_SCRIPT}"' EXIT
chmod 700 "${ASKPASS_SCRIPT}"
cat > "${ASKPASS_SCRIPT}" <<'EOF'
#!/usr/bin/env sh
case "$1" in
  *Username*) echo "__token__" ;;
  *) echo "${HF_TOKEN}" ;;
esac
EOF

GIT_ASKPASS="${ASKPASS_SCRIPT}" GIT_TERMINAL_PROMPT=0 \
  git push --force "https://huggingface.co/spaces/${SPACE_ID}" "${BRANCH}:refs/heads/main"

echo "Done! Track your live build at: https://huggingface.co/spaces/${SPACE_ID}"

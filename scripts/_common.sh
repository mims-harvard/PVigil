# Sourced by the other scripts. Resolves the repository root and checks that the
# variables a run needs are actually set, because verl's failure mode for an
# unset ${oc.env:...} is a stack trace a hundred lines from the cause.
set -euo pipefail

PVIGIL_ROOT="${PVIGIL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PVIGIL_ROOT
export PYTHONPATH="${PVIGIL_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [ -f "${PVIGIL_ROOT}/.env" ]; then
    set -a; . "${PVIGIL_ROOT}/.env"; set +a
fi

require() {
    local missing=0
    for v in "$@"; do
        if [ -z "${!v:-}" ]; then
            echo "[pvigil] required variable $v is not set" >&2
            missing=1
        fi
    done
    if [ "$missing" -ne 0 ]; then
        echo "[pvigil] copy .env.template to .env and fill it in, or export the" >&2
        echo "[pvigil] variables above. See guide/configuration.md." >&2
        exit 2
    fi
}

atlas_up() {
    local url="${PVATLAS_BASE_URL:?PVATLAS_BASE_URL is not set}"
    if ! curl -sSf --max-time 10 "${url}/health" >/dev/null 2>&1; then
        echo "[pvigil] PVAtlas is not answering at ${url}" >&2
        echo "[pvigil] Start it first — see the PVAtlas repository. Training without" >&2
        echo "[pvigil] it does not fail loudly: the agent gets empty tool results and" >&2
        echo "[pvigil] learns to answer from parametric memory instead." >&2
        exit 3
    fi
    echo "[pvigil] PVAtlas ok at ${url}"
}

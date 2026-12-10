#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd "$(dirname "$0")" && pwd)
case ${1:-} in
    --full|--quick)
        window=${1#--}
        shift
        output=${1:?specify a result directory}
        shift
        python3 "$code_dir/cluster/matrix.py" "$output" --window "$window" "$@"
        exec python3 "$code_dir/cluster/score.py" "$output"
        ;;
    *) echo "Usage: $0 --full|--quick OUTPUT [matrix options]" >&2; exit 2 ;;
esac

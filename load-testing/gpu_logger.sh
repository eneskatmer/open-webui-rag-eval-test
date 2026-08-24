#!/usr/bin/env bash
set -euo pipefail

OUTPUT="${1:-gpu_log.csv}"
INTERVAL="${2:-1}"
DURATION="${3:-60}"

if ! command -v nvidia-smi &> /dev/null; then
    echo "HATA: nvidia-smi bulunamadı."
    exit 1
fi

echo "timestamp,gpu_util_percent,mem_used_mib,mem_total_mib,power_draw_w,temp_c" > "$OUTPUT"
echo "[+] Loglama başladı -> $OUTPUT  (interval=${INTERVAL}s, sure=${DURATION}s)"

END=$((SECONDS + DURATION))
while [ $SECONDS -lt $END ]; do
    TS=$(date +"%Y-%m-%dT%H:%M:%S.%3N")
    LINE=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
        --format=csv,noheader,nounits | head -n1)
    echo "$TS,$LINE" >> "$OUTPUT"
    sleep "$INTERVAL"
done

echo "[+] Loglama tamamlandı: $OUTPUT"

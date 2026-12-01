#!/bin/bash
# Source-able guard: refuse to run if [now, now + $1 minutes] touches the
# nightly window 23:30-01:30 America/New_York (the production pipeline's GPUs).
# Usage: source window_guard.sh <expected_minutes>
_need=${1:-120}
_now=$(TZ=America/New_York date +%s)
_today=$(TZ=America/New_York date +%Y-%m-%d)
_ws=$(TZ=America/New_York date -d "$_today 23:30" +%s)
_we_prev=$(TZ=America/New_York date -d "$_today 01:30" +%s)
_end=$((_now + _need * 60))
if [ "$_now" -lt "$_we_prev" ] || [ "$_end" -gt "$_ws" ]; then
    echo "WINDOW GUARD: $(TZ=America/New_York date) + ${_need}m overlaps the 23:30-01:30 ET nightly window - refusing to run."
    exit 3
fi
echo "window guard ok: $(TZ=America/New_York date +%H:%M) ET + ${_need}m ends before 23:30"

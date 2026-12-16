#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Usage: perf-gate-fetch-base.sh DIR PREFIX [SECONDS]
#
# The perf gate's --fetch-base in CI: unpacks into DIR the newest artifact
# of this workflow run whose name starts with PREFIX (the perf-gate-base
# job's base, measured while the gate measured the tree; one per attempt,
# perf-gate-base-ATTEMPT). Any attempt's will do: the gate takes a base only
# for its own base commit (perf-gate.py measured_beside), so a re-run of the
# gate alone takes the base the first attempt measured. Waits only while
# the base job runs in this attempt, and at most SECONDS (300): with none
# found, it exits with status 1 and the gate measures the base itself,
# within its job's timeout. Needs GH_TOKEN with actions: read.
set -u
dir="$1"
prefix="$2"
deadline=$(($(date +%s) + ${3:-300}))
api="repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"

fetch() {
    id="$(gh api "$api/artifacts?per_page=100" --jq "[.artifacts[] | select(.expired | not)
        | select(.name | startswith(\"$prefix\"))] | max_by(.created_at) | .id // empty")" || return 1
    [ -n "$id" ] || return 1
    zip="$(mktemp)"
    gh api "repos/$GITHUB_REPOSITORY/actions/artifacts/$id/zip" > "$zip" \
        && mkdir -p "$dir" && python3 -m zipfile -e "$zip" "$dir"
}

while :; do
    if fetch; then
        echo "fetched the base ($prefix*)"
        exit 0
    fi
    status="$(gh api "$api/attempts/$GITHUB_RUN_ATTEMPT/jobs" --paginate \
        --jq '.jobs[] | select(.name | startswith("perf gate base")) | .status')"
    case "$status" in
        queued | in_progress | waiting | pending | requested) ;;
        completed)
            fetch && exit 0
            echo "the perf-gate-base job finished without a base"
            exit 1
            ;;
        *)
            echo "no perf-gate-base job in this attempt, and no base from an earlier one"
            exit 1
            ;;
    esac
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "no base after waiting"
        exit 1
    fi
    sleep 15
done

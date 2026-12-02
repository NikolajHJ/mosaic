#!/usr/bin/env bash
set -euo pipefail
: "${LSB_JOBID:?Requires a scheduled DTU job}"

guard_dir=$(cd -- "$(dirname -- "$0")" && pwd)
expected_home=$1
reserve_mib=$2
output_mib=$3
pilot=$4
shift 4
[[ "$HOME" == "$expected_home" && -r "$guard_dir/storage_accounting.py" ]]

python3 - "$guard_dir" "$reserve_mib" "$output_mib" "$pilot" <<'PY'
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

source, reserve, output, pilot = sys.argv[1:]
sys.path.insert(0, source)
from storage_accounting import exploratory_quota

root = Path("/work3/s234818")
quota, notes = exploratory_quota(root)
headroom = quota["available_bytes"] if quota else None
if headroom is None:
    command = ["beegfs-ctl", "--getquota", "--uid", str(os.getuid()), "--storagepoolid=6",
               "--csv", "--cfgFile=/etc/beegfs/beegfs-client4.conf"]
    try:
        reply = subprocess.run(command, capture_output=True, text=True, timeout=20, check=True)
        name, uid, used, limit, *_ = reply.stdout.splitlines()[-1].split(",")
        if uid == str(os.getuid()) and limit.isdecimal() and used.isdecimal():
            headroom = int(limit) - int(used)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
        notes.append(f"Direct pool 6 quota check failed: {error}")
required = (int(reserve) + int(output)) * 1024**2
print(json.dumps(dict(work3_headroom_bytes=headroom, work3_required_bytes=required, notes=notes)), flush=True)
if headroom is None or min(headroom, shutil.disk_usage(root).free) < required:
    raise SystemExit("Work3 quota cannot cover this retry while keeping the agreed buffer")
if pilot != "-":
    result = json.loads(Path(pilot).read_bytes())
    if result["updates"] < 1 or result["native_shutdown"] != "graceful":
        raise SystemExit("Timed pilot finished without a committed update and clean shutdown")
PY

exec "$@"

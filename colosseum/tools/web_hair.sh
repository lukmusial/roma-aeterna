#!/bin/bash
# web_hair.sh [steps] [figures]: mesh hair for the browser version's figures, from the grooms the Mac version wears.
#   steps    a list of: export heads build check import dress (default: all of them)
#   figures  default: Hadrian GuardA GuardB Gladiator
# "dress" puts the hair on the figures of the web map as it stands; ue/scripts/web_arch.py does the same whenever it makes
# that map again.
# Everything it makes is made from MetaHuman library strands: it stays in assets/emperor/web_hair and /Game/Web/Hair,
# neither of them in the repository. Run it under colosseum.lock (the import writes to Content).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STEPS="${1:-export heads build check import dress}"
FIGURES="${2:-Hadrian GuardA GuardB Gladiator}"
PY="$ROOT/tools/polychromy_venv/bin/python"
BLENDER="${BLENDER:-blender}"
WORK="$ROOT/assets/emperor/web_hair/work"
mkdir -p "$WORK"
. "$ROOT/../shared/tools/ue_env.sh"
ue() {
    COLOSSEUM_WEB_HAIR=$1 timeout -k 60 2400 "$UE_CMD" "$ROOT/ue/Colosseum/Colosseum.uproject" -run=pythonscript \
        -script="$ROOT/ue/scripts/web_hair.py" -AllowCommandletRendering -unattended -nosplash -stdout > "$WORK/$1.log" 2>&1 || true
    grep "web hair:" "$WORK/$1.log" | sed 's/.*web hair: //' | sort -u
    grep -q "web hair: done: $1" "$WORK/$1.log" || { echo "the $1 step failed: $WORK/$1.log"; exit 1; }
}
blend() {
    "$BLENDER" -b --factory-startup --python-exit-code 1 -P "$ROOT/blender/web_hair.py" -- "$@" > "$WORK/blender_$1_$2.log" 2>&1 || { tail -5 "$WORK/blender_$1_$2.log"; return 1; }
    grep "^\[web_hair\]" "$WORK/blender_$1_$2.log" || true
}
# one figure a process, side by side
each() {
    local pids="" f p bad=0
    for f in $FIGURES; do "$@" "$f" & pids="$pids $!"; done
    for p in $pids; do wait "$p" || bad=1; done
    return $bad
}
build() { "$PY" "$ROOT/tools/web_hair.py" "$1" && blend finish "$1"; }
for s in $STEPS; do
    echo "== $s"
    case $s in
        export) ue export ;;
        heads)
            for m in "$WORK"/*.fbx; do blend prepare "$(basename "$m" .fbx)"; done
            for f in $FIGURES; do case $f in Gladiator) ;; *) blend move "$f" ;; esac; done ;;
        build) each build ;;
        check) each blend check ;;
        import|dress) ue $s ;;
        *) echo "unknown step $s"; exit 1 ;;
    esac
done

#!/bin/sh
# Nine independent renders in parallel (one per CPU core). On a GPU, run them one after another instead.
cd "$(dirname "$0")/.." && mkdir -p results/render
PY=${PY:-.venv/bin/python}
$PY -c "from sofia_acoustics import lower; lower.build('f32')"   # compile once before forking
for k in 0 1 2 3 4 5; do $PY scripts/render.py survey $k > results/render/survey_$k.log 2>&1 & done
$PY scripts/render.py music bach > results/render/music_bach.log 2>&1 &
$PY scripts/render.py music pianos > results/render/music_pianos.log 2>&1 &
$PY scripts/render.py tones > results/render/tones.log 2>&1 &
wait
echo all done

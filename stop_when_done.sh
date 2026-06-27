#!/bin/bash
# Frees the L4 (stops CU burn) once the supervisor has finished and grabbed all artifacts.
set -u
PROJ="/Users/mintesnotebanksirabiza/Desktop/Bereket's assignment/dp"
cd "$PROJ" || exit 1
# wait until the supervisor loop exits (it does final_grab right before this line appears)
while ! grep -q "supervisor exiting" supervisor.log 2>/dev/null; do sleep 60; done
sleep 10
colab --auth=adc stop -s dp >> supervisor.log 2>&1
echo "$(date '+%H:%M:%S') session stopped by stop_when_done" >> supervisor.log

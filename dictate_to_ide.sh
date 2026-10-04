#!/bin/bash
# Record audio with correct format
./record_voice.sh
# Transcribe with Moonshine
TEXT=$(python3 ./transcribe_froshine.py)
# Type into IDE
xdotool type --delay 0 "$TEXT"
#!/bin/bash
umask 077
OUTPUT_FILE="input.wav"
# Record with 16kHz sampling rate (required by Moonshine)
arecord -d 15 -f S16_LE -r 16000 "$OUTPUT_FILE"
#!/usr/bin/env bash
set -e
python -m hallucination_creativity.experiments.run_biomed
echo "Biomed experiments done. See results/ and figures/."

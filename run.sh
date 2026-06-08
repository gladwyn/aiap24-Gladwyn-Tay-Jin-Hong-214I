#!/bin/bash
# The line above is a shebang, telling the system to use the bash shell

mkdir -p data
curl -L "https://techassessment.blob.core.windows.net/aiap24-assessment-data/delivery.db" -o data/delivery.db

set -e  # exit immediately on error

echo "=========================================="
echo "  MoveEasy Delivery Rating ML Pipeline"
echo "=========================================="


# Run the pipeline
python src/main.py "$@"

echo ""
echo "Pipeline finished. Check ml_experiments.log for details."

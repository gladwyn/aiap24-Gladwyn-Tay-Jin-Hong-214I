#!/bin/bash
# The line above is a shebang, telling the system to use the bash shell

mkdir -p data
curl -L "https://techassessment.blob.core.windows.net/aiap24-assessment-data/delivery.db" -o data/delivery.db

python3 src/model.py

#!/bin/bash
# run.sh
# Executes the MoveEasy end-to-end ML pipeline.
# Dependencies are installed separately via requirements.txt (handled by CI).
#
# Usage:
#   bash run.sh                        # default config
#   bash run.sh --config config.json   # explicit config path

set -e  # exit immediately on error

echo "=========================================="
echo "  MoveEasy Delivery Rating ML Pipeline"
echo "=========================================="


# Run the pipeline
python src/main.py "$@"

echo ""
echo "Pipeline finished. Check ml_experiments.log for details."

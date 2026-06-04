#!/bin/bash
# The line above is a shebang, telling the system to use the bash shell

mkdir -p data
curl -L "https://techassessment.blob.core.windows.net/aiap24-assessment-data/delivery.db" -o data/delivery.db

python3 src/preprocessing.py
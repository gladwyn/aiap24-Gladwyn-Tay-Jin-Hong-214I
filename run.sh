#!/bin/bash
# The line above is a shebang, telling the system to use the bash shell

mkdir -p data
curl -L "https://techassessment.blob.core.windows.net/aiap23-assessment-data/online_shopping.db" -o data/online_shopping.db

python3 src/models.py

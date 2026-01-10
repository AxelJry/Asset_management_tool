#!/bin/bash

# Se placer à la racine du projet
cd "$(dirname "$0")/.."

# Lancer le report quotidien
python scripts/daily_report.py --period 6mo --outdir reports

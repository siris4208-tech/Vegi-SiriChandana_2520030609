# Week 12 - Experiment 12

Status: Completed

## Selected Generation Defaults

- Model: llama3.2:1b
- Setting: C
- Temperature: 1.0
- Top-k: 60
- Top-p: 0.95

## Experimental Results

| Setting | Hit Rate | Latency (ms) | Tokens/sec |
|---|---:|---:|---:|
| A | 77.78% | 7223.50 | 23.27 |
| B | 83.33% | 7523.06 | 20.60 |
| C | 83.33% | 7430.53 | 20.86 |

Setting C achieved the same hit rate as B, with lower latency and higher token generation speed.

## Project Files

- app.py - Selects the recommended configuration.
- evalkit.py - Runs the evaluation.
- golden.json - Evaluation questions.
- config.py - Selected generation defaults.
- sweep_raw.csv - Raw measurements.
- sweep_summary.csv - Summary measurements.
- ADR-001.md - Accepted decision record.
- requirements.txt - Dependencies.

## Release

- Version: v0.2
- Decision: Accepted
- Selected configuration: Setting C

## Limitations

- Three evaluation questions.
- Six runs per setting.
- Keyword hit rate does not fully measure answer quality.
- Cost was not measured.
- Sampling parameters were changed together.

---
title: RiskGate Arena
emoji: 🛡️
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.33.1
app_file: app.py
pinned: true
license: apache-2.0
short_description: Leaderboard for guards that check AI agent payments
tags:
  - leaderboard
  - agents
  - payments
  - security
  - stablecoin
---

# RiskGate Arena

A monthly, open leaderboard for anything that decides whether an AI agent should pay: rule engines, models,
whole agents. Inputs are public; answers stay on the server until the month ends, then the round's seed is
published so every score can be re-checked.

Secrets: `ARENA_SECRET` (long random string), `HF_TOKEN` (write access to the results dataset).
Variable: `RESULTS_REPO` (default `sriram1983007/riskgate-arena-results`).

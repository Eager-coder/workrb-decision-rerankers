# Article 3 — paid API spend

Cap $10, target ≤ $5. Local models cost $0. Log every paid run: date, model, calls, input tokens, cost (usage.cost).

| Date | What | Model | Requests | Input tokens | Cost ($) |
|---|---|---|---|---|---|
| 2026-12-09 | M1 Decisions format probe | `nace-ai/drex-v1.5` | 1 | 317 | 0.00001268 | |

Total: $0.00001268

## GPU rental (NVIDIA Brev, paid from the author's HackAlem AI coupon, $50; not part of the $10 API cap)
Stop and ask the author if this would exceed $30 (DECISIONS 2026-12-10). Instance `art3-l40s`, type `l40s-48gb.1x`
(Crusoe, 1× L40S 48 GB, 8 vCPU), $1.74/h while running.

| Instance | Started (Asia/Almaty) | Stopped | Hours | Cost ($) | Used for |
|---|---|---|---|---|---|
| art3-l40s | 2026-12-10 00:24 | 2026-12-10 04:02 (stopped) | 3.63 | ~$6.32 | setup, GPU–Mac agreement, M1 screen, M2 grid |
| art3-l40s-b | 2026-12-10 02:50 | 2026-12-10 03:09 (stopped) | ~0.3 | ~$0.55 | setup, A–B agreement (88/88 identical); restarted for the test run |

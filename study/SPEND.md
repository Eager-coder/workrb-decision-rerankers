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
| art3-l40s-b | 2026-12-10 02:50 | 2026-12-10 03:09 (stopped) | ~0.3 | ~$0.55 | setup, A–B agreement (88/88 identical) |
| art3-l40s (restart) | 2026-12-10 04:04 | 2026-12-10 09:08 (stopped; auto-stop failed on an expired Brev login, stopped by hand) | ~5.1 | ~$8.8 | recheck, M3 test jobs A |
| art3-l40s-b (restart) | 2026-12-10 04:04 | 2026-12-10 08:51 (stopped) | ~4.8 | ~$8.3 | recheck, M3 test jobs B |
| art3-l40s (restart 2) | 2026-12-10 ~12:00 | 2026-12-10 ~14:00 (stopped) | ~2.0 | ~$3.5 | † fp32 logit readout of bge and Qwen (val + test union batches) |

| art3-l40s (restart 3) | 2026-12-10 ~14:45 | 2026-12-10 18:05 (stopped by watcher) | ~3.3 | ~$5.8 | † item 4: Qwen3-VL-Reranker-2B fp32 logits, val + test |

Estimated from session times: GPU ≈ $33.3. Actual, from the author's Brev balance on 2026-12-10 evening ($12.66 left of
$50): ≈ $37.3 spent. The difference (≈ $4) is not itemised; likely causes are disk storage of stopped instances (exact
hourly rate unknown) and boot/stop minutes not counted above. Both instances deleted 2026-12-10 ~18:30 (author approved);
all GPU outputs are kept locally in `out/m3/scores/` and `out/x_logit/`. Stop rule raised to ~$33 by the author for item 4.

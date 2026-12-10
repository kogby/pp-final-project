# GB10 run log

每跑一次記一行。開跑前和跑完的 load 印在 log 的 `== before` 和 `== after` 底下。時間是 GB10 本機時間（CST）。

| 日期時間 | 實驗 / TAG | 跑了多久 | 開跑前 load | 別人的 GPU process | 備註 |
|---|---|---|---|---|---|
| 2026-12-04 18:57 | interference，1 輪 | 9 min | 0.14 | 無 | 結果改名為 `cards_dec4_single.csv` |
| 2026-12-06 14:20 | interference，3 輪，spin 綁 cpu17 | 23 min | 0.60 | 無 | |
| 2026-12-07 06:16 | E1（1k–64k）+ e3pilot-cap120 | 3 min | 0.29 | 無 | E1 到 32k 正常，64k 超過 40k context；E3 失敗，因為當時 trace 還沒傳上去 |
| 2026-12-07 06:22 | e3-tool30 | 2 h 46 min | 0.14 | 無 | Kogby；三組依序跑（tier1.sh） |
| 2026-12-07 09:08 | e3-tool120 | 3 h 15 min | 1.61 | 無 | 開跑前的 load 是上一組收尾 |
| 2026-12-07 12:24 | e3-tool600 | 3 h 19 min | 1.24 | 無 | |
| 2026-12-08 03:26 | e3-human30 | 2 h 49 min | 0.14 | 無 | Mark；沿用 Kogby 的 llama-server、模型和 Python；每組開跑前等 GPU 和其他 scaling run 結束 |
| 2026-12-08 06:14 | e3-human600 | 5 h 07 min | 1.14 | 無 | |
| 2026-12-08 11:21 | e3-ctx8k | 2 h 55 min | 1.40 | 無 | |
| 2026-12-08 14:16 | e3-s4 | 4 h 32 min | 1.40 | 無 | |
| 2026-12-08 18:49 | e3-tau1 | 1 h 04 min | 1.83 | 無 | |
| 2026-12-08 19:53 | e3-tau4 | 1 h 05 min | 1.14 | 無 | 每組的 tokens_match_solo 都是 True，slot 檔都有清乾淨 |
| 2026-12-09 10:08 | 補編 llama-bench；LLM 速率掃描 | 9 min | 0.08 | 無 | Kogby |
| 2026-12-09 10:17 | nsweep：N 1/2/4/8/12，naive / stagger / selective，8k | 3 h 11 min | 1.16 | 無 | 每組 tokens_match_solo 都是 True |
| 2026-12-11 02:31 | e3-ref-s0：tool120 設定、S=6、N 4/6、resident（同 e3-tool120 的 request） | 57 min | 0.30 | 無 | Kogby；`scripts/gb10/e3_final.sh` 第 1 組；tokens_match_solo 都是 True |
| 2026-12-11 03:28 | e3-rep-s1：S=2、N 4/6、resident/drop/tool、seed 1 | 1 h 14 min | （接續） | 無 | |
| 2026-12-11 04:42 | e3-rep-s2：同上、seed 2 | 1 h 46 min | （接續） | 無 | |
| 2026-12-11 06:28 | e3-ref-s1 / e3-ref-s2：S=6 參考點、--no-ideal | 16 / 23 min | （接續） | 無 | slot 檔都有清乾淨；跑完後 load 1.26 |

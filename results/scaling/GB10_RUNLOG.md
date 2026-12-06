# GB10 run log

每跑一次記一行。開跑前和跑完的 load 印在 log 的 `== before` 和 `== after` 底下。時間是 GB10 本機時間（CST）。

| 日期時間 | 實驗 / TAG | 跑了多久 | 開跑前 load | 別人的 GPU process | 備註 |
|---|---|---|---|---|---|
| 2026-12-04 18:57 | interference，1 輪 | 9 min | 0.14 | 無 | 結果改名為 `cards_dec4_single.csv` |
| 2026-12-06 14:20 | interference，3 輪，spin 綁 cpu17 | 23 min | 0.60 | 無 | |
| 2026-12-07 06:16 | E1（1k–64k）+ e3pilot-cap120 | 3 min | 0.29 | 無 | E1 到 32k 正常，64k 超過 40k context；E3 失敗，因為當時 trace 還沒傳上去 |
| 2026-12-07 06:22 | tier1：e3-tool30 / 120 / 600 | （跑中） | 0.17 | 無 | |

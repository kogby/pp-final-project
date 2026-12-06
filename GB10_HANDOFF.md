# GB10 Offload 量測交接計畫

最後更新：2026-12-07。所有指令都在 repo 根目錄下執行，路徑也都是相對於 repo。

> [!NOTE]
> **一句話**
> 在 GB10 上用 llama.cpp 重播真實 coding agent 的 trace，比較五種 KV 處理方式（不換出、丟掉重算、三種搬到 SSD 的策略）。要回答的是：在什麼情境下 offload 划算、能快多少、代價多大。
> 用你自己的 GB10 帳號：先照第 3 節裝環境，再照第 5 節跑實驗，最後照第 8 節畫圖，把結果和圖用 PR 送回來。

## 1. 要回答的問題

| 情境軸 | 要看的問題 | 對應的參數 |
|---|---|---|
| 超額程度 N/S | agent 數比 slot 多越多，offload 的好處是變大，還是被搬運造成的停頓吃掉？ | `--slots`、`--n` |
| 工具閒置多長 | 工具跑得越久，slot 閒置越久，offload 應該越划算。實際上是不是這樣？ | `--max-tool-s` |
| 等人多久 | 使用者回覆、兩次 request 之間的空檔變長時，結果會怎麼變？ | `--human-cap`、`--gap-cap` |
| context 長度 | KV 越大，重算越貴，但搬運也越貴。哪一邊長得快？ | `--ctx` |
| 策略 | 只看工具類型（tool）和知道未來的 oracle 差多少？盲目換出（lru）會不會反而變慢？ | `--offload`、`--tau` |

## 2. 背景（5 分鐘版）

- **slot：** llama-server 會先替每個 slot 配好一整塊 KV。S 個 slot 只能同時放 S 個 agent 的 context。
- **N > S：** agent 數比 slot 多時，agent 要搶 slot。agent 在跑工具、等人、或兩個 request 之間時，雖然沒在用 slot，卻還占著。這段閒置時間就是 offload 能利用的空間。
- **五種模式**（`agentsched/replay.py` 的 `SlotPool`）：

| 模式 | 做法 | 角色 |
|---|---|---|
| `resident` | 不換出。一個 agent 拿到 slot 後，要等它全部 request 跑完才放。S < N 時，等於同時只讓 S 個 agent 跑 | 沒有 offload 的基準 |
| `drop` | slot 不夠時丟掉最久沒用的閒置 agent 的 KV，它回來時重新 prefill | 重算的基準 |
| `lru` | 跟 drop 一樣挑 victim，但先把 KV 存到 SSD，回來時讀回 | Hibana 的作法 |
| `tool` | 看 agent 在做什麼：等 web、subagent、人時馬上換出；跑 shell 時先等 τ 秒還沒結束才換出；讀檔、改檔不換出 | 我們的策略 |
| `oracle` | 知道每個工具要跑多久，挑剩最久的換出，並提前讀回 | 上限 |

- **停頓（stall）：** slot 的存檔和讀回是在 llama-server 的主迴圈上同步執行的。搬運期間，**所有** agent 的 decode 都會停住。這是 offload 的主要代價，也是要量的東西之一。
- **τ：** tool 模式下，shell 工具要閒置多久才換出。理論值等於「存一次加讀一次」的時間，也就是換出才划得來的門檻。
- **cap：** replay 是照真實時間跑的，所以 trace 裡很長的時間要截短：
  - 工具時間截在 `--max-tool-s`。
  - 等人回答截在 `--human-cap`。
  - 兩個 request 之間的空檔截在 `--gap-cap`。
- **替身工具：**
  - trace 沒有記錄 shell 指令的內容，只記了時間。所以每個 shell call 會換成 spin（純 CPU）、stream（吃記憶體頻寬）或 pandas-small，做跟原本時間相當的固定工作量。
  - 很短的 call 直接換成 sleep。
- **已知的混淆（刻意不處理）：** trace 裡很長的 shell 時間，有一部分其實是在等使用者按「允許」，而不是指令在跑。我們決定先不拆開，所以 `--max-tool-s` 越大，「工具在跑」這段裡混進的等人時間就越多。解讀時要記得這一點。

## 3. 環境：用你自己的帳號從頭裝

需要一台 GB10（DGX Spark：Ubuntu，CUDA 裝在 `/usr/local/cuda`），不需要 sudo。

```bash
git clone https://github.com/kogby/pp-final-project.git && cd pp-final-project
git checkout gb10-offload            # 如果已經 merge 進 main，這步可以省略
mkdir -p logs
setsid nohup bash scripts/gb10/setup.sh > logs/setup.log 2>&1 < /dev/null &
tail -f logs/setup.log               # 最後出現 SETUP_DONE 就完成了
```

trace 資料（`data/tracelab/steps.parquet`，14 MB）已經放在 repo 裡，clone 下來就有。它是從 TraceLab 的原始資料庫整理出來的 step 表，跑 E3 和畫圖只需要它。

如果你想做 tool call 層級的分析，或想重建 step 表，可以從官方 release 下載原始資料庫（95 MB，sha256 開頭 97715265，跟我們用的是同一份）：

```bash
curl -L -o data/tracelab/syfi_coding_trace.duckdb \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.duckdb
```

> [!TIP]
> **GB10 上已經有環境的話可以略過**
> 如果你的帳號已經有 CUDA 版的 llama-server、Qwen3-8B Q4_K_M 模型，或裝好依賴的 Python，先設好下面的環境變數再跑 `setup.sh`，它就會跳過對應的步驟：
>
> ```bash
> export LLAMA_BIN=/path/to/llama.cpp/build/bin          # 裡面要有 llama-server，跳過編譯
> export AGENTSCHED_MODEL=/path/to/Qwen3-8B-Q4_K_M.gguf   # 跳過下載，只比對 sha256
> export PY=/path/to/python                               # 跳過建 venv（Python 3.11–3.13）
> ```
>
> 這幾行也要寫進 `~/.bashrc`，或在每次 `source scripts/gb10/env.sh` 之前先設好，`launch` 才找得到。
> - `setup.sh` 會印出 llama-server 的版本。如果不是 commit cd959bae9（tag b12110），它會提醒你：slot 存檔和讀回的行為可能跟我們量的不一樣。最好用同一版。
> - 模型的 sha256 對不上時，它也會警告。換了模型，結果就沒辦法跟我們的比較。

`setup.sh` 會做五件事。中斷了可以直接重跑，已經完成的步驟會跳過：

1. 編 CUDA 版的 llama.cpp。用 tag b12110（commit cd959bae9），跟 Mac 上用的同一版。web UI 是關掉的，因為它下載的 UI 版本跟這個 commit 對不上，會讓 build 失敗。
2. 建 Python 環境：有 uv 就用 `uv sync`，沒有就用 `python3 -m venv` 加 pip。
3. 編 stream kernel，並準備工具用的工作區。
4. 下載模型（5 GB）。用的是 `scripts/gb10/download_model.py`：分塊、可以續傳、下載完會比對 sha256。ModelScope 是最快的來源，HF 當備援。
5. 跑測試，並確認 trace 檔在。

裝好之後，東西都在 repo 裡（`data/`、`logs/` 不會被 commit）：

| 路徑 | 內容 |
|---|---|
| `data/llama.cpp-cuda/build/bin/llama-server` | CUDA 版 llama-server |
| `data/models/Qwen3-8B-Q4_K_M.gguf` | 模型，sha256 開頭 d98cdcbd。這是程式預設讀取的路徑 |
| `data/tracelab/steps.parquet` | trace 的 step 表，repo 內附 |
| `.venv/` | Python 環境 |
| `scripts/gb10/env.sh` | 設定環境變數、共同參數 `$COMMON`，以及 `launch` 指令 |
| `scripts/gb10/run_e3.sh` | 跑一組 E3：檢查 port 有沒有被佔用，跑之前和跑完各記一次機器負載 |
| `scripts/gb10/tier1.sh` | 第 1 優先的三組，依序跑完 |
| `experiments/e3_plots.py` | 畫圖（見第 8 節） |
| `logs/` | 每次執行的 log |
| `results/scaling/GB10_RUNLOG.md` | 每跑一次記一行（見第 6 節） |

規矩：

- **跟別人共用同一台 GB10 時（包括 Kogby），一次只能有一組實驗在跑。** 兩組同時跑會互搶 GPU、記憶體頻寬和 port 8199，數字就不能用了。
  - 開跑前先看 `nvidia-smi` 和 `uptime`。如果有別人的 GPU process，或 load 大於 2，就先等。
  - `run_e3.sh` 發現 port 8199 被佔用時會自己停下來，但它看不到別人用其他 port 跑的東西。
- **`setup.sh` 的編譯步驟會吃滿所有 CPU。** 如果別人正在同一台機器上跑實驗，等他跑完再編。下載模型和 pip install 很輕，什麼時候跑都可以。
- 一定要用 `setsid nohup ... &` 在背景跑，ssh 斷線才不會把實驗殺掉。
- 不要用 `pkill -f`：它的比對字串也會對到你自己那條 ssh 指令，把自己殺掉。要停實驗，請先用 `pgrep -af scaling.py` 找出 PID，再 `kill PID`。
- 我們用的那台 GB10 對外網路很慢（0.7–3.5 MB/s），除了模型以外不要下載大檔案。
- 不要用 sudo。所以 E1 的「從 SSD 冷讀」（`--purge`）這次不量。
- 改了程式碼的話，commit 到你自己的 branch，再開 PR 回來。

## 4. 已經做完的

- **干擾卡（12/6，3 輪）：** 結果在 `results/interference/NVIDIA-GB10/`。
  - stream（吃頻寬的工具）會讓所有 agent 的 decode 慢約 1.5 倍，stream 自己也慢 1.8–2 倍。
  - pandas 自己慢約 2 倍，但不影響 decode。
  - spin 和 sleep 跟 decode 互不影響。
- **E1（12/7，1k–32k）：** 結果在 `results/offload/NVIDIA-GB10/`。

| context | 重算（prefill） | save | restore | save 時其他 agent 停多久 |
|---|---|---|---|---|
| 1k | 0.28 s | 0.08 s | 0.02 s | 0.10 s |
| 4k | 1.16 s | 0.29 s | 0.06 s | 0.31 s |
| 16k | 5.7 s | 0.93 s | 0.19 s | 0.96 s |
| 32k | 14.1 s | 1.77 s | 0.38 s | 1.81 s |

- 32k 時 save + restore = 2.15 s，所以 **τ = 2 s**。重算比搬運貴 6.5 倍。
- 64k 沒跑成：llama-server 會把每個 slot 的 context 壓在模型訓練時的 40,960 以內。要量的話得開 YaRN（`--rope-scaling yarn`），屬於選做。
- **第 1 優先已經由 Kogby 在 12/7 06:22（GB10 時間）開跑。** 跑完後，結果會 push 到這個 branch 的 `results/scaling/NVIDIA-GB10-e3-tool{30,120,600}/`。你 pull 下來，跟你自己跑的結果一起畫圖。
  - 跑一組要多久：（第一組跑完後補）
- **你接手時：**
  - 如果跟 Kogby 用的是同一台 GB10，等他說第 1 優先跑完了再開始。
  - 如果是另一台，裝好環境就可以直接從第 2 優先開始跑。

## 5. 量測計畫

每次登入後，在 repo 根目錄 source 一次（要用 bash）。它會設好環境，並定義共同參數 `$COMMON` 和一個在背景開跑的 `launch` 指令：

```bash
cd pp-final-project && source scripts/gb10/env.sh
launch <TAG> <參數...>          # 背景開跑，ssh 斷線也不會停
tail -f logs/<TAG>.log          # 看進度；Ctrl-C 只會停掉 tail，不會停掉實驗
```

`$COMMON` = `--policies naive --offload resident drop lru tool oracle --tau 2 --reqs 2 --seed 0`

> [!IMPORTANT]
> **可以互相比較的前提**
> 抽到哪些 request，是由 `--n` 的最大值、`--reqs` 和 `--seed` 決定的。**要拿來互相比較的幾組，這三個參數必須完全相同。** 下面第 1 到第 3 優先都用 `--n 2 3 4 6 --reqs 2 --seed 0`，所以抽到的是同一批 request，可以直接比。

> [!WARNING]
> **一次只跑一組**
> 上一組的 log 出現 `DONE <TAG>` 之後，才能 launch 下一組。

### 第 1 優先：工具時間上限 × 超額程度（主結果）

S=2，N = 2, 3, 4, 6。每組會跑一次 solo（當 ideal 參考），N=2 只跑 resident，N = 3, 4, 6 各跑五種模式，總共 17 次 server。

三組已經串成 `tier1.sh`，會依序跑完（**Kogby 已經在跑了，你不用再跑一次**）：

```bash
setsid nohup scripts/gb10/tier1.sh > logs/tier1.log 2>&1 < /dev/null &
```

它等於依序執行：

```bash
launch e3-tool30  --ctx 32768 --slots 2 --n 2 3 4 6 --max-tool-s 30  --human-cap 120 --gap-cap 120 $COMMON
launch e3-tool120 --ctx 32768 --slots 2 --n 2 3 4 6 --max-tool-s 120 --human-cap 120 --gap-cap 120 $COMMON
launch e3-tool600 --ctx 32768 --slots 2 --n 2 3 4 6 --max-tool-s 600 --human-cap 120 --gap-cap 120 $COMMON
```

離線算過，這批 request 在 cap = 30 / 120 / 600 下，每個 agent 的工具時間大約是 32 / 62 / 82 s，差別看得出來。600 就是 Claude Code Bash 的 timeout 上限，等於不截。

### 第 2 優先：等人多久

固定 `--max-tool-s 120`，把等人和空檔的 cap 一起換成 30 和 600。120 那一組就是第 1 優先的 `e3-tool120`，不用重跑。

```bash
launch e3-human30  --ctx 32768 --slots 2 --n 2 3 4 6 --max-tool-s 120 --human-cap 30  --gap-cap 30  $COMMON
launch e3-human600 --ctx 32768 --slots 2 --n 2 3 4 6 --max-tool-s 120 --human-cap 600 --gap-cap 600 $COMMON
```

human600 會跑很久，因為 request 之間的空檔最長可以到 10 分鐘，可以排在晚上跑。兩組要分開 launch，等第一組 `DONE` 了再跑第二組。

### 第 3 優先：context 長度

固定 cap 120，把 ctx 換成 8k。32k 那一組就是 `e3-tool120`。

```bash
launch e3-ctx8k --ctx 8192 --slots 2 --n 2 3 4 6 --max-tool-s 120 --human-cap 120 --gap-cap 120 $COMMON
```

預期在 8k 時重算很便宜，drop 應該跟 offload 差不多，甚至更好。

### 第 4 優先：更多 slot

GB10 有 121 GB，32k 時每個 slot 的 KV 約 4.8 GB，S=4 放得下。這組的 request 跟上面不是同一批，只能在組內比較。

```bash
launch e3-s4 --ctx 32768 --slots 4 --n 4 6 8 12 --max-tool-s 120 --human-cap 120 --gap-cap 120 $COMMON
```

### 第 5 優先：τ 的敏感度

只跑 tool 模式，τ 取 1 和 4。`--n 3 4 6` 的最大值還是 6，所以抽到的是同一批 request。

```bash
launch e3-tau1 --ctx 32768 --slots 2 --n 3 4 6 --max-tool-s 120 --human-cap 120 --gap-cap 120 --policies naive --offload tool --tau 1 --reqs 2 --seed 0
launch e3-tau4 --ctx 32768 --slots 2 --n 3 4 6 --max-tool-s 120 --human-cap 120 --gap-cap 120 --policies naive --offload tool --tau 4 --reqs 2 --seed 0
```

> [!TIP]
> **時間不夠時**
> 第 2 優先之後的組可以加 `--no-ideal`，省掉一開始的 solo pass。代價是少了 ideal 那一列和 `tokens_match_solo` 正確性檢查。第 1 優先一定要保留。

## 6. 每次跑完要做的事

1. 看 `logs/<TAG>.log` 最後幾行：
   - 要有 `DONE <TAG>`，而且沒有 `E3_FAILED`。
   - `leftover slot files` 要是 0。
2. 打開 `results/scaling/NVIDIA-GB10-<TAG>/summary.csv`，確認 `tokens_match_solo` 全部是 True。這代表每個 step decode 的 token 數跟 solo 一樣，replay 是正確的。
3. 在 `results/scaling/GB10_RUNLOG.md` 記一行：日期時間、TAG、跑了多久、開跑前的 load、有沒有別人的 GPU process、備註（異常、中斷、重跑）。開跑前和跑完的 load 都印在 log 的 `== before` 和 `== after` 底下。
4. 畫這一組的圖（第 8 節第 1 步），先確認數字合理，再跑下一組。

## 7. 怎麼讀結果

`summary.csv` 每一列是一個（模式, N）的組合。主要看這些欄位：

| 欄位 | 意思 | 怎麼用 |
|---|---|---|
| `makespan_s` / `throughput_rpm` | 全部 request 跑完的總時間，以及每分鐘完成幾個 request | 整體效率。offload 的主要收益看這個 |
| `active_p50_s` / `active_p95_s` | 單一 request 從開始到結束花多久（中位數和 p95） | 使用者感受到的延遲 |
| `slot_wait_s` | agent 等 slot 的總時間 | 搶 slot 的嚴重程度 |
| `prefill_tokens` / `prefill_s` | 總共 prefill 了多少 token、花了多久 | drop 的重算成本，應該明顯比較高 |
| `n_save`、`save_s`、`n_restore`、`restore_s`、`n_prefetch` | 搬運的次數和時間 | offload 的代價。每一秒的搬運都會讓所有 agent 停住 |
| `n_drop` | 丟掉重算的次數 | 只有 drop 模式有 |
| `tokens_match_solo` | 正確性檢查 | 必須是 True |

主要的比較：

- **offload 的收益：** `tool` 和 `oracle` 的 makespan，跟 `resident`（不換出）比。
- **搬運和重算哪個划算：** `lru` 跟 `drop` 比，看 `prefill_s` 和 `save_s + restore_s`。
- **只看工具類型夠不夠：** `tool` 跟 `oracle` 的差距，就是不知道未來所損失的部分。
- **看清楚再換出有沒有用：** `tool` 跟 `lru` 比。lru 不管 agent 在做什麼都換出，可能換出一個馬上就回來的 agent。
- **情境的影響：** 同一個比較在不同 cap、N、ctx 下怎麼變。

逐 step 的細節在 `log_naive_<模式>_S<s>_N<n>.csv`。每一列是一個事件（prefill、decode、tool、save、restore、slot_wait…），有開始和結束時間，可以畫成時間軸。

## 8. 畫圖與交付（你負責）

下面的 `$PY` 是你的 Python，`source scripts/gb10/env.sh` 之後就有。

**第 1 步：每一組的圖。** 每跑完一組就畫：

```bash
$PY experiments/e3_plots.py results/scaling/NVIDIA-GB10-<TAG>
```

它會寫出 `results/scaling/NVIDIA-GB10-<TAG>/e3.png`，有三格：

- 吞吐量對 N。
- p95 request 時間對 N。
- 最大 N 時，時間花在哪：prefill、KV 搬運、等 slot。

如果有任何一組 `tokens_match_solo` 是 False，它會印出 WARNING。

**第 2 步：情境比較圖。** 把同一個情境軸的幾組放在一起，畫各模式相對 resident 的加速倍數，每個 N 一格：

```bash
# 工具時間上限（第 1 優先）
$PY experiments/e3_plots.py results/scaling/NVIDIA-GB10-e3-tool{30,120,600} \
  --labels "30 s" "120 s" "600 s" --title "tool-time cap" --out results/scaling/gb10_toolcap.png
# 等人多久（第 2 優先；120 s 那組就是 e3-tool120）
$PY experiments/e3_plots.py results/scaling/NVIDIA-GB10-e3-{human30,tool120,human600} \
  --labels "30 s" "120 s" "600 s" --title "human / gap cap" --out results/scaling/gb10_humancap.png
# context 長度（第 3 優先）
$PY experiments/e3_plots.py results/scaling/NVIDIA-GB10-e3-{ctx8k,tool120} \
  --labels "8k" "32k" --title "context" --out results/scaling/gb10_ctx.png
# τ（第 5 優先；τ=2 那組就是 e3-tool120）
$PY experiments/e3_plots.py results/scaling/NVIDIA-GB10-e3-{tau1,tool120,tau4} \
  --labels "1 s" "2 s" "4 s" --title "tau" --out results/scaling/gb10_tau.png
```

τ=1 和 τ=4 只跑了 tool 模式，所以腳本會借用 e3-tool120 的 resident 當基準，並印出 note。這兩組除了 τ 以外設定都一樣，所以可以這樣借。圖上其他模式只會出現在 τ=2 那組，這是正常的。第 4 優先（S=4）只有一組，看它自己的 `e3.png` 就好。

腳本會把加速倍數的表格印出來，寫結論時可以直接引用。

**交付：** 開一個 PR 到 `gb10-offload`，裡面放：

1. 每一組的 `results/scaling/NVIDIA-GB10-<TAG>/`，包含 `summary.csv`、`log_*.csv`、`config.json` 和 `e3.png`。server log（`.log`）不會被 commit，這是正常的。
2. 上面的比較圖：`results/scaling/gb10_*.png`。
3. 更新好的 `results/scaling/GB10_RUNLOG.md`。
4. 在 PR 說明裡，每張比較圖寫兩三句觀察，用第 7 節「主要的比較」那幾個角度來寫。例如：哪個情境 offload 最划算、tool 和 oracle 差多少、lru 有沒有比 resident 慢。也要寫哪些差距小於雜訊（約 10%），不能下結論。

## 9. 已知問題和要注意的地方

- **save 是寫進 page cache，不是真的寫到 SSD。** GB10 有 121 GB 記憶體，存的 slot 檔多半還在 page cache 裡，所以量到的 restore 是「熱讀」。冷讀需要 sudo 清 cache，這次不量。
- **樣本小。** 每組只有 12 個 request（N 最大 6、每個 agent 2 個）。cap 的效果取決於這批 request 裡有沒有長的 call。抽到哪些 request 記在 `config.json` 的 `request_ids`。
- **長 shell 時間裡混著等使用者批准的時間**（見第 2 節）。
- **雜訊。** B=8 時，decode 的基準速度在不同次之間會差到 ±10%（從干擾卡看到的）。差距小於 10% 的結果不要下結論，最好重跑一次確認。
- Qwen3-8B 原生的 context 是 40k，所以 E1 沒有量 64k。

## 10. 有問題找誰

- 程式碼、實驗設計：Kogby。
- 設計決策的來龍去脈：Kogby 的設計筆記「Offload 實驗：設計決策與背景」，跟 Kogby 要一份。

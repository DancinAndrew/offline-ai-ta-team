# dev

AI TA 的程式、harness 和評估。架構見 [docs/architecture.md](../docs/architecture.md)。

| 資料夾 | 內容 |
|---|---|
| `src/ai_ta/` | 程式本體 |
| `harness/` | 提示詞、護欄、各模式的技能說明，用純文字存，改動就是 diff |
| `eval/` | 評估題組與每次的結果，見 [eval/README.md](eval/README.md) |
| `tests/` | 單元測試 |

## 準備

- **Ollama**：先安裝，並下載模型：`qwen3.5:9b`、`bge-m3`、`qwen3-embedding:0.6b`、`embeddinggemma-2:270m`。
- **離線設定**：`~/.ollama/server.json` 寫入 `{"disable_ollama_cloud": true}`，然後重啟 Ollama。
- **Python 環境**：套件清單在 repo 根目錄的 [`requirements.txt`](../requirements.txt)（`fsrs`、`gradio` 6.x、`numpy`、`pillow`、`pydantic`、`requests`、`rich`）。
  - 我自己用上層資料夾的共用 uv 環境（`../.venv`），下面的指令都照這個寫。
  - 別人自己建環境：`python -m venv .venv && .venv/bin/pip install -r requirements.txt`，並把指令裡的 `../.venv/bin/python` 換成 `.venv/bin/python`。
  - 程式新增套件時，兩邊都要加：上層用 `uv add`，這裡改 `requirements.txt`。

以下指令都在 repo 根目錄執行。

## 指令

```bash
# 切段並建立關鍵字索引（課程筆記清單在 data/knowledge/sources.json）
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta index
# 計算向量（預設模型見 dev/src/ai_ta/config.py）
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta embed

# 搜尋模式：只列出相關段落，不生成
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta search "資訊增益是什麼"
# 解釋模式：短答，附出處
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta ask "Minimize FPR 等於 maximize TNR 還是 TPR？"
# 練習模式：先作答，再批改
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta quiz --topic "決策樹" --n 3
# 學習進度：掌握度、下次複習、常錯的知識點
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta progress
# 一段複習（終端機）：練習到期和常錯的知識點、錯題換方式重講、隨時提問；輸入「結束」離開
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta review
# 一段複習（本機網頁，只聽 127.0.0.1）：開 http://127.0.0.1:7860，或加 --open 自動開瀏覽器
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta web

# AI CUP 引導模式。沒有 AICUP2026 資料夾時，可以用公開比賽網頁的筆記試用（只會顯示引導分頁）
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta index --kb aicup-public
PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta embed --kb aicup-public
AI_TA_TUTOR_KB=aicup-public PYTHONPATH=dev/src ../.venv/bin/python -m ai_ta web --open
# 引導模式和 Claude 的回答並排成一頁（只能寫到 git 不追蹤的位置）
../.venv/bin/python dev/tools/compare_page.py 題組.jsonl 引導模式結果.jsonl Claude回答.jsonl dev/eval/private/aicup/compare.html

# 測試
PYTHONPATH=dev/src ../.venv/bin/python -m unittest discover -s dev/tests
```

## 引導模式的設定

都是選用，不設定時行為不變。

| 環境變數 | 作用 |
|---|---|
| `AI_TA_TUTOR_KB` | 引導模式用的知識庫，預設 `aicup`；`aicup-public` 是公開網頁的筆記 |
| `AI_TA_TUTOR_EMBED_MODEL` | 引導模式的嵌入模型，預設和課程筆記相同；換了要先用 `embed --model` 算向量 |
| `AI_TA_TUTOR_ADVANCED` | 預設啟用完整解法檢查與終端機的自動提示。設為 `0` 可切回規則式檢查，並關閉終端機自動提示。網頁自動提示由各工作階段的勾選框控制。 |
| `AI_TA_PHOTO_DIR` | 範例照片的資料夾；照片只顯示給學生，不會送給模型 |

網頁上另外可以附圖片、按 Show as a page，並在「選項」勾選「記得前 4 題」和「顯示思考過程」（預設都關閉）。

引導模式只引用和查詢的向量相似度達到 0.12 的段落。啟用記憶時，追問會先改寫再檢索。找不到達標段落時，會提示模型缺少文件依據，請它避免猜測比賽事實或標出處編號。

進階版請在追問時寫下已試的方法和仍卡住的地方。助教從最近的對話判斷是否維持原層、升一層，或換題後從第 1 層開始。程式仍會檢查行數與完整定義，並用本機模型判斷候選回答是否已經解完當前問題。擋下後會要求改寫並再次檢查；改寫仍過不了檢查時會提供固定的引導提示。檢查與路由會增加本機模型呼叫次數。

## Adaptive Hints

在 AI CUP 網頁展開「選項」勾選 **Adaptive hints**，預設關閉。開啟後可直接描述試過的方法和遇到的困難。助教在同題持續卡關時提高一級，資訊不足時先澄清，辨識到換題時回到第 1 層。**More hints** 隨時可用來手動提高提示層級，最高第 3 層。完整解法檢查獨立運作，不受網頁勾選框影響。詳見 [Adaptive Hints 操作與測試說明](README_Adaptive_Hints.md)。

## 執行時產生、只留本機的資料

| 位置 | 內容 |
|---|---|
| `data/index/index.sqlite` | 段落、關鍵字索引、向量；可以重建 |
| `data/learner/events.jsonl` | 練習紀錄；掌握度和複習時間都從它重算 |
| `data/logs/llm-calls.jsonl` | 每次呼叫模型的輸入、輸出和耗時 |

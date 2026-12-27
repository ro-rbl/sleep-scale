# sleep-scale

**Can a tiny 2.5 GB local model running on a fanless MacBook Air match (or beat) a 9 GB model in 1 shot?**

`sleep-scale` is a **100% local, zero-dependency** Python 3 benchmark harness for measuring **test-time compute & scaffolding** against local [Ollama](https://ollama.com) models. No API keys, no `pip install`, no cloud uploads.

It runs a 20-task suite of tricky, self-contained Python engineering problems (4 `easy`, 4 `easy-tricky`, 6 `medium`, 6 `hard` — parsers, SemVer, LRU+TTL cache, Thompson NFA regex, RFC 6902 JSON Patch, 3-way diff/merge, canonical Huffman codec, min-cost flow, mini SQL engine, etc.) across 6 strategies:

1. **`oneshot`** — single-attempt baseline
2. **`best_of_n`** — independent high-temp samples stopping on first verified pass
3. **`repair`** — iterative test-traceback repair with duplicate-hash loop-breaking
4. **`debate`** — skeptical code-reviewer critique before every refinement
5. **`hybrid`** — best-draft anchor + escalation ladder (fast repair → skeptical critic → clean-slate restart *only* on `dup_streak >= 2`), supporting a separate `--critic-model`
6. **`decompose`** — plan-then-implement (512-token architecture & edge-case checklist first, then best-draft `hybrid` ladder)

Every attempt checkpoints (`flush` + `fsync`) to `results.jsonl`, guards `--out` with an exclusive `fcntl.flock` `.lock`, deduplicates reports safely, and outputs `report.md`, `report.html`, `chart_time.svg`, `chart_attempts.svg`, and optional `traces.jsonl` (directly readable by `think-trim`).

---

## Real Results (M4 MacBook Air, 24 GB Unified RAM, Local Ollama)

### Focused 6-Task Ablation (`slugify_unique`, `roman_codec`, `flatten_json`, `csv_lite`, `lru_ttl_cache`, `interval_subtract`)

| Experiment | Config | Solved | Avg Best Tests | Tries | Dups | Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Exp 4 | `4b+8b-critic \| hybrid-6` (`rp=1.03`, blind R4 restart) | 2/6 (33.3%) | 65.3% | 32 | 4 | 38.8m |
| Exp 6a | `4b-inst \| decompose-4` *(pure 2.5 GB 4B, self-plan)* | 1/6 (16.7%) | 62.5% | 17 | 1 | 25.3m |
| Exp 5 v2 | `4b+14b-critic \| hybrid-6` (`rp=1.03`, `300s` critic) | 1/6 (16.7%) | 48.6% | 33 | 7 | 39.3m |
| Exp 18 | `4b+gpt-oss-20b-critic \| hybrid-6-v2` *(20B critic)* | 1/6 (16.7%) | 59.7% | 34 | 1 | 45.2m |
| Exp 14 | `4b+gemma4-12b-critic \| hybrid-6-v2` *(cross-family critic)* | 3/6 (50.0%) | 70.8% | 27 | 0 | 49.3m |
| Exp 7 *(4B Champion)* | `4b+8b-critic \| hybrid-6-v2` *(no blind R4 discard, `rp=1.03`)* | 3/6 (50.0%) | 84.7% | 30 | 0 | 36.9m |
| Exp 12a | `gemma4:12b \| 1-shot` *(default thinking ON — starved!)* | 0/2 (0.0%) | 0.0% | 2 | 0 | 20.0m |
| Exp 13a | `gpt-oss:20b \| 1-shot` *(13 GB MoE, 15.7 tok/s)* | 5/6 (83.3%) | 83.3% | 6 | 0 | **13.1m** |
| **Exp 12b (Champion)** | **`gemma4:12b \| hybrid-6`** *(8.0 GB, `think=False`, `rp=1.03`)* | **6/6 (100.0%)** | **100.0%** | **7** | **0** | **21.4m** |
| **Exp 13b (Champion)** | **`gpt-oss:20b \| hybrid-6`** *(13 GB MoE, `rp=1.03`)* | **6/6 (100.0%)** | **100.0%** | **9** | **0** | **31.7m** |

![Exp 12 Gemma4-12B — Solve Rate vs. Wall-Clock Time](examples/exp12_gemma4_chart_time.svg)

![Exp 13 GPT-OSS-20B — Solve Rate vs. Wall-Clock Time](examples/exp13_gptoss_chart_time.svg)

![Exp 7 4B+8B Critic — Solve Rate vs. Wall-Clock Time](examples/exp7_chart_time.svg)

### 12-Task & 20-Task Scaling

| Experiment | Scope | Config | Solved | Avg Best Tests | Time |
| :--- | :---: | :--- | :---: | :---: | :---: |
| Exp 3 | 12 tasks | `14b-coder \| 1-shot` *(9.0 GB baseline)* | 2/10\* | 39.2% | 25.7m |
| Exp 3 | 12 tasks | `4b-inst \| 1-shot` *(2.5 GB baseline)* | 0/10\* | 25.0% | 16.9m |
| Exp 3 | 12 tasks | `4b-inst \| hybrid-6` *(pure 2.5 GB + compute)* | 2/12 | **48.9%** | 96.5m |
| Exp 8 | 12 tasks | `4b+8b-critic` / `4b+14b-critic \| hybrid-6` | 2/12 each | 41.9% / 44.7% | ~81m each |
| Exp 11 | All 20 tasks | `4b+8b-critic \| hybrid-4` | 3/20 (15.0%) | 35.2% | 88.3m |
| Exp 15 | All 20 tasks | `gemma4:12b \| hybrid-4` *(`think=False`, 15 attempted in 80m)* | 7/15 (35.0% suite) | 54.4% | 79.5m |
| Exp 19 | All 20 tasks | `gpt-oss:20b \| hybrid-4` *(`num_predict=4096`, 15.5 tok/s, 10 truncs)* | 9/20 (45.0%) | 55.1% | 74.2m |
| **Exp 21 (20-Task Champion)** | **All 20 tasks** | **`gpt-oss:20b \| hybrid-4`** *(`num_predict=8192`, 13.6 tok/s, 1 trunc)* | **12/20 (60.0%)** | **73.7%** | **119.2m** |

![Exp 21 Full 20-Task GPT-OSS-20B (8k Predict) — Solve Rate vs. Wall-Clock Time](examples/exp21_full20_gptoss_8k_chart_time.svg)

![Exp 19 Full 20-Task GPT-OSS-20B (4k Predict) — Solve Rate vs. Wall-Clock Time](examples/exp19_full20_gptoss_chart_time.svg)

### Key Empirical Findings
1. **Unbounded `<think>` mode destroys throughput — even on strong 12B models:** `gemma4:12b` with default thinking ON solved **0/2 in 20.0m**, while the exact same model with `--no-think` (`hybrid-6`) swept **6/6 (100.0%) in 21.4m** (5/6 on Try #1, `csv_lite` on Try #2, 0 dups)!
2. **Un-starving thinking budgets unlocks 60% full-suite & two `hard` Try-#1 solves on 24 GB Apple Silicon:** `gpt-oss:20b` (13 GB MoE, 13.6–15.5 tok/s — ~3× faster than dense `gemma4:12b`) hit **5/6 in 13.1m 1-shot**, **6/6 in 31.7m `hybrid-6`**, and **9/20 (45.0%)** at `num_predict=4096` (Exp 19, where 10/23 attempts truncated). Simply doubling the token budget to `num_predict=8192` (`num_ctx=12288`, Exp 21) cut truncations from **10 → 1**, jumping full-suite solves from **9/20 → 12/20 (60.0%)** and Avg Best Tests from **55.1% → 73.7%** — solving **two `hard` tasks on Try #1** (`myers_diff_patch` and `min_cost_flow_assign`) with **0 duplicates and 0 timeouts**.
3. **For tiny 4B drafters, a fast 8B critic beats 12B, 14B, AND 20B critics:** Across our 4-way critic ablation with `qwen3:4b-instruct`, `qwen3:8b` (`84.7%` Best%, 0 timeouts) beat `gemma4:12b` (`70.8%`, 3 timeouts), `gpt-oss:20b` (`59.7%`, 4 timeouts), and `qwen2.5-coder:14b` (`48.6%`, 7 dups) — model-swap latency and slow critic reasoning hurt on 24 GB unified memory.
4. **Best-draft anchoring + light `repeat_penalty` (`1.03`) is essential:** Removing blind Round-4 code discards jumped `4b+8b-critic` from **65.3% → 84.7% Avg Best Tests** with **0 duplicates**, while `rp=1.0` tripled duplicate retries (`4 → 12`).
5. **Thinking-token waste is universal across local reasoning models:** Live `think-trim` analysis across 4 models (`Qwen3-4B`, `Qwen3-8B`, `Gemma4-12B`, `GPT-OSS-20B`) found **52.6% wasted thinking tokens overall** (up to **86.6% waste** on a single `gpt-oss:20b` prompt and **75.7% waste + truncation** on `Qwen3-4B`).

---

## Quick Start

```bash
# 1. Check Ollama connectivity and response format
python3 run.py preflight

# 2. Verify all 20 benchmark tasks pass reference solutions and reject empty code
python3 run.py verify-tasks

# 3. Quick 3-task smoke test (~5–12 min on M4 Air 24 GB)
python3 run.py run --preset quick --out runs/quick

# 4. Run Exp 6 (decompose, ~55 min) or Exp 3 (~2h30m) with trace saving
python3 run.py run --preset exp6-decompose --save-traces --out runs/exp6
python3 run.py run --preset exp3 --save-traces --out runs/exp3

# 5. Custom cross-model critic run (e.g., champion 4b + 8b critic)
python3 run.py run \
  --custom-model qwen3:4b-instruct-2507-q4_K_M \
  --critic-model qwen3:8b --critic-timeout 300 \
  --strategy hybrid --max-attempts 6 --repeat-penalty 1.03 \
  --label "4b+8b-critic | hybrid-6" \
  --budget 55m --save-traces --out runs/my_run

# 6. Regenerate reports/charts from any results.jsonl
python3 run.py report --out runs/my_run
```

## Notes for Apple Silicon (24 GB)
- Automatically runs `caffeinate -i -w <pid>` on macOS (pass `--no-caffeinate` to disable) and pauses `--cooldown 2.0s` between attempts.
- Uses an exclusive `.lock` file per `--out` directory so two runs cannot corrupt the same `results.jsonl`.
- Reads `OLLAMA_HOST` from the environment (or `--host`), never hardcodes a port.
- Run tests (18/18 stdlib `unittest`, ~2.7s, no Ollama required):
  ```bash
  python3 -m unittest discover -s tests -t . -v
  ```

## Related Zero-Dep Local AI Tools
- **[think-trim](https://github.com/ro-rbl/think-trim)** — Quantify wasted `<think>` tokens across local reasoning models and compute tighter `num_predict` cutoffs.
- **[mcp-diet](https://github.com/ro-rbl/mcp-diet)** — Audit MCP server token-tax receipts, bloat/overlap flags, and context savings 100% locally.
- **[cite-or-die](https://github.com/ro-rbl/cite-or-die)** — Local private PDF & records researcher enforcing deterministic verbatim quote verification.
- **[diff-cite](https://github.com/ro-rbl/diff-cite)** — Local PR/git-diff code reviewer combining static checks with deterministic hunk-line quote verification.
- **License:** [MIT](LICENSE)

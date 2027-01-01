![Exp 21 Full 20-Task GPT-OSS-20B (8k Predict)](examples/exp21_full20_gptoss_8k_chart_time.svg)

# sleep-scale

**Zero-dependency test-time compute benchmark for local Ollama models.**

`sleep-scale` tests whether extra tries, test-driven repair, and critic loops let small local models match larger ones on 20 tricky Python engineering tasks—pure Python 3 stdlib, zero `pip install`, zero cloud APIs.

## What It Tests

- **20 self-contained Python tasks** — 4 easy, 4 easy-tricky, 6 medium, and 6 hard (parsers, SemVer, LRU+TTL cache, NFA regex, JSON Patch, 3-way merge, Huffman codec, min-cost flow, mini SQL engine).
- **6 inference strategies** — `oneshot`, `best_of_n`, `repair` (traceback repair), `debate` (critic every round), `hybrid` (best-draft anchor + repair → critic → clean restart on duplicate loops), and `decompose` (plan then `hybrid`).
- **Crash-safe reporting** — Checkpoints every attempt (`flush` + `fsync`) under a directory `.lock`, outputting `report.md`, `report.html`, `chart_time.svg`, `chart_attempts.svg`, and optional `traces.jsonl` (compatible with [think-trim](https://github.com/ro-rbl/think-trim)).

## Quick Start

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
# Check Ollama connection and verify all 20 benchmark tasks
python3 run.py preflight
python3 run.py verify-tasks

# Run a quick 3-task smoke test (~5–12 min on M4 Air 24 GB)
python3 run.py run --preset quick --out runs/quick

# Run a custom drafter + critic sweep
python3 run.py run \
  --custom-model qwen3:4b-instruct-2507-q4_K_M \
  --critic-model qwen3:8b --critic-timeout 300 \
  --strategy hybrid --max-attempts 6 --repeat-penalty 1.03 \
  --budget 55m --save-traces --out runs/my_run
```

## Key Results (M4 MacBook Air, 24 GB Unified RAM)

### 6-Task Ablation

| Config | Solved | Avg Best Tests | Tries | Dups | Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gemma4:12b \| 1-shot` *(default thinking ON)* | 0/2 (0%) | 0.0% | 2 | 0 | 20.0m |
| `4b+8b-critic \| hybrid-6` *(best 4B setup)* | 3/6 (50%) | 84.7% | 30 | 0 | 36.9m |
| `gpt-oss:20b \| 1-shot` | 5/6 (83%) | 83.3% | 6 | 0 | 13.1m |
| **`gemma4:12b \| hybrid-6`** *(`--no-think`)* | **6/6 (100%)** | **100.0%** | **7** | **0** | **21.4m** |
| **`gpt-oss:20b \| hybrid-6`** | **6/6 (100%)** | **100.0%** | **9** | **0** | **31.7m** |

### Full 20-Task Scaling

| Config | Solved | Avg Best Tests | Time |
| :--- | :---: | :---: | :---: |
| `4b+8b-critic \| hybrid-4` | 3/20 (15%) | 35.2% | 88.3m |
| `gemma4:12b \| hybrid-4` *(`--no-think`, 15 attempted)* | 7/15 (35%) | 54.4% | 79.5m |
| `gpt-oss:20b \| hybrid-4` *(`num_predict=4096`, 10 truncs)* | 9/20 (45%) | 55.1% | 74.2m |
| **`gpt-oss:20b \| hybrid-4`** *(`num_predict=8192`, 1 trunc)* | **12/20 (60%)** | **73.7%** | **119.2m** |

- **Unbounded `<think>` starves local throughput** — Turning thinking off took `gemma4:12b` from `0/2` in 20m to **6/6 (100%)** in 21.4m.
- **Doubling the token budget unlocked `hard` tasks** — Raising `gpt-oss:20b` from `4096 → 8192` cut truncations `10 → 1` and solved two `hard` tasks on Try #1 (`myers_diff_patch`, `min_cost_flow_assign`).
- **A fast 8B critic beat 12B, 14B, and 20B critics for a 4B drafter** — Less model-swap overhead on 24 GB unified memory (`84.7%` vs `70.8%` / `48.6%` / `59.7%`).
- **Best-draft anchoring + `repeat_penalty=1.03` matters** — Keeping the best draft jumped `4b+8b` from `65.3% → 84.7%` with 0 duplicates.

<details>
<summary><strong>More charts, presets, macOS notes & unit tests</strong></summary>

![Exp 12 Gemma4-12B — Solve Rate vs. Wall-Clock Time](examples/exp12_gemma4_chart_time.svg)

![Exp 7 4B+8B Critic — Solve Rate vs. Wall-Clock Time](examples/exp7_chart_time.svg)

**More commands:**
```bash
python3 run.py run --preset exp6-decompose --save-traces --out runs/exp6
python3 run.py run --preset exp3 --save-traces --out runs/exp3
python3 run.py report --out runs/my_run                    # regenerate charts/reports
python3 -m unittest discover -s tests -t . -v              # 18 stdlib unit tests (~2.7s)
```

On macOS, `sleep-scale` automatically runs `caffeinate -i -w <pid>` (`--no-caffeinate` to disable), pauses `--cooldown 2.0s` between attempts, and reads `OLLAMA_HOST` from the environment.

</details>

## License

[MIT](LICENSE)

# LLM8

![Graphical abstract: an 8B teacher distilled into a 0.8B student that answers biomedical questions offline on a phone](docs/graphical_abstract.png)

Code, notebooks and result files for the MethodsX article *A lightweight edge-deployable language
model for offline biomedical question answering in resource-constrained settings*
(Parth Aeron, Siddharth Badjate, Alka Barhatte, Savitri Jadhav; manuscript MEX-D-26-02684).

*Earlier prototype:* a Flask web demo of an earlier version is in
[LLM8-NANOAi](https://github.com/Sidbad12/LLM8-NANOAi). It is not the code behind the results here.

A teacher model (Llama-3.1-8B, fine-tuned on PubMedQA-style questions) labels 10,000 unlabelled
questions. Small student models (Qwen3.5-0.8B, Llama-3.2-1B, DistilGPT-2) learn from those labels
and run on a Samsung Galaxy A35 with llama.cpp, with no network. Answers are read from the
probabilities of the three tokens ` yes`, ` no` and ` maybe`, not from generated text.

- **Earlier prototype (Flask / Jetson Nano demo):** [Sidbad12/LLM8-NANOAi](https://github.com/Sidbad12/LLM8-NANOAi). It is a separate, older project and not the code behind the results here.
- **Archive (DOI):** [10.5281/zenodo.25368526](https://doi.org/10.5281/zenodo.25368526) · **Weights and GGUF files:** [Hugging Face](https://huggingface.co/SIDBAD/llm8-medical-qa-gguf)
- **Not a medical device.** Research code. Not validated for clinical use.

## Layout

| Folder | What it holds |
|---|---|
| `notebooks/01` | Test-set overlap check (run before training) |
| `notebooks/02-07` | Teacher training (02), DistilGPT-2 student (03, with 04 resuming its GGUF step), domain specialisation (05), seeds and MedMCQA (06), answer-plus-sentence student (07) |
| `notebooks/11-13` | Baselines without the teacher: gold labels only (Part H), dataset labels only (Part I, two seeds) |
| `notebooks/14` | Part D: builds the released GGUF files and times them on Kaggle's x86 CPU |
| `notebooks/08-10` | Revision experiments: Part A (Llama-3.2-1B), Part B (Qwen3.5-0.8B), Part C (second Qwen seed, GGUF diagnostic). Same notebook, run once per `PART` setting; outputs are kept in each file |
| `splits/` | PubMed IDs of the train, dev and test splits and the split report |
| `scripts/` | `make_splits.py`, `lora_params.py` |
| `edge/` | `edge_bench.py`, `phone_bench.py`, `run_phone.sh`: phone benchmark (Termux, llama.cpp) |
| `results/teacher_llama`, `teacher_mistral` | Teacher metrics and test predictions; soft labels (`teacher_soft_labels.jsonl`) |
| `results/students_probe` | Student, probe-target, zero-shot and McNemar results (`results_students_probe.json`) and the plan fixed before the runs |
| `results/probe_layer_sweep` | Layer-by-layer probe results on the teacher's hidden states |
| `results/student_distilgpt2`, `student_v2_reasons` | DistilGPT-2 student and seed runs; the answer-plus-sentence version |
| `results/domain`, `results/medmcqa` | Domain-specialisation and MedMCQA transfer experiments (Fig. 6) |
| `results/baselines` | Gold-only and dataset-label baselines with McNemar tests |
| `results/phone_kaggle_cpu` | `results_part_D.json`: released GGUF files, accuracy, agreement and x86 timings (Table 5) |
| `results/phone` | Per-query timings, memory traces and summaries from the phone (Table 6) |
| `results/ai_judge` | Claude's ratings of 50 reasons per model, with a README on how they were made |

## Which file backs which result

| Article | File |
|---|---|
| Teacher accuracy (Table 3), teacher comparison | `results/teacher_llama/metrics.json`, `results/teacher_mistral/metrics.json`, `results/teacher_comparison_mcnemar.json` |
| Students, zero-shot models, probe target, McNemar tests (Table 4, Fig. 2) | `results/students_probe/results_students_probe.json` |
| DistilGPT-2 student, seeds, sentence version | `results/student_distilgpt2/`, `results/student_v2_reasons/` |
| Domain and MedMCQA experiments (Fig. 6) | `results/domain/`, `results/medmcqa/` |
| Probe layer choice (Step 4b) | `results/probe_layer_sweep/results_probe_layer_sweep.json` |
| GGUF files on x86 CPU (Table 5, Fig. 2c) | `results/phone_kaggle_cpu/results_part_D.json` |
| Baselines without the teacher (Table 4, Fig. 2b) | `results/baselines/` |
| Phone timing and memory (Table 6) | `results/phone/` |
| AI-judge rating (Table 7) | `results/ai_judge/` |
| Splits | `splits/` |

## Phone setup used for the reported runs

Samsung Galaxy A35 (Exynos 1380, 8 GB), Termux, llama.cpp built from source (commit `5e2a182` for
the main runs), CPU only, 4 threads, one slot, `--cache-ram 0`. Without `--cache-ram 0` the prompt
cache grew until Android ended Termux. Run `edge/run_phone.sh`; it expects `edge_bench.py`, the
`results_part_D.json` and the `.gguf` files in the same folder.

A GGUF file is only reported if it agrees with the CPU/PyTorch reference on at least 95% of
test items. The Qwen Q4_K_M file fails this on ARM (it answers "yes" for nearly every item), so it
is listed as failed, not as a result.

## Reproducing

1. Open the notebook on Kaggle with a T4 GPU, set `PART` in its configuration cell, run all cells.
2. PubMedQA is used under its own licence; this repository holds IDs, not the dataset text.
3. Model weights and GGUF files are not in git (see the link above).

## Licence and citation

MIT (see `LICENSE`). Please cite the article; `CITATION.cff` has the metadata.

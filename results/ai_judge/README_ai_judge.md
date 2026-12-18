# AI judge ratings (Claude Sonnet 5.5, Anthropic)

Files: manual_review_qwen35_08b_probe_claude.csv, manual_review_llama32_1b_teacher_claude.csv
Columns added: claude_judge_supported(y/n), claude_judge_notes (a note for every "n" and for borderline "y").

Model: Claude Sonnet 5.5 (Anthropic), used in the Claude chat interface on 18 December 2026. It was not run through the API and no temperature or seed was set.

Items: the same 50 randomly selected test items (PubMedQA, same PMIDs) in both sheets, taken from the manual_review sheets written by the authors' notebooks.

What the rater saw: question, abstract, the model's yes/no/maybe answer, the one sentence reason, and the gold label (the sheets contained it). Both students' sentences for an item were shown together. The rater was not blinded.

Instruction given in the chat: rate all 50 items in each sheet for whether the reason is supported, with a short note for every "n". There was no longer written prompt. The rule applied (written down afterwards, not a verbatim prompt):
- y: the facts and numbers in the sentence match the abstract, and the abstract does not contradict the conclusion drawn.
- n: a fact or number is wrong, a finding is reversed or invented, or the abstract contradicts the conclusion.
- The yes/no/maybe answer's correctness is not judged, only the sentence.

Results: Qwen3.5-0.8B (probe target, seed 3407) 37/50 supported (74.0%, Wilson 95% CI 60.4 to 84.1); Llama-3.2-1B (teacher target) 38/50 (76.0%, CI 62.6 to 85.7).
Supported when the model's answer was correct / wrong: Qwen 30/34 and 7/16; Llama 28/34 and 10/16.

Limits: single rater, single pass, not blinded, borderline items exist (flagged in the notes). This is an automatic estimate and not a human evaluation.

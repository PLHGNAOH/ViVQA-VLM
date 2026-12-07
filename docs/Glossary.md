# Glossary — ViVQA-VLM

> Glossary of the terms used in the project *Efficient Vietnamese Visual Question Answering using Vision-Language Models*, its code and its thesis.

---

## 1. Task and data

| Term | Meaning | Role in ViVQA-VLM |
|---|---|---|
| **VQA** (Visual Question Answering) | Answering a natural-language question about an image | The task of the project |
| **VLM** (Vision-Language Model) | A model that reads an image and text together and generates text | Qwen2.5-VL-3B-Instruct is the reproduced baseline |
| **ViVQA** | Vietnamese VQA dataset with *general* questions about COCO images | General benchmark |
| **ViTextVQA** | Vietnamese VQA dataset whose questions require *reading text in the image* | Scene-text benchmark (main focus) |
| **Scene text / text in image** | Text that appears *inside* the photo (signboards, labels, posters) | A major weakness of VLMs for Vietnamese |
| **OCR** (Optical Character Recognition) | Converting text in an image into a string | PaddleOCR (detection) + VietOCR (recognition), cached per image |
| **Diacritics** (tone marks) | Vietnamese marks such as sắc, huyền, hỏi, ngã, nặng | Kept during normalisation; a frequent error source |
| **Code-switching** | Mixing two languages in one sentence (Vietnamese–English) | A Vietnamese-specific challenge |
| **EXIF orientation** | A photo metadata flag that tells viewers to rotate the image | Caused an OCR-cache bug on 184 ViTextVQA images (W14) |

## 2. Model architecture

| Term | Meaning | Role in ViVQA-VLM |
|---|---|---|
| **Vision encoder** | The part that turns image patches into feature vectors | Qwen2.5-VL's ViT (window attention, 14×14 patches); **frozen** |
| **Vision–language merger** | An MLP that merges neighbouring patch features into visual tokens for the LLM | Each visual token covers 28×28 pixels; **frozen** |
| **LLM decoder** | The language model that reads all tokens and generates the answer | Qwen2.5 decoder; **where LoRA is attached** (q/k/v/o) |
| **Visual token** | One unit of image information fed to the LLM | `max_pixels` 401,408 ⇒ at most 512 visual tokens per image |
| **Dynamic resolution** | Images keep their aspect ratio; the number of tokens scales with image size | Main VRAM bottleneck; a natural ablation variable |

## 3. Training and adaptation

| Term | Meaning | Role in ViVQA-VLM |
|---|---|---|
| **Fine-tuning** | Further training a pretrained model on task data | Adapting Qwen2.5-VL to Vietnamese VQA |
| **Full fine-tuning** | Updating *all* model weights — very expensive | ❌ **Forbidden** in this project |
| **PEFT** (Parameter-Efficient Fine-Tuning) | Training only a small number of extra parameters | ✅ Mandatory constraint |
| **LoRA** (Low-Rank Adaptation) | Adds small low-rank matrices next to frozen weight matrices | r = 16, α = 32 on the LLM attention projections |
| **QLoRA** | LoRA on top of a 4-bit quantised base model | The training method of every adapter (NF4 + double quantisation) |
| **Quantisation** (4-bit / 8-bit) | Storing weights with fewer bits to save memory | Lets the 3B model train on one L4 GPU |
| **Adapter weights** | The trained LoRA parameters (~30 MB per adapter) | Part of the reproducibility package (sha256 recorded) |
| **OCR-aware prompting** | Adding the OCR text of the image as one line of the prompt | The main improvement (B3-full) |
| **Shared adapter (SH)** | One adapter trained on ViVQA + ViTextVQA together | Used by the prototype |
| **Prompt engineering** | Designing the instruction given to the model | Zero-shot, few-shot and OCR prompt variants |
| **RAG** (Retrieval-Augmented Generation) | Retrieving external documents before answering | Optional in the brief; not used in the final system |

## 4. Running and inference

| Term | Meaning | Role in ViVQA-VLM |
|---|---|---|
| **Zero-shot** | Using the model without any task-specific training | Baseline B1 |
| **Inference** | Running the model to produce answers (as opposed to training) | Greedy decoding, `max_new_tokens` 32 |
| **Wall-clock time** | Real elapsed time | Reported for training and inference |
| **Checkpoint** | A saved state of training | Allows resuming after a Colab disconnect |
| **Hallucination** | A fluent answer that is not supported by the image | Measured with POPE-vi |
| **Calibration threshold (τ)** | A decision threshold on the yes/no score margin, chosen on a calibration set | Fixes the "yes" bias of SH in the prototype (τ* = 4.85) |

## 5. Evaluation and reproducibility

| Term | Meaning | Role in ViVQA-VLM |
|---|---|---|
| **Baseline** | The reference system before any improvement | Every improvement is compared with it |
| **EM** (Exact Match) | 1 if the normalised answer equals a gold answer, else 0 | Primary metric |
| **VQA Accuracy** | The standard VQA score that credits agreement with several annotators | Primary metric |
| **ANLS** (Average Normalized Levenshtein Similarity) | String similarity that tolerates small spelling differences | Primary metric, suited to scene text |
| **Token-F1** | Overlap of answer tokens between prediction and gold | Secondary metric (comparison with published F1) |
| **Ablation study** | Switching components on/off to see which one causes an improvement | Mandatory (OCR at train/test, LoRA rank/modules, epochs) |
| **Error analysis** | Studying where and how the model fails | Mandatory (automatic + manual audit) |
| **POPE / POPE-vi** | Polling-based object-probing evaluation of hallucination; POPE-vi is our Vietnamese version | Hallucination analysis (H4) |
| **McNemar test** | Paired significance test for two systems scored on the same questions | Used for every EM comparison |
| **Bootstrap CI95** | Confidence interval obtained by resampling questions (or images) | Used for ANLS and effect sizes |
| **Pre-registered rule** | A decision rule written and committed before running the experiment | Prevents choosing conclusions after seeing results |
| **Split** (train/dev/test) | Fixed partition of the data | Fixed files with sha256; seed 42 |
| **Seed** | Fixed random number so a run can be repeated exactly | 42 (stability check with 43, 44) |
| **Run signature** | A fingerprint of everything that affects a run | Blocks resuming a run with a different configuration |
| **Reproducibility** | Others can rerun the work and obtain the same results | Guiding principle of the project |
| **BLEU / CIDEr** | Metrics for long generated sentences | ⚠️ Secondary only, not used as primary metrics |

## 6. Products and tools

| Term | Meaning | Role in ViVQA-VLM |
|---|---|---|
| **Prototype** | A working demo of the evaluated system | Gradio web app: upload a photo → ask in Vietnamese → answer + confidence + OCR evidence |
| **Google Colab** | Browser-based notebooks with rented GPUs | L4 for training/eval, T4 for OCR caches |
| **GPU / VRAM** | Graphics card / its memory | The scarce resource that drives the efficiency design |
| **`transformers`** | Hugging Face library to load and run models | Pinned at 5.17.0 |
| **Gradio** | Python library for quick web demos | Prototype interface |

## 7. Academic and capstone process

| Term | Meaning | Role in ViVQA-VLM |
|---|---|---|
| **Thesis** | The written report of the whole study | Main written deliverable, in English |
| **Capstone project** | The graduation project | This project (AIP491) |
| **Defense** | Presentation and Q&A in front of the committee | Final milestone |
| **Supervisor** | The academic advisor | Assoc. Prof. Đặng Ngọc Minh Đức |
| **Review 1 / Review 2** | Progress reviews during the term | Week 3 (Review 1), Week 7 (Review 2) |
| **Research gap** | What existing work does not yet do well | Four gaps (G1–G4), each backed by evidence |
| **Research question / hypothesis** | The question the study answers / the prediction tested | e.g. "adding the OCR text to the prompt improves EM on ViTextVQA" |
| **Contribution** | What is new compared with existing work | At least one verified improvement over the baseline |
| **Reproducibility package** | Code + adapters + configs + logs so that others can rerun the work | Submitted at the end of the term |

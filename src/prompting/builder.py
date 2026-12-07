"""
builder.py — Builds the multimodal prompt for the VLM.

WHY THIS MODULE MATTERS FOR THE CAPSTONE:
    The project brief requires an ablation study: zero-shot vs prompt-optimized vs LoRA;
    with/without OCR; with/without RAG. Core design idea: ALL input-level
    ablations differ ONLY in the PROMPT — same model, same seed,
    same split. This gives comparisons "under identical conditions" as the brief requires.

    The model does not change -> only `mode` changes -> one row of the ablation table.

Usage:
    text = build_prompt(question, mode="ocr", ocr_texts=[...])
    messages = to_chat_messages(image, text)          # Qwen2.5-VL chat format
    inputs = processor.apply_chat_template(messages, ...)
"""
from __future__ import annotations
from typing import List, Optional


# Valid prompt modes (match prompting.mode in the config)
VALID_MODES = {"zero_shot", "prompt_optimized", "ocr", "rag", "ocr_rag", "few_shot"}
OCR_MODES = {"ocr", "ocr_rag"}

# W08 OCR-enhanced prompting: template of the inserted OCR text line (selected on dev, written to run_signature).
#   v1 : neutral.
#   v2 : warns that OCR may be wrong -> the model does not copy blindly when OCR misreads diacritics/characters.
OCR_TEMPLATES = {
    "v1": "Văn bản đọc được trong ảnh: {ocr}",
    "v2": "Văn bản OCR trích từ ảnh (có thể sai chính tả hoặc thiếu dấu): {ocr}",
}
OCR_JOINER = " | "

# W07 few-shot control: header of the example block (text ONLY, without the example images) — its only purpose is
# show the model the dataset's answer FORMAT (short, exact words), to separate "learning the format" from QLoRA.
FEW_SHOT_HEADER = "Một số ví dụ về cách viết đáp án (không kèm ảnh của các ví dụ):"

# System instruction: forces the model to answer SHORTLY, in Vietnamese -> fits the EM/VQA-Acc metrics.
# (Rambling answers fail EM even when the meaning is right — constrain the length in the prompt itself.)
_SYSTEM_VI = (
    "Bạn là trợ lý hỏi đáp hình ảnh tiếng Việt. "
    "Hãy trả lời thật NGẮN GỌN và CHÍNH XÁC bằng tiếng Việt, "
    "chỉ đưa ra đáp án, không giải thích dài dòng."
)


def build_prompt(
    question: str,
    mode: str = "zero_shot",
    ocr_texts: Optional[List[str]] = None,
    retrieved_context: Optional[str] = None,
    examples: Optional[List[dict]] = None,
    ocr_template: str = "v1",
) -> str:
    """
    Build the TEXT part of the prompt for the given ablation mode.

    Args:
        question: the Vietnamese question.
        mode: one of VALID_MODES.
            - zero_shot      : the question only (raw baseline).
            - prompt_optimized: adds a format instruction, still no OCR/RAG.
            - ocr            : inserts the OCR text read from the image (for ViTextVQA).
            - rag            : inserts retrieved context.
            - ocr_rag        : uses both.
        ocr_texts: list of strings extracted by PaddleOCR/VietOCR (cached by step 3).
        retrieved_context: text provided by the RAG module.
        examples: (few_shot mode only) list of {"question", "answer"} from TRAIN — answer-format examples.
        ocr_template: key in OCR_TEMPLATES (only used in the ocr / ocr_rag modes).

    Returns:
        The complete prompt string (image not attached yet).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode='{mode}' is invalid. Choose from {VALID_MODES}.")

    parts: List[str] = []

    # 0) few_shot: example block (text only) + the question in exactly the format of the examples.
    if mode == "few_shot":
        if not examples:
            raise ValueError("mode='few_shot' requires examples (list of {question, answer} from train)")
        parts.append(FEW_SHOT_HEADER)
        for e in examples:
            parts.append(f"Câu hỏi: {e['question']}\nTrả lời: {e['answer']}")
        parts.append(f"Câu hỏi: {question}\nTrả lời:")
        return "\n".join(parts)

    # 1) Insert OCR evidence (ocr / ocr_rag modes) — placed BEFORE the question so the model
    #    treat it as context when reading text in the image. This is "OCR-enhanced prompting".
    #    Image without text (empty OCR) -> insert NOTHING -> the prompt is identical to zero-shot.
    if mode in OCR_MODES and ocr_texts:
        if ocr_template not in OCR_TEMPLATES:
            raise ValueError(f"ocr_template='{ocr_template}' is invalid. Choose from {sorted(OCR_TEMPLATES)}.")
        joined = OCR_JOINER.join(t.strip() for t in ocr_texts if t and t.strip())
        if joined:
            parts.append(OCR_TEMPLATES[ocr_template].format(ocr=joined))

    # 2) Insert retrieved context (rag / ocr_rag modes)
    if mode in ("rag", "ocr_rag") and retrieved_context:
        parts.append(f"Ngữ cảnh tham khảo: {retrieved_context.strip()}")

    # 3) Question + format instruction.
    #    W08: mode "ocr" uses EXACTLY the question line of zero_shot -> the "with / without OCR" ablation differs only by
    #    exactly ONE OCR line. (The pre-W08 version also added the instruction "Trả lời ngắn gọn..." -> two variables mixed.)
    if mode in ("zero_shot", "ocr"):
        parts.append(f"Câu hỏi: {question}")
    else:
        # prompt_optimized and the augmentation modes all add the output constraint.
        parts.append(f"Câu hỏi: {question}\nTrả lời ngắn gọn bằng tiếng Việt:")

    return "\n".join(parts)


def prompt_for_sample(sample: dict, prompting: dict) -> str:
    """
    Prompt of ONE sample according to the `prompting` section of the config — the ONLY function used for both training
    (train_qlora collate) and eval (run_eval) -> the training prompt is identical to the eval prompt.

    OCR mode: the sample must have the key "ocr_texts" (attached by src.data.ocr.attach_ocr, may be an empty list).
    Missing key -> error; it NEVER silently falls back to the zero-shot prompt.
    """
    mode = prompting["mode"]
    if mode in OCR_MODES and "ocr_texts" not in sample:
        raise ValueError(f"mode='{mode}' but sample {sample.get('question_id')} has no 'ocr_texts' "
                         f"(OCR cache not attached?)")
    return build_prompt(sample["question"], mode=mode, ocr_texts=sample.get("ocr_texts"),
                        examples=prompting.get("few_shot_examples"),
                        ocr_template=(prompting.get("ocr") or {}).get("template", "v1"))


def to_chat_messages(image, prompt_text: str, system: str = _SYSTEM_VI) -> list:
    """
    Wrap (image, prompt_text) into the Qwen2.5-VL "messages" format.

    'image' may be a PIL.Image or a path/URL — Qwen's processor accepts both.
    Other backbones (BLIP-2/Florence-2) use a different messages structure; this is a separate
    function so only one place needs to change when the model changes.
    """
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt_text},
            ],
        },
    ]


def _selftest() -> None:
    q = "Trên tấm biển ghi chữ gì?"
    zs = build_prompt(q)
    assert zs == "Câu hỏi: Trên tấm biển ghi chữ gì?", zs                     # B1/B2 do NOT change
    o = build_prompt(q, mode="ocr", ocr_texts=[" CẤM ĐỖ XE ", "", "24/24"])
    assert o == "Văn bản đọc được trong ảnh: CẤM ĐỖ XE | 24/24\n" + zs, o     # differs from zero-shot by exactly 1 line
    assert build_prompt(q, mode="ocr", ocr_texts=[]) == zs                    # image without text -> = zero-shot
    assert build_prompt(q, mode="ocr", ocr_texts=None) == zs
    assert build_prompt(q, mode="ocr", ocr_texts=["A"], ocr_template="v2").startswith("Văn bản OCR trích từ ảnh")
    try:
        build_prompt(q, mode="ocr", ocr_texts=["A"], ocr_template="v9")
        raise AssertionError("unknown template not blocked")
    except ValueError:
        pass
    # prompt_optimized keeps the old behaviour
    assert build_prompt(q, mode="prompt_optimized").endswith("\nTrả lời ngắn gọn bằng tiếng Việt:")
    # prompt_for_sample: shared by train and eval; OCR mode without ocr_texts -> error
    s = {"question_id": "t1", "question": q}
    assert prompt_for_sample(s, {"mode": "zero_shot"}) == zs
    assert prompt_for_sample({**s, "ocr_texts": ["A"]}, {"mode": "ocr", "ocr": {"template": "v1"}}) == \
        "Văn bản đọc được trong ảnh: A\n" + zs
    try:
        prompt_for_sample(s, {"mode": "ocr"})
        raise AssertionError("sample missing ocr_texts not blocked")
    except ValueError:
        pass
    print("builder SELFTEST OK")


# --- Smoke test: `python -m src.prompting.builder` ---
if __name__ == "__main__":
    _selftest()
    q = "Trên tấm biển ghi chữ gì?"
    for mode in ["zero_shot", "prompt_optimized", "ocr", "ocr_rag"]:
        print(f"\n===== mode = {mode} =====")
        print(build_prompt(q, mode=mode,
                           ocr_texts=["CẤM ĐỖ XE", "24/24"],
                           retrieved_context="Biển P.131 cấm đỗ xe."))

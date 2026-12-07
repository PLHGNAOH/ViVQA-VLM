"""
lora_targets.py — Selects the layers that receive LoRA in Qwen2.5-VL and CHECKS that LoRA does not leak into the vision encoder.

Problem (W10, ablation H3/H4):
  Qwen2.5-VL has TWO blocks that use the same layer names:
    - LLM decoder : ...layers.<i>.self_attn.{q,k,v,o}_proj  and  ...layers.<i>.mlp.{gate,up,down}_proj
    - Vision tower: ...visual.blocks.<i>.attn.{qkv,proj}     and  ...visual.blocks.<i>.mlp.{gate,up,down}_proj
  PEFT matches a LIST of `target_modules` by layer-name SUFFIX. Writing ["gate_proj", "up_proj", "down_proj"]
  would attach LoRA to the vision tower's MLP AS WELL -> the "all-linear" ablation would no longer be a clean comparison with
  attention-only (different placement and parameter budget). The current attention-only configuration is safe
  (vision uses `qkv`/`proj`, there is no q_proj), but every new configuration must go through this module.

Solution:
  1. PRESETS: preset name -> target_modules. Presets with MLP use a REGEX (PEFT matches with re.fullmatch)
     that accepts only `layers.<i>.(self_attn|mlp)...` layers and rejects every name containing "visual".
  2. `audit_lora_modules(model)`: after attaching LoRA, list the attached layers by block (LLM / vision) and
     by suffix, and count the real LoRA parameters. Any vision layer -> error (stops before spending 3 GPU hours).
  3. `expected_lora_params(...)`: the parameter count computed by hand from the architecture sizes (to cross-check the log and
     to state in the thesis: "same parameter budget").

The preset/counting part is pure Python (no torch needed) -> testable offline:
    python -m src.adaptation.lora_targets --selftest
"""
from __future__ import annotations

import argparse
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

ATTN_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_SUFFIXES = ("gate_proj", "up_proj", "down_proj")

# Regex that matches EXACTLY the linear layers of the LLM decoder (no vision-tower layer, no lm_head).
ALL_LINEAR_LLM_REGEX = (r"^(?!.*visual).*layers\.\d+\."
                        r"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$")

# preset -> (target_modules passed to LoraConfig, suffixes that must be attached)
PRESETS: Dict[str, Dict[str, Any]] = {
    # Keep the old list (W07–W09) UNCHANGED -> signatures and adapter_config of old runs do not change.
    "attn": {"target_modules": list(ATTN_SUFFIXES), "suffixes": ATTN_SUFFIXES},
    "all_linear_llm": {"target_modules": ALL_LINEAR_LLM_REGEX, "suffixes": ATTN_SUFFIXES + MLP_SUFFIXES},
}

# LLM decoder size of Qwen2.5-VL-3B-Instruct (config.json on HF).
QWEN25VL_3B_LLM = {"model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "num_layers": 36, "hidden": 2048,
                   "intermediate": 11008, "num_heads": 16, "num_kv_heads": 2}


def preset_target_modules(name: str) -> Union[List[str], str]:
    if name not in PRESETS:
        raise ValueError(f"--lora_targets must be one of {list(PRESETS)}")
    tm = PRESETS[name]["target_modules"]
    return list(tm) if isinstance(tm, (list, tuple)) else tm


def preset_of(target_modules: Union[Sequence[str], str]) -> Optional[str]:
    """Reverse direction: target_modules in the config -> preset name (None if it matches no preset)."""
    for name, p in PRESETS.items():
        tm = p["target_modules"]
        if isinstance(tm, str) and isinstance(target_modules, str) and tm == target_modules:
            return name
        if not isinstance(tm, str) and not isinstance(target_modules, str) and list(tm) == list(target_modules):
            return name
    return None


def peft_matches(key: str, target_modules: Union[Sequence[str], str]) -> bool:
    """Emulates PEFT's matching rule (peft.tuners.tuners_utils.check_target_module_exists):
    string -> re.fullmatch; list -> key == t or key ends with '.' + t."""
    if isinstance(target_modules, str):
        return re.fullmatch(target_modules, key) is not None
    return any(key == t or key.endswith("." + t) for t in target_modules)


def tower_of(name: str) -> str:
    return "vision" if "visual" in name else "llm"


def suffix_of(name: str) -> str:
    return name.rsplit(".", 1)[-1]


def expected_lora_params(r: int, suffixes: Iterable[str], arch: Dict[str, int] = QWEN25VL_3B_LLM) -> int:
    """Number of LoRA parameters = sum_layers r * (in + out). LLM decoder only (vision is not wrapped)."""
    h, inter = arch["hidden"], arch["intermediate"]
    kv = arch["num_kv_heads"] * (h // arch["num_heads"])
    shapes = {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
              "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
    per_layer = sum(r * (shapes[s][0] + shapes[s][1]) for s in suffixes)
    return per_layer * arch["num_layers"]


def summarize_targets(names: Iterable[str]) -> Dict[str, Any]:
    """Group the list of LoRA-wrapped layer names into a count table by block and suffix."""
    names = list(names)
    by_tower: Dict[str, int] = {}
    by_suffix: Dict[str, int] = {}
    for n in names:
        by_tower[tower_of(n)] = by_tower.get(tower_of(n), 0) + 1
        by_suffix[suffix_of(n)] = by_suffix.get(suffix_of(n), 0) + 1
    return {"n_modules": len(names), "by_tower": dict(sorted(by_tower.items())),
            "by_suffix": dict(sorted(by_suffix.items())),
            "vision_examples": [n for n in names if tower_of(n) == "vision"][:5]}


def check_summary(summary: Dict[str, Any], expected_suffixes: Optional[Sequence[str]] = None,
                  num_layers: Optional[int] = None, allow_vision: bool = False) -> None:
    """Stop if LoRA leaks into the vision tower, or (when the preset is known) suffixes are missing/extra, or the layer/suffix counts mismatch."""
    if not allow_vision and summary["by_tower"].get("vision", 0):
        raise ValueError(f"LoRA was attached to {summary['by_tower']['vision']} layers of the VISION tower "
                         f"(e.g. {summary['vision_examples']}) -> fix target_modules (use the all_linear_llm preset)")
    if summary["n_modules"] == 0:
        raise ValueError("No layer received LoRA -> target_modules does not match the model's layer names")
    if expected_suffixes is not None:
        got = set(summary["by_suffix"])
        if got != set(expected_suffixes):
            raise ValueError(f"Wrapped suffixes {sorted(got)} ≠ expected {sorted(expected_suffixes)}")
        if num_layers is not None:
            bad = {s: c for s, c in summary["by_suffix"].items() if c != num_layers}
            if bad:
                raise ValueError(f"Each suffix must have exactly {num_layers} layers (1 per decoder layer), mismatched: {bad}")


def audit_lora_modules(model, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """After get_peft_model: which layers have LoRA, how many real LoRA parameters, whether anything leaked into vision.

    LoRA parameters are counted directly from lora_A/lora_B (independent of how PEFT counts a 4-bit model).
    Error -> raise before training (costs ≈ 4 minutes of model loading instead of 3 hours of training a wrong configuration).
    """
    names, lora_params = [], 0
    for name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and len(getattr(mod, "lora_A")):
            names.append(name)
            for sub in list(mod.lora_A.values()) + list(mod.lora_B.values()):
                lora_params += sum(p.numel() for p in sub.parameters())
    summary = summarize_targets(names)
    lcfg = cfg["lora"]
    preset = preset_of(lcfg["target_modules"])
    expected_suffixes = PRESETS[preset]["suffixes"] if preset else None
    arch = QWEN25VL_3B_LLM if cfg["model"].get("model_id") == QWEN25VL_3B_LLM["model_id"] else None
    check_summary(summary, expected_suffixes, arch["num_layers"] if arch else None,
                  allow_vision=bool(lcfg.get("allow_vision", False)))
    expected = expected_lora_params(int(lcfg["r"]), expected_suffixes) if (arch and expected_suffixes) else None
    if expected is not None and expected != lora_params:
        raise ValueError(f"Counted LoRA parameters {lora_params:,} ≠ hand-computed {expected:,} -> check the architecture/target_modules")
    return {**summary, "preset": preset, "lora_params_counted": lora_params,
            "lora_params_expected": expected, "r": int(lcfg["r"]), "lora_alpha": lcfg["lora_alpha"]}


# --------------------------------------------------------------------------- #
# Offline tests — class names follow the transformers 5.x layout AND the old layout (4.49–4.51)
# --------------------------------------------------------------------------- #
def _fake_module_names(layout: str, n_layers: int = 36, n_blocks: int = 32) -> List[str]:
    if layout == "v5":
        llm, vis = "model.language_model.layers", "model.visual.blocks"
        merger = "model.visual.merger.mlp"
    else:   # old layout: model.layers / visual.blocks
        llm, vis, merger = "model.layers", "visual.blocks", "visual.merger.mlp"
    names = []
    for i in range(n_layers):
        names += [f"{llm}.{i}.self_attn.{s}" for s in ATTN_SUFFIXES]
        names += [f"{llm}.{i}.mlp.{s}" for s in MLP_SUFFIXES]
    for i in range(n_blocks):
        names += [f"{vis}.{i}.attn.qkv", f"{vis}.{i}.attn.proj"]
        names += [f"{vis}.{i}.mlp.{s}" for s in MLP_SUFFIXES]
    names += [f"{merger}.0", f"{merger}.2", "lm_head", "model.embed_tokens"]
    return names


class _P:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n


class _Lin:
    """Fake linear layer: if LoRA is attached it has lora_A/lora_B (adapter dict -> module with parameters())."""
    def __init__(self, fan_in=0, fan_out=0, r=0):
        if r:
            self.lora_A = {"default": _Mod(r * fan_in)}
            self.lora_B = {"default": _Mod(fan_out * r)}


class _Mod:
    def __init__(self, n):
        self._n = n

    def parameters(self):
        return [_P(self._n)]


class _FakePeft:
    def __init__(self, names, target_modules, r, arch=QWEN25VL_3B_LLM):
        h, inter = arch["hidden"], arch["intermediate"]
        kv = arch["num_kv_heads"] * (h // arch["num_heads"])
        shp = {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
               "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
        self._mods = [("", object())]
        for n in names:
            hit = peft_matches(n, target_modules)
            fi, fo = shp.get(suffix_of(n), (1280, 1280))
            self._mods.append(("base_model.model." + n, _Lin(fi, fo, r if hit else 0)))

    def named_modules(self):
        return iter(self._mods)


def _selftest_audit() -> None:
    names = _fake_module_names("v5")
    for preset, r, n_mod in (("attn", 16, 144), ("attn", 64, 144), ("all_linear_llm", 4, 252)):
        cfg = {"model": {"model_id": QWEN25VL_3B_LLM["model_id"]},
               "lora": {"r": r, "lora_alpha": 2 * r, "target_modules": preset_target_modules(preset)}}
        a = audit_lora_modules(_FakePeft(names, cfg["lora"]["target_modules"], r), cfg)
        assert a["by_tower"] == {"llm": n_mod} and a["preset"] == preset, a
        assert a["lora_params_counted"] == a["lora_params_expected"] == expected_lora_params(r, PRESETS[preset]["suffixes"])
    # naive suffix list -> vision layers slip in -> the audit must stop
    naive = list(ATTN_SUFFIXES + MLP_SUFFIXES)
    cfg = {"model": {"model_id": QWEN25VL_3B_LLM["model_id"]}, "lora": {"r": 4, "lora_alpha": 8, "target_modules": naive}}
    try:
        audit_lora_modules(_FakePeft(names, naive, 4), cfg)
        raise AssertionError("the audit does not block LoRA leaking into vision")
    except ValueError:
        pass
    print("lora audit OK")


def _selftest() -> None:
    # (a) parameter count: attention r=16 must match exactly the number logged in W07–W09 (7,372,800)
    assert expected_lora_params(16, ATTN_SUFFIXES) == 7_372_800
    assert expected_lora_params(64, ATTN_SUFFIXES) == 29_491_200
    assert expected_lora_params(4, ATTN_SUFFIXES + MLP_SUFFIXES) == 7_483_392   # same budget (+1.5%)
    assert expected_lora_params(16, ATTN_SUFFIXES + MLP_SUFFIXES) == 29_933_568

    for layout in ("v5", "old"):
        names = _fake_module_names(layout)
        # (b) attn preset (old list): exactly 36×4 LLM layers, 0 vision layers
        s = summarize_targets(n for n in names if peft_matches(n, preset_target_modules("attn")))
        assert s["by_tower"] == {"llm": 144} and s["by_suffix"] == {k: 36 for k in ATTN_SUFFIXES}, s
        check_summary(s, ATTN_SUFFIXES, 36)
        # (c) all_linear_llm preset (regex): exactly 36×7 LLM layers, 0 vision layers, no lm_head/merger
        s = summarize_targets(n for n in names if peft_matches(n, preset_target_modules("all_linear_llm")))
        assert s["by_tower"] == {"llm": 252}, s
        assert s["by_suffix"] == {k: 36 for k in ATTN_SUFFIXES + MLP_SUFFIXES}, s
        check_summary(s, ATTN_SUFFIXES + MLP_SUFFIXES, 36)
        # (d) TRAP: a naive list of MLP suffixes -> lets 32×3 vision layers through -> must be blocked
        naive = list(ATTN_SUFFIXES + MLP_SUFFIXES)
        s = summarize_targets(n for n in names if peft_matches(n, naive))
        assert s["by_tower"] == {"llm": 252, "vision": 96}, s
        try:
            check_summary(s)
            raise AssertionError("LoRA leaking into vision not blocked")
        except ValueError:
            pass

    # (e) missing suffix / wrong layer count -> blocked
    for bad in [{"n_modules": 108, "by_tower": {"llm": 108}, "by_suffix": {"q_proj": 36, "k_proj": 36, "v_proj": 36}},
                {"n_modules": 140, "by_tower": {"llm": 140},
                 "by_suffix": {"q_proj": 36, "k_proj": 36, "v_proj": 36, "o_proj": 32}},
                {"n_modules": 0, "by_tower": {}, "by_suffix": {}}]:
        try:
            check_summary({**bad, "vision_examples": []}, ATTN_SUFFIXES, 36)
            raise AssertionError(f"{bad} not blocked")
        except ValueError:
            pass

    # (e2) audit_lora_modules on a fake model (same named_modules / lora_A / lora_B interface as PEFT)
    _selftest_audit()

    # (f) preset_of recognises the preset again (so signatures of old runs are not misassigned)
    assert preset_of(["q_proj", "k_proj", "v_proj", "o_proj"]) == "attn"
    assert preset_of(ALL_LINEAR_LLM_REGEX) == "all_linear_llm"
    assert preset_of(["q_proj", "v_proj"]) is None
    try:
        preset_target_modules("all_linear")
        raise AssertionError("unknown preset not blocked")
    except ValueError:
        pass
    print("lora targets OK")
    print("SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA target_modules presets for Qwen2.5-VL + check that nothing leaks into vision.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--show", action="store_true", help="Print the preset table + hand-computed parameter counts per r")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
        return
    for name, p in PRESETS.items():
        for r in (4, 16, 64):
            print(f"{name:<15} r={r:<3} target_modules={p['target_modules']!r:.60} "
                  f"params={expected_lora_params(r, p['suffixes']):,}")


if __name__ == "__main__":
    main()

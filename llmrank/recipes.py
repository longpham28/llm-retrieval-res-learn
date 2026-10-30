"""Supported evidence recipe identities."""

def recipe_name(setting, k, slot, no_stage1):
    if setting not in ("all-llm", "new-llm") or k not in (0, 3, 5, 10):
        raise ValueError("Use a supported setting and k in {0,3,5,10}")
    if setting == "all-llm" and (k != 5 or slot != "token"):
        raise ValueError("The all-llm evidence recipe requires k=5 and llm-slot token")
    if no_stage1 and (setting != "all-llm" or slot != "token" or k != 5):
        raise ValueError("--no-stage1 requires all-llm, k=5 and llm-slot token")
    if slot not in ("token", "none", "answer-rate") or (slot != "token" and k != 5):
        raise ValueError("The none and answer-rate slots require new-llm with k=5")
    return f"evidence-k{k}-{slot}" + ("-nostage1" if no_stage1 else "")


def is_evidence_method(name, setting):
    if setting == "all-llm":
        return name in ("evidence-k5-token", "evidence-k5-token-nostage1")
    return setting == "new-llm" and name in {
        "evidence-k0-token", "evidence-k3-token", "evidence-k5-token", "evidence-k10-token",
        "evidence-k5-none", "evidence-k5-answer-rate"}


def stage1_source(setting, slot):
    if setting not in ("all-llm", "new-llm") or slot not in ("token", "none", "answer-rate"):
        raise ValueError("Unknown setting or LLM slot")
    source_slot = "token" if slot == "answer-rate" else slot
    stages = (["step_a"] if slot in ("none", "answer-rate") else
              ["joint"] if setting == "all-llm" else ["step_a", "step_b"])
    return source_slot, stages


def protocol_steps(setting, slot, models, splits):
    _, stages = stage1_source(setting, slot)
    pools = {"joint": models, "step_a": splits["existing_llms"], "step_b": splits["new_llms"]}
    return [(stage, pools[stage]) for stage in stages]

"""Masterclass M7: compare two chain versions on a dataset and gate the release on the result."""

from statistics import mean

from app.chains import triage_chain
from app.rules_model import RulesChatModel

DATASET = [
    {"inputs": {"text": "I was charged twice, please refund."}, "outputs": {"category": "billing", "max_words": 12}},
    {"inputs": {"text": "Production is down for all users!"}, "outputs": {"category": "bug", "max_words": 12}},
    {"inputs": {"text": "The app crashes when I export a report."}, "outputs": {"category": "bug", "max_words": 12}},
    {
        "inputs": {"text": "Cannot log in after the password reset."},
        "outputs": {"category": "account", "max_words": 12},
    },
    {
        "inputs": {"text": "My invoice for October lists a seat we removed in September, which seems wrong."},
        "outputs": {"category": "billing", "max_words": 12},
    },
]


def make_target(chain):
    """inputs -> plain JSON-serialisable dict, the shape LangSmith stores as run outputs."""

    def target(inputs: dict) -> dict:
        out = chain.invoke(inputs)
        return {"summary": out["summary"], "category": out["label"].category}

    return target


# Evaluators take (outputs, reference_outputs), the same argument names LangSmith's evaluate() passes.
def correct_category(outputs: dict, reference_outputs: dict) -> bool:
    return outputs["category"] == reference_outputs["category"]


def concise_summary(outputs: dict, reference_outputs: dict) -> bool:
    return len(outputs["summary"].split()) <= reference_outputs["max_words"]


EVALUATORS = [correct_category, concise_summary]


def run_experiment(name: str, chain) -> dict[str, float]:
    target = make_target(chain)
    outputs = [target(row["inputs"]) for row in DATASET]
    scores = {
        ev.__name__: mean(float(ev(out, row["outputs"])) for out, row in zip(outputs, DATASET, strict=True))
        for ev in EVALUATORS
    }
    print(f"{name:>9}:", {k: round(v, 2) for k, v in scores.items()})
    return scores


baseline = run_experiment("baseline", triage_chain(RulesChatModel(max_words=16)))
candidate = run_experiment("candidate", triage_chain(RulesChatModel(max_words=8)))

# Release gate: no metric may drop by more than the tolerance; at least one must improve.
TOLERANCE = 0.05
regressions = [k for k in baseline if candidate[k] < baseline[k] - TOLERANCE]
improved = [k for k in baseline if candidate[k] > baseline[k]]
print("regressions:", regressions, "| improved:", improved, "| ship:", not regressions and bool(improved))

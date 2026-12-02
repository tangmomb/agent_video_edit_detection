"""train_model côté agents : toujours la régression logistique (mlp retiré le 02/12/2026)."""

from agents import model_researcher


class FakeLab:
    def __init__(self):
        self.calls = []

    def train_model(self, **kw):
        self.calls.append(kw)
        return {"experiment_id": "exp_x"}

    def __getattr__(self, name):  # autres outils (make_split…) : référencés par make, jamais appelés
        return lambda *a, **kw: None


def _tool(lab):
    agent = model_researcher.make(lab)  # n'appelle rien sur le labo
    return next(t for t in agent.tools if t.name == "train_model")


def test_schema_has_no_model_choice():
    schema = _tool(FakeLab()).input_schema
    assert "model" not in schema["properties"]
    assert schema["required"] == ["embeddings"]
    assert "mlp" not in model_researcher.SYSTEM


def test_always_logreg_even_if_model_sent():
    lab = FakeLab()
    tool = _tool(lab)
    tool.call({"embeddings": ["clip_b32:full"]})
    tool.call({"embeddings": ["clip_b32:full"], "model": "mlp", "params": {"C": 0.01}})
    assert [c["model"] for c in lab.calls] == ["logreg", "logreg"]
    assert lab.calls[1]["params"] == {"C": 0.01}

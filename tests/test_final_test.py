"""run_final_test (agents/orchestrator.py) : il ne teste que candidat_a_tester, choisi par le code,
et ne promeut rien. Outil de l'Evaluator jusqu'au retrait de cet agent (02/12/2026)."""

import json

import pytest

from agents import orchestrator
from agents.runner import Session

PROMOTING = ("save_model", "select_production")


@pytest.fixture
def ft_lab(lab, lab_dirs):
    """Lab dont le candidat et le blocage sont fixés par le test ; final_test et la mise en
    production sont espionnés."""
    calls = {"final_test": [], "promotion": []}
    state = {"split": "split_001", "candidate": "exp_002", "blocked": None}
    lab.latest_split = lambda: state["split"]
    lab.candidate_to_test = lambda sid, precision=0.9: state["candidate"]
    lab.retest_blocked = lambda sid, precision=0.9: state["blocked"]
    lab.final_test = lambda eid, precision=0.9: calls["final_test"].append(eid) or {"statut": "réussi"}
    for name in PROMOTING:
        setattr(lab, name, lambda *a, _n=name, **k: calls["promotion"].append(_n))
    return lab, state, calls, lab_dirs["exp"]


def _tool(lab):
    return orchestrator.final_test_tool(lab)


def test_tests_the_code_chosen_candidate(ft_lab):
    lab, _, calls, _ = ft_lab
    assert json.loads(_tool(lab).call({})) == {"statut": "réussi"}
    assert calls["final_test"] == ["exp_002"]


def test_no_experiment_choice():
    """Aucun paramètre : l'agent ne choisit que le moment, jamais l'expérience."""
    assert _tool(None).input_schema["properties"] == {}


@pytest.mark.parametrize("field, value", [("split", None), ("candidate", None)])
def test_refuses_without_split_or_candidate(ft_lab, field, value):
    lab, state, calls, _ = ft_lab
    state[field] = value
    assert "error" in json.loads(_tool(lab).call({}))
    assert calls["final_test"] == []


def test_refuses_when_retest_blocked(ft_lab):
    lab, state, calls, _ = ft_lab
    state["blocked"] = "test déjà échoué sur split_001"
    assert json.loads(_tool(lab).call({}))["error"] == "test déjà échoué sur split_001"
    assert calls["final_test"] == []


def test_never_promotes(ft_lab):
    lab, _, calls, exp_dir = ft_lab
    tool = _tool(lab)
    for _ in range(3):
        tool.call({})
    assert calls["promotion"] == []
    assert not (exp_dir / "production.json").exists()


def test_orchestrator_has_no_promotion_tool(tmp_path):
    """Ni l'orchestrateur ni ses sous-agents n'ont d'outil de mise en production, même indirect."""
    s = Session(1.0, completion=lambda **k: None, run_dir=tmp_path / "run", verbose=False,
                model="mistral/mistral-large-4-0")
    orch = orchestrator.make(_Strict(), s)
    names = {t.name for t in orch.tools}
    assert "run_final_test" in names and "ask_evaluator" not in names
    for t in orch.tools:
        fn = t.fn
        assert getattr(fn, "__name__", "") not in PROMOTING
        co = set(getattr(getattr(fn, "__code__", None), "co_names", ()))
        assert not co & set(PROMOTING), f"{t.name} appelle {co & set(PROMOTING)}"


class _Strict:
    """Faux Lab qui échoue au moindre appel de mise en production (et répond à tout le reste)."""

    def __getattr__(self, name):
        if name in PROMOTING:
            raise AssertionError(f"accès à {name}")
        return lambda *a, **k: None

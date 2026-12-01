"""Réponses d'outils traduites pour les agents (agents.runner.for_agents) : vidéos, pas chaînes."""

import json

from agents.runner import Tool, for_agents


def test_keys_renamed_and_dropped_at_any_depth():
    lab_out = {"val": {"ap_par_chaine": 0.97, "seuil_prudent": {"chaines_par_tirage": 148}},
               "dev": {"chaines_distinctes": 924, "videos": 924, "moyenne_videos_par_chaine": 1.0},
               "splits": [{"chaines_dev": 945, "chaines_test": 150, "clips_dev": 945}],
               "contre_production": {"chaines": 32, "images": 891}}
    assert for_agents(lab_out) == {
        "val": {"ap_par_video": 0.97, "seuil_prudent": {"videos_par_tirage": 148}},
        "dev": {"videos": 924},
        "splits": [{"clips_dev": 945}],
        "contre_production": {"videos": 32, "images": 891}}


def test_existing_key_never_overwritten():
    # "chaines" à côté d'un "videos" déjà présent : on garde les deux valeurs
    assert for_agents({"chaines": 3, "videos": 5}) == {"chaines": 3, "videos": 5}


def test_values_and_unrelated_keys_untouched():
    out = {"chaine": "Ma chaîne cuisine", "anomalie_chaines_dans_dev_et_test": 1, "note": "AP par chaîne"}
    assert for_agents(out) == out


def test_tool_call_translates_json_but_not_text():
    tool = Tool(name="t", description="", input_schema={}, fn=lambda: {"ap_par_chaine": 0.9})
    assert json.loads(tool.call({})) == {"ap_par_video": 0.9}
    text = Tool(name="t", description="", input_schema={}, fn=lambda: "ap_par_chaine")
    assert text.call({}) == "ap_par_chaine"

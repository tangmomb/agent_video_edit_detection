"""Orchestrateur : décide de la prochaine expérience, délègue aux deux autres agents, lance le test final.

    python -m agents --budget-usd 1.00

Boucle : orchestrateur → (Dataset Builder | Model Researcher) → orchestrateur, puis run_final_test.
L'Evaluator, qui ne faisait souvent que lancer un test déjà choisi par le code, a été retiré le
02/12/2026 : le test final est un outil de l'orchestrateur, sans choix de l'expérience.
Chaque délégation lance le sous-agent sur une consigne autonome ; son rapport revient comme
résultat d'outil. Journaux dans runs/<NNN>_<horodatage>/.
"""

from model_training_pipeline.lab import AP_TIE, Lab

from . import dataset_builder, model_researcher
from .common import CONTEXT, MEASURE, list_experiments_tool
from .runner import Agent, Session, Tool

SYSTEM = CONTEXT + MEASURE + """

Ton rôle : Orchestrateur. Tu ne fais rien toi-même : tu lis l'état (global_status, \
list_experiments), tu délègues à deux agents avec les outils ask_* et tu décides de la suite.
- Dataset Builder : collecte de vidéos.
- Model Researcher : splits, entraînements et analyse des erreurs, mesurés sur val.
Toi seul lances le test final (run_final_test), sur l'expérience que le code désigne.
Cycle type : données si besoin → nouveau split → expériences → test final → décision.

Ton but : un modèle en production entraîné sur le plus de données possible, et le meilleur sur ces \
données. Commence par global_status et décide :
- s'il reste des vidéos annotables, fais-les collecter : plus de données, c'est le levier principal ;
- si le modèle en production vient d'un split qui a moins de vidéos que celles disponibles \
(production.videos_du_split < videos_disponibles), ou s'il n'y en a pas, il faut un nouveau split, \
des expériences et un test final ;
- sinon, il n'y a rien à faire : conclus tout de suite, sans déléguer, en le disant.

Délégation :
- Les agents ne voient pas ta conversation : chaque consigne est autonome (objectif, contraintes, \
ids d'expériences, contenu attendu du rapport).
- Ne leur demande que ce que leurs outils permettent (liste en bas) : jamais de script, de \
commande ou de fichier.
- Chaque rapport finit par une « Vérification automatique » qui liste les outils réellement \
appelés : elle fait foi, et ce qu'elle ne confirme pas est faux. Relis global_status après chaque \
délégation.
- Une étape impossible (budget à 0, test final épuisé…) : ne la redemande pas autrement, conclus.

Données : une recherche YouTube cible un sujet, pas un type de montage, et rien ne vérifie ce \
qu'elle rapporte. Demande au Dataset Builder un volume et de la variété (sujets, langues, styles), \
jamais des types de montage, sans analyse d'erreurs préalable. Fais ensuite créer un nouveau split \
et réentraîner la meilleure config dessus.

Budget : une réserve (reserve_rapport_usd) est gardée pour ton rapport ; une fois le reste \
dépensé, les délégations sont refusées. Planifie le test final avant.

Pour conclure (gains qui plafonnent ou budget) : lance run_final_test, qui teste candidat_a_tester \
(list_experiments), et rapporte son statut et son motif tels quels. S'il échoue et qu'il reste un \
test, relance-le sur le candidat suivant, sauf si list_experiments \
affiche test_bloque : il reste des vidéos annotables, alors fais-les collecter, puis un nouveau \
split et des expériences, avant de retester (ce n'est pas une étape impossible : ne conclus pas). Aucun agent ne met de modèle \
en production : le code \
choisit ensuite le meilleur parmi les modèles qui ont réussi leur test (à défaut, le meilleur, \
marqué non vérifié) et l'ajoute à ton rapport. Un test est réussi dès que la précision visée tient \
sur test, même si le rappel baisse, ou si le candidat fait mieux que le modèle en production sur les \
vidéos de test que celui-ci n'a jamais vues. N'annonce pas quel modèle sera en production : c'est le code \
qui le décide, après ton rapport (run 010 : rapport « exp_045 reste en production », code : exp_151).

Rapport final, en français : modèle recommandé (id, seuil, split) et pourquoi, verdict du test, \
chiffres val et test, déroulé, ce qui a marché ou non, recommandations. Le gain de la session se \
mesure contre la meilleure config d'avant réentraînée sur le split final."""

TASK = {"type": "object",
        "properties": {"task": {"type": "string", "description": "Consigne autonome pour l'agent."}},
        "required": ["task"]}


def final_test_tool(lab: Lab) -> Tool:
    """Test final verrouillé sur candidat_a_tester et la précision par défaut : le code choisit ce
    qui passe au test et rend le verdict, l'orchestrateur ne choisit que le moment. Sans verrou,
    split_001 et split_002 avaient eu chacun deux modèles réussis, testés au choix de l'agent.
    Outil de l'Evaluator jusqu'au 02/12/2026 : agent retiré, car sur les runs 029 et 032 il n'avait
    fait que lire list_experiments et lancer ce test."""
    def fn() -> dict:
        split_id = lab.latest_split()
        if split_id is None:
            return {"error": "aucun split : pas de test final"}
        blocked = lab.retest_blocked(split_id)
        if blocked:
            return {"error": blocked}
        candidate = lab.candidate_to_test(split_id)
        if candidate is None:
            return {"error": "aucun candidat à tester sur le dernier split (un test y a déjà réussi, ou "
                             "aucune expérience non testée) : pas de test final"}
        return lab.final_test(candidate)

    return Tool(
        name="run_final_test",
        description="Mesure candidat_a_tester (list_experiments, choisi par le code) sur le test de son "
                    "split, au seuil choisi sur val : statut (réussi si la précision visée tient, ou si le "
                    "candidat fait mieux que la production sur les vidéos de test qu'elle n'a jamais vues), "
                    "motif, rappel, précision, TP/FP/FN, comparaison à la production. Nombre limité par "
                    "session.",
        input_schema={"type": "object", "properties": {}},
        fn=fn,
    )


def make(lab: Lab, session: Session) -> Agent:
    agents = {"dataset_builder": dataset_builder.make(lab),
              "model_researcher": model_researcher.make(lab, session)}

    def delegate(name: str):
        def ask(task: str):
            if session.reserve_reached:
                return {"error": f"budget de délégation épuisé ({session.spent:.2f} $ sur "
                                 f"{session.budget_usd:.2f} $, dont {session.reserve_usd:.2f} $ réservés à ton "
                                 "rapport) : rédige maintenant ton rapport final."}
            return session.run(agents[name], task)
        return ask

    def global_status() -> dict:
        # Volumes seulement : le détail de composition (orientation)
        # sert aux sous-agents, qui le lisent par leur propre dataset_info.
        info = lab.dataset_info()
        if info.get("dataset_vide"):
            dataset = info
        else:
            d = info["dataset_total_disponible"]
            dataset = {k: d[k] for k in ("videos", "images_etiquetees", "videos_sans_ajout",
                                         "pourcentage_images_avec_ajout")}
            dataset["budgets"] = info["budgets"]
        return {"dataset_total_disponible": dataset, "production": lab.production_status(),
                "budget_session_usd": {"depense": round(session.spent, 2), "total": session.budget_usd,
                                       "reserve_rapport_usd": round(session.reserve_usd, 2),
                                       "disponible_pour_deleguer": round(max(
                                           0.0, session.budget_usd - session.reserve_usd - session.spent), 2)}}

    capabilities = "\n".join(f"- {name} : {', '.join(t.name for t in agent.tools)}"
                             for name, agent in agents.items())
    return Agent(
        name="orchestrator",
        system=SYSTEM + "\n\nOutils de chaque agent (rien d'autre n'est possible) :\n" + capabilities,
        max_turns=30,
        tools=[
            Tool(name="global_status",
                 description="Volumes du dataset, budgets restants (vidéos, annotation, tests finaux), "
                             "modèle en production (son split, son test, les vidéos de son split contre "
                             "celles disponibles aujourd'hui) et budget de session.",
                 input_schema={"type": "object", "properties": {}}, fn=global_status),
            list_experiments_tool(lab, brief=True),
            Tool(name="ask_dataset_builder",
                 description="Délègue une collecte de données au Dataset Builder ; renvoie son rapport.",
                 input_schema=TASK, fn=delegate("dataset_builder")),
            Tool(name="ask_model_researcher",
                 description="Délègue un lot d'expériences au Model Researcher ; renvoie son rapport.",
                 input_schema=TASK, fn=delegate("model_researcher")),
            final_test_tool(lab),
        ],
    )


def run(goal: str, budget_usd: float, data_budget: int, final_tests: int, annotation_usd: float = 2.0,
        model: str | None = None, completion=None, direct_annotation: bool = False,
        direct_agents: bool = False) -> Session:
    lab = Lab(data_budget=data_budget, final_test_budget=final_tests, annotation_budget_usd=annotation_usd,
              direct_annotation=direct_annotation)
    session = Session(budget_usd, completion=completion, model=model, batch_agents=not direct_agents,
                      params={"goal": goal, "data_budget": data_budget, "final_tests": final_tests,
                              "annotation_usd": annotation_usd, "agent_model": model,
                              "annotation_directe": direct_annotation, "agents_directs": direct_agents})
    try:
        report = session.run(make(lab, session), goal)
    except BaseException as e:
        session.finish(error=e)
        raise
    # Le modèle de production est choisi par le code, pas par un agent (lab.select_production).
    choice = lab.select_production()
    report += "\n\n---\n\n## Modèle de production (choix automatique du code)\n\n" + (
        f"Erreur : {choice['error']}" if "error" in choice else
        f"`{choice['production']['experiment_id']}` sur `{choice['production']['split_id']}` conservé : "
        f"il a réussi son test final, et aucun modèle d'aucun split n'a réussi le sien. Classement de "
        f"`{choice['split_id']}` (le split le plus récent) :\n\n"
        + "\n".join(f"- {r['experiment_id']} : AP par vidéo {r['ap_par_chaine']}, rappel val "
                    f"{r['val_recall']}, AP {r['ap']}, AUC {r['auc']}, "
                    f"test {r['test']['statut']}" for r in choice["classement"])
        if choice["production_conservee"] else
        f"`{choice['production']['experiment_id']}` sur `{choice['split_id']}` ("
        + ("le split le plus récent" if choice["split_id"] == choice["dernier_split"] else
           f"le split le plus récent avec un test réussi ; aucun sur `{choice['dernier_split']}`")
        + f"), seuil {choice['production']['threshold']} : "
        + (f"meilleur rappel val parmi les AP par vidéo à {AP_TIE} près de la meilleure, chez les "
           "modèles qui ont réussi leur test final"
           + (f" (test : {choice['production']['test']['motif']})."
              if choice["production"]["test"].get("motif") else ".")
           if choice["verifie_sur_test"] else
           "**NON VÉRIFIÉ sur test** : aucun modèle de ce split n'a réussi son test final, c'est le "
           f"meilleur rappel val parmi les AP par vidéo à {AP_TIE} près de la meilleure, chez les modèles "
           + ("non testés." if choice["production"]["test"]["statut"] == "non testé"
              else "testés, tous en échec."))
        + " Classement :\n\n"
        + "\n".join(f"- {r['experiment_id']} : AP par vidéo {r['ap_par_chaine']}, rappel val "
                    f"{r['val_recall']}, AP {r['ap']}, AUC {r['auc']}, "
                    f"test {r['test']['statut']}" for r in choice["classement"]))
    session.finish(report=report)
    (session.run_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"\n--- coût de la session : {session.spent:.2f} $ — journaux : {session.run_dir}")
    return session

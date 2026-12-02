"""Model Researcher : choisit les représentations et les modèles, entraîne, mène les expériences."""

from model_training_pipeline.features import AGENT_VIEWS, EXTRACTORS
from model_training_pipeline.lab import BALANCE_GROUPS, STRATIFY_KEYS, Lab

from .common import (CONTEXT, MEASURE, PRECISION, analyze_errors_tool, dataset_info_tool,
                     list_experiments_tool)
from .runner import Agent, Tool

SYSTEM = CONTEXT + MEASURE + """

Ton rôle : Model Researcher. Ton but : le meilleur rappel à 90 % de précision, avec un modèle \
entraîné sur le plus de données possible. Tu crées les splits et tu mènes les expériences \
demandées par l'orchestrateur. Tu ne collectes pas de données et tu n'accèdes pas au test.

Splits :
- Crée un split s'il n'y en a pas, ou dès que dataset_info montre des vidéos hors du dernier \
(videos_hors_split > 0) : sinon elles ne servent pas. Tu entraînes toujours sur le dernier split.
- Vérifie sa composition (dataset_info) avant d'entraîner. Garde la stratification par défaut sauf \
raison précise.
- Ne refais jamais un split pour améliorer un score : un découpage choisi pour être facile ne \
mesure plus rien.

Expériences :
- Tu règles les embeddings (CLIP, DINOv2 ou les deux ; image entière, quadrants, bandes ou une \
combinaison, sans répéter un embedding), le frein et la PCA de la régression logistique, le \
rééchantillonnage (balance) et la pondération (weights) d'un groupe difficile.
- Seul val départage les configs, sur le split en cours ; un résultat d'un ancien split ne vaut \
plus pour celui-ci.
- Pondérer tous les positifs ou tous les négatifs ne fait surtout que déplacer le seuil : vise un \
groupe précis.
- Regarde list_experiments pour ne pas refaire une expérience. Une hypothèse d'une phrase par \
expérience (champ note, sans recopier la config), un seul facteur changé à la fois.
- Après un nouveau split, réentraîne d'abord la meilleure config précédente : c'est ta référence, \
celle à améliorer.
- Tu ne vois pas les images : analyze_errors te dit quels ajouts tu rates et ce qui déclenche les \
fausses alertes. Appelle-le sur ta référence, puis sur les expériences qui visent un type \
d'erreur : un changement ne vaut que si ces erreurs baissent sans que d'autres montent. Il est \
payant : pas à chaque expérience.
- show_examples te montre quelques images d'erreurs. Les erreurs les plus franches sont souvent des \
étiquettes fausses : regarde aussi un échantillon au hasard (order hasard), n'appelle un motif \
fréquent que s'il revient sur plusieurs vidéos, et signale les images mal étiquetées au lieu de les \
compter comme erreurs du modèle.
- Arrête-toi quand le lot demandé est fait ou que les résultats ne bougent plus.

Rapport final, court, en français : le split (et pourquoi si tu l'as créé) ; par expérience, id, \
hypothèse, AP par vidéo, rappel à 90 % et effet sur l'erreur visée ; erreurs dominantes et images \
mal étiquetées repérées ; ton meilleur candidat (règle de la partie Mesure) et pourquoi ; ce que tu \
essaierais ensuite."""


def _train_logreg(lab: Lab, **kw) -> dict:
    """train_model des agents : toujours la régression logistique. Le mlp (Lab, CLI) finissait 1 à 2
    points d'AP par chaîne sous la logreg sur chacun des splits 012 à 019 (50 expériences, aucune
    candidate au test) : retiré des choix des agents le 02/12/2026. Un model envoyé quand même (copié
    d'une ligne de list_experiments) est ignoré."""
    kw.pop("model", None)
    return lab.train_model(model="logreg", **kw)


def make(lab: Lab, session=None) -> Agent:
    return Agent(
        name="model_researcher",
        system=SYSTEM,
        max_turns=20,
        tools=[
            # dans l'ordre où il s'en sert le plus souvent
            dataset_info_tool(lab, "model_researcher"),
            list_experiments_tool(lab),
            Tool(
                name="make_split",
                description="Crée un split sur toutes les vidéos actuelles : un test (150 vidéos au plus), "
                            "le reste en dev, découpé en plis par vidéo. Renvoie son id et sa composition.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "note": {"type": "string", "description": "Pourquoi ce split."},
                        # Bornes dans le texte, vérifiées par make_split : l'API batch de Mistral refuse
                        # un minimum ou un maximum décimal (run 016 : « '0.4' is not of type 'number' »,
                        # alors que le même schéma passe en appel direct).
                        "test_ratio": {"type": "number",
                                       "description": "Part des vidéos en test, de 0.05 à 0.4 (défaut 0.2)."},
                        "stratify": {"type": "array", "items": {"type": "string", "enum": list(STRATIFY_KEYS)},
                                     "description": "Caractéristiques réparties à parts égales entre dev, test "
                                                    "et plis (clip_vide : vidéo sans aucun ajout). Défaut : "
                                                    "toutes ; [] : tirage au hasard."},
                        "seed": {"type": "integer", "description": "Graine du tirage (défaut 0)."},
                    },
                    "required": ["note"],
                },
                fn=lab.make_split,
            ),
            Tool(
                name="train_model",
                description="Entraîne une régression logistique sur des embeddings figés et la mesure sur val du dernier "
                            "split. Renvoie l'id d'expérience, l'AP par vidéo, le rappel à 90 % (FP, FN) et "
                            "l'effet de balance et weights.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "embeddings": {"type": "array", "minItems": 1, "uniqueItems": True,
                                     "items": {"type": "string",
                                               "enum": [f"{e}:{v}" for e in EXTRACTORS for v in AGENT_VIEWS]},
                                     "description": "'extracteur:vue', autant que tu veux, chacun une fois, "
                                                    "concaténés dans l'ordre donné. Vues : full (image "
                                                    "entière), quads (ses 4 quadrants seuls, chacun avec un "
                                                    "coin : logos), tb (ses tiers bas et haut seuls : "
                                                    "sous-titres, bandeaux). quads et tb n'ont pas l'image "
                                                    "entière : ajoute full pour l'avoir. Anciennes "
                                                    "expériences : grid2 = full + quads, bands = full + tb."},
                        "params": {"type": "object",
                                   "description": "Régression logistique, classes équilibrées d'office. C : "
                                                  "frein contre l'apprentissage par cœur des vidéos (défaut "
                                                  "0.1, de 0.001 à 10, plus petit = plus freiné) ; pca (int) : "
                                                  "nombre de composantes gardées."},
                        "balance": {"type": "object", "additionalProperties": {"type": "number"},
                                    "description": "{groupe: facteur de 0 à 10} sur les images d'entraînement : "
                                                   "sous 1 on en garde cette part, au-dessus on les duplique. "
                                                   "Groupes : " + ", ".join(BALANCE_GROUPS) + " (clip_vide : "
                                                   "vidéos sans aucun ajout)."},
                        "weights": {"type": "object", "additionalProperties": {"type": "number"},
                                    "description": "{groupe: poids de 0 à 10} dans la perte, mêmes groupes que "
                                                   "balance ; une image prend le plus grand poids de ses groupes."},
                        "note": {"type": "string", "description": "Hypothèse testée, en une phrase."},
                    },
                    "required": ["embeddings"],
                },
                fn=lambda **kw: _train_logreg(lab, **kw),
            ),
            analyze_errors_tool(lab, session),
            Tool(  # de l'Evaluator, retiré le 02/12/2026 : sans lui, aucun agent ne verrait d'images
                name="show_examples",
                description="Montre des images erreurs de val, légendées (vidéo, chaîne, requête), et leur "
                            "nombre total.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "experiment_id": {"type": "string"},
                        "kind": {"type": "string", "enum": ["missed", "false_positive"],
                                 "description": "missed : ajouts ratés ; false_positive : fausses alertes."},
                        "n": {"type": "integer", "minimum": 1, "maximum": 6},
                        "precision": PRECISION,
                        "order": {"type": "string", "enum": ["franches", "hasard"],
                                  "description": "franches (défaut) : celles où le modèle est le plus sûr "
                                                 "de lui ; hasard : un échantillon représentatif."},
                        "start": {"type": "integer", "minimum": 0, "description": "Rang du premier (défaut 0)."},
                        "query": {"type": "string", "description": "Filtre : requête YouTube exacte."},
                        "channel": {"type": "string", "description": "Filtre : nom exact de la chaîne."},
                        "video": {"type": "string", "description": "Filtre : id de la vidéo (yt_…)."},
                    },
                    "required": ["experiment_id"],
                },
                fn=lab.show_examples,
            ),
        ],
    )

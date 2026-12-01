"""Boucle tool use commune aux quatre agents.

Un `Agent` = un prompt système + une liste d'outils + un modèle. Une `Session` exécute des agents
via LiteLLM (chat completions + function calling au format OpenAI, traduit vers Mistral, OpenAI,
Anthropic ou Google selon le préfixe du modèle) avec un budget partagé et journalise tout
le pipeline dans runs/<NNN>_<horodatage>/ (à la racine du projet) : pipeline.json (réécrit à chaque
étape), plus report.md pour le rapport final.

pipeline.json = {"run": {...paramètres, statut, coût, tokens...}, "agents": {nom: {system,
tools}}, "steps": [...]}, les étapes dans l'ordre chronologique. Chaque étape porte `call` (n°
d'appel d'agent) et `parent` (appel qui l'a délégué), d'où l'arbre orchestrateur → sous-agents.
Types d'étape :
- start : un agent reçoit une tâche ;
- turn : une réponse du modèle (raisonnement, texte, outils demandés, tokens, coût cumulé) ;
- tool : un appel d'outil (paramètres, résultat complet, sortie console, durée, erreur) ;
- user : message ajouté par le code avant le tour suivant (images d'outils, relance de fin) ;
- end : rapport final de l'agent ;
- error : exception inattendue (avec traceback).
Le contexte envoyé au modèle à chaque tour se reconstitue donc exactement : system + tools de
l'agent, puis task, puis les étapes turn/tool/user de cet appel. Les images renvoyées par les
outils sont enregistrées dans images/ et référencées par leur chemin.

Chaque appel d'agent repart d'une conversation vide : l'état durable (dataset, expériences,
production) vit sur disque, pas dans les conversations.
"""

import base64
import io
import json
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from video_source import retry
from video_source.annotators import MODELS
from video_source.atomic import write_atomic
from video_source.config import LAB_DIR

RUNS_DIR = LAB_DIR / "runs"

# Modèles au format LiteLLM « fournisseur/identifiant », épinglés (pas d'alias -latest) pour qu'un
# changement de modèle côté fournisseur ne modifie pas le comportement en silence.
# Mistral Large 4 : meilleur du banc b2 (26/10/2026, labo en validation croisée) en AP et rappel
# cachés, et de loin le plus régulier (trouve et règle CLIP + DINOv2 presque à chaque run) ;
# ~0,40 $ par run contre 0,02 à 0,05 $ pour les suivants, plus lent. GPT-6 Luna, en tête de b1
# avec l'ancien labo, y finit dernier (garde CLIP seul).
# DeepSeek V4 Flash fait jeu égal avec Large 4 sur le banc b3 (AP cachée 0,962 contre 0,961, 3 runs
# chacun) pour deux fois moins cher, mais son service chez Mistral, en préversion, tombait trop
# souvent : 7 délégations sur 13 en 503 sur b3, une perdue au run 006 malgré les relances
# (01/11/2026). À retester quand il sortira de préversion.
DEFAULT_MODEL = "mistral/mistral-large-4-0"
ALIVE_S = 60  # entre deux signaux de vie du run (runs/<id>/alive)
# Attentes avant chaque relance d'un appel en erreur passagère (Session._call).
# $/million de tokens : tarifs relevés à la main (table des modèles du banc des annotateurs,
# octobre 2026), prioritaires sur ceux de LiteLLM, parfois en retard. cached_input : tokens
# d'entrée servis depuis le cache, quand l'API les signale et que le fournisseur publie un prix.
PRICES = {f"{provider}/{model}": p for model, _, _, p, provider in MODELS}
# Effort de raisonnement des modèles qui ne prennent pas celui de l'agent (None : aucun).
REASONING_BY_MODEL = {"mistral/mistral-large-2512": None,  # Mistral Large 3 : pas de raisonnement
                      "mistral/mistral-large-4-0": None}  # Large 4 : son raisonnement par défaut


def _next_run_number() -> int:
    """Numéro du prochain run : 1 + le plus grand préfixe NNN_ des dossiers de runs/."""
    nums = [int(p.name.split("_")[0]) for p in RUNS_DIR.glob("[0-9][0-9][0-9]_*") if p.is_dir()]
    return max(nums, default=0) + 1


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]  # renvoie str, liste de blocs (texte/images) ou objet JSON-sérialisable

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.input_schema}}

    def call(self, tool_input: dict) -> str | list:
        result = self.fn(**tool_input)
        if isinstance(result, str) or (isinstance(result, list) and result and isinstance(result[0], dict)
                                       and result[0].get("type") in ("text", "image")):
            return result
        return json.dumps(for_agents(result), ensure_ascii=False)


# Une seule vidéo par chaîne YouTube (collecte) : les agents parlent de vidéos. Les fichiers gardent
# les noms du Lab (ap_par_chaine dans metrics.json…), seule la réponse des outils est traduite.
AGENT_KEYS = {"ap_par_chaine": "ap_par_video", "chaines_par_tirage": "videos_par_tirage",
              "chaines": "videos"}
# Comptes de chaînes égaux aux comptes de vidéos voisins : n'apprennent rien à l'agent.
AGENT_DROP = {"chaines_distinctes", "moyenne_videos_par_chaine", "chaines_dev", "chaines_test"}


def for_agents(obj: Any) -> Any:
    """Réponse d'outil telle que la lit un agent : clés de AGENT_KEYS renommées (sauf si le nouveau
    nom existe déjà à côté), clés de AGENT_DROP retirées, à toute profondeur."""
    if isinstance(obj, list):
        return [for_agents(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k in AGENT_DROP:
            continue
        new = AGENT_KEYS.get(k, k)
        out[new if new == k or new not in obj else k] = for_agents(v)
    return out


@dataclass
class Agent:
    name: str
    system: str
    tools: list[Tool] = field(default_factory=list)
    max_turns: int = 25
    model: str = DEFAULT_MODEL  # Mistral Small 4 inventait des actions et des sorties de commandes (22/10/2026)
    reasoning: str = "high"  # reasoning_effort, traduit par LiteLLM pour chaque fournisseur


class _Capture(io.TextIOBase):
    """Recopie les print() d'un outil dans la console et les garde pour pipeline.json.

    Écrit directement dans la vraie console : un outil imbriqué (délégation) ne recopie donc pas
    la sortie de ses sous-outils, qui ont leur propre capture.
    """

    def __init__(self):
        self.buf = io.StringIO()

    def write(self, s: str) -> int:
        self.buf.write(s)
        _console(s)
        return len(s)


def _console(s: str) -> None:
    out = sys.__stdout__
    if out is None:
        return
    enc = out.encoding or "utf-8"  # la console Windows (cp1252) ne sait pas tout afficher
    out.write(s.encode(enc, "replace").decode(enc))
    out.flush()


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def price(model: str) -> dict:
    """Tarif d'un modèle en $/million de tokens : PRICES, sinon la table de LiteLLM. Sans tarif, le
    budget ne peut pas être tenu : erreur avant tout appel."""
    if model in PRICES:
        return PRICES[model]
    import litellm
    info = litellm.model_cost.get(model) or litellm.model_cost.get(model.split("/", 1)[-1]) or {}
    if not (info.get("input_cost_per_token") and info.get("output_cost_per_token")):
        raise ValueError(f"tarif inconnu pour {model} : l'ajouter à PRICES (agents/runner.py)")
    out = {"input": info["input_cost_per_token"] * 1e6, "output": info["output_cost_per_token"] * 1e6}
    if info.get("cache_read_input_token_cost"):
        out["cached_input"] = info["cache_read_input_token_cost"] * 1e6
    return out


def _supports_reasoning(model: str) -> bool:
    import litellm
    try:
        return bool(litellm.supports_reasoning(model=model))
    except Exception:
        return False


class Session:
    def __init__(self, budget_usd: float, completion=None, run_dir: Path | None = None, verbose: bool = True,
                 params: dict | None = None, report_reserve_usd: float | None = None, model: str | None = None,
                 batch_agents: bool = False):
        if completion is None:
            import litellm
            litellm.suppress_debug_info = True
            completion = litellm.completion  # clés lues dans l'environnement (.env : MISTRAL_API_KEY…)
            if batch_agents:
                from .batch_agents import completion as in_batch
                completion = in_batch(completion)
        self.completion = completion
        self.batch_agents = batch_agents
        self.model = model  # même modèle pour tous les agents ; None : celui de chaque agent
        if model:
            price(model)
        self.budget_usd = budget_usd
        # Part du budget réservée à l'orchestrateur pour conclure : les sous-agents s'arrêtent avant,
        # et l'orchestrateur ne peut plus déléguer une fois la réserve entamée (run 004 : coupé
        # sans rapport final).
        self.reserve_usd = (report_reserve_usd if report_reserve_usd is not None
                            else min(max(0.05, 0.15 * budget_usd), 0.5 * budget_usd))
        self.spent = 0.0
        self.calls = 0
        self.verbose = verbose
        self.run_dir = run_dir or RUNS_DIR / f"{_next_run_number():03d}_{time.strftime('%Y%m%d-%H%M%S')}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._alive, daemon=True).start()
        self._stack: list[int] = []  # appels d'agent en cours (le dernier est le plus profond)
        self._models: list[str] = []  # leurs modèles, dans le même ordre
        self.trace = {
            "run": {"status": "running", "started": _now(), "ended": None,
                    "budget_usd": budget_usd, "reserve_rapport_usd": round(self.reserve_usd, 4),
                    **(params or {}), "cost_usd": 0.0,
                    "tokens": {"input": 0, "cached_input": 0, "output": 0},
                    "agent_calls": 0, "report": None, "error": None},
            "agents": {},  # nom -> {system, tools} : ce que chaque agent reçoit en plus de ses messages
            "steps": [],
        }
        self._save()

    @property
    def reserve_reached(self) -> bool:
        """Le budget hors réserve est consommé : plus de délégation, place au rapport final."""
        return self.spent >= self.budget_usd - self.reserve_usd

    def _cost(self, model: str, tokens: dict) -> float:
        if self.batch_agents and model.startswith("mistral/"):
            from .batch_agents import DISCOUNT
            # Facture du cache en batch non vérifiée : pire cas, sans tarif cache (batch_agents.py).
            p = price(model)
            return (tokens["input"] * p["input"] + tokens["output"] * p["output"]) * DISCOUNT / 1e6
        p = price(model)
        cached = tokens["cached_input"] if "cached_input" in p else 0
        return ((tokens["input"] - cached) * p["input"] + cached * p.get("cached_input", 0)
                + tokens["output"] * p["output"]) / 1e6

    def _alive(self) -> None:
        """Signal de vie, tant que le processus tourne : le journal ne bouge pas pendant un outil long
        (téléchargements, attente d'un batch, run 015 : affiché interrompu alors qu'il téléchargeait)."""
        while True:
            (self.run_dir / "alive").touch()
            time.sleep(ALIVE_S)

    def _say(self, msg: str) -> None:
        if self.verbose:
            _console(msg + "\n")

    def _save(self) -> None:
        run = self.trace["run"]
        run["cost_usd"] = round(self.spent, 4)
        run["agent_calls"] = self.calls
        write_atomic(self.run_dir / "pipeline.json", json.dumps(self.trace, ensure_ascii=False, indent=2, default=str))

    def _step(self, call: int, agent: str, type_: str, **data) -> None:
        parent = self._stack[-2] if len(self._stack) > 1 else None
        self.trace["steps"].append({"n": len(self.trace["steps"]) + 1, "time": _now(), "call": call,
                                    "parent": parent, "agent": agent, "type": type_, **data})
        self._save()

    def _save_image(self, call: int, turn: int, k: int, source: dict) -> str:
        """Enregistre une image renvoyée par un outil ; renvoie son chemin relatif au dossier du run."""
        ext = {"image/jpeg": "jpg", "image/png": "png"}.get(source["media_type"], "bin")
        rel = f"images/call{call:03d}_turn{turn:02d}_{k:02d}.{ext}"
        (self.run_dir / "images").mkdir(exist_ok=True)
        (self.run_dir / rel).write_bytes(base64.b64decode(source["data"]))
        return rel

    def finish(self, report: str | None = None, error: BaseException | None = None) -> None:
        """Clôt pipeline.json : statut, heure de fin, rapport ou erreur."""
        run = self.trace["run"]
        run["ended"] = _now()
        run["report"] = report
        if error is not None:
            run["status"] = "error"
            run["error"] = f"{type(error).__name__}: {error}"
        else:
            run["status"] = "done"
        self._save()

    def run(self, agent: Agent, task: str) -> str:
        """Exécute `agent` sur `task` jusqu'à sa réponse finale ; renvoie le texte de cette réponse."""
        self.calls += 1
        call = self.calls
        self._stack.append(call)
        step = lambda type_, **data: self._step(call, agent.name, type_, **data)
        t_agent = time.perf_counter()

        model = self.model or agent.model
        price(model)  # tarif inconnu : erreur avant le premier appel
        self._models.append(model)  # pour look : le modèle de l'agent en cours
        effort = REASONING_BY_MODEL.get(model, agent.reasoning)
        reasoning = {"reasoning_effort": effort} if effort else {}
        if effort and not _supports_reasoning(model):
            # Table de capacités de LiteLLM en retard (zai-glm-5-3-flash y figure sans raisonnement :
            # appel refusé) : effort transmis tel quel, c'est l'API du fournisseur qui juge. Pas pour
            # les autres : LiteLLM le traduit (Anthropic refuse le champ brut reasoning_effort).
            reasoning["allowed_openai_params"] = ["reasoning_effort"]
        tool_schemas = [t.schema() for t in agent.tools]
        # Prompt système et schémas d'outils : fixes pendant un run, enregistrés une fois par agent.
        self.trace["agents"].setdefault(agent.name, {"system": agent.system, "tools": tool_schemas})
        step("start", task=task, max_turns=agent.max_turns, model=model, reasoning=effort)
        self._say(f"\n=== {agent.name} ===\n{task}")
        tools = {t.name: t for t in agent.tools}
        n_images = 0
        messages = [{"role": "system", "content": agent.system}, {"role": "user", "content": task}]
        sent = 0  # messages déjà journalisés avec une requête (chaque tour n'enregistre que les nouveaux)
        image_files: dict[str, str] = {}  # image envoyée (data URL) -> son fichier dans le run
        final = ""
        used: list[tuple[str, str | None]] = []  # (outil, erreur ou None) pour la vérification
        # Les sous-agents s'arrêtent à budget - réserve ; l'orchestrateur peut aller jusqu'au budget.
        limit = self.budget_usd if len(self._stack) == 1 else self.budget_usd - self.reserve_usd

        last_cost = 0.0  # coût du dernier appel : estimation du prochain

        def complete(turn: int, tool_choice: str):
            nonlocal last_cost, sent
            t0 = time.perf_counter()
            params = {"model": model, "max_tokens": 16000, "tool_choice": tool_choice, **reasoning}
            # Requête brute, pour interface/run_chat : les paramètres et les messages ajoutés depuis le
            # tour précédent (la requête entière se recompose en les mettant bout à bout, avec les
            # schémas d'outils enregistrés une fois par agent) ; images remplacées par leur fichier.
            request = {"params": params, "new_messages": _freeze(messages[sent:], image_files)}
            sent = len(messages)
            response = self._call(messages=messages, tools=tool_schemas, **params)
            choice = response.choices[0]
            msg = choice.message
            tokens = _tokens(response.usage)
            cost = self._cost(model, tokens)
            self.spent += cost
            last_cost = cost
            for k, v in tokens.items():
                self.trace["run"]["tokens"][k] += v
            # Message complet, raisonnement compris : LiteLLM le rejoue si le fournisseur l'exige
            # (blocs signés d'Anthropic) et le retire sinon (Mistral refuse ces champs en entrée).
            # provider_specific_fields : annotation interne de LiteLLM, que Mistral refuse aussi.
            replay = msg.model_dump(exclude_none=True)
            replay.pop("provider_specific_fields", None)
            messages.append(replay)
            sent += 1  # la réponse est dans raw_response : pas besoin de la rejournaliser
            thinking, texts = _split(msg)
            calls = msg.tool_calls or []
            for t in texts:
                self._say(f"[{agent.name}] {t}")
            step("turn", turn=turn, stop=choice.finish_reason, thinking=thinking, text=texts,
                 tool_calls=[{"name": c.function.name, "input": c.function.arguments} for c in calls],
                 tokens=tokens, turn_cost_usd=round(cost, 5), cost_usd=round(self.spent, 4),
                 duration_s=round(time.perf_counter() - t0, 2), request=request,
                 raw_response=_freeze(_dump(response), image_files))
            final = "\n\n".join(texts)
            if choice.finish_reason == "length":
                final += "\n\n[réponse tronquée : limite de tokens atteinte]"
            return calls, final

        def add_user(content: list[dict], logged: list[str]) -> None:
            """Message ajouté par le code : fusionné au précédent s'il vient déjà de l'utilisateur
            (pas deux messages user d'affilée), et journalisé car il fait partie du contexte."""
            last = messages[-1]
            if isinstance(last, dict) and last.get("role") == "user" and isinstance(last["content"], list):
                last["content"] += content
            else:
                messages.append({"role": "user", "content": content})
            step("user", content=logged)

        def last_report(turn: int, reason: str) -> str:
            """Dernier tour sans outils : l'agent rédige son rapport au lieu d'être coupé net."""
            text = (f"[{reason} Tu ne peux plus appeler d'outil. Rédige maintenant ton rapport final, "
                    "uniquement à partir de ce que tes outils ont renvoyé, en signalant ce qui reste à faire.]")
            add_user([{"type": "text", "text": text}], [text])
            _, final = complete(turn, "none")
            return final or f"Agent arrêté ({reason}) sans rapport."

        stop = "rapport"  # pourquoi l'agent s'arrête : de lui-même, budget ou tours (résumé des runs)
        try:
            for turn in range(1, agent.max_turns + 1):
                calls, final = complete(turn, "auto")
                if not calls:
                    break

                images, logged = [], []  # l'API n'accepte les images que dans un message user
                for c in calls:
                    name, args = c.function.name, c.function.arguments
                    self._say(f"[{agent.name} → {name}] {str(args)[:200]}")
                    t0 = time.perf_counter()
                    capture = _Capture()
                    saved_stdout, sys.stdout = sys.stdout, capture
                    tb = None
                    try:
                        if name not in tools:
                            raise ValueError(f"outil inconnu : {name}")
                        tool_input = json.loads(args) if isinstance(args, str) else args
                        content = tools[name].call(tool_input or {})
                    except Exception as e:
                        content = f"Erreur : {type(e).__name__}: {e}"
                        tb = traceback.format_exc()
                    finally:
                        sys.stdout = saved_stdout
                    paths = []
                    if isinstance(content, list):
                        # Un texte suivi d'une image est sa légende : il part avec elle dans le message
                        # user, pour que le modèle n'ait pas à les apparier en comptant.
                        captions = {k for k, b in enumerate(content[:-1])
                                    if b["type"] == "text" and content[k + 1]["type"] == "image"}
                        for k, b in enumerate(content):
                            if b["type"] == "image":
                                n_images += 1
                                paths.append(self._save_image(call, turn, n_images, b["source"]))
                                url = f"data:{b['source']['media_type']};base64,{b['source']['data']}"
                                image_files[url] = paths[-1]
                                images.append({"type": "image_url", "image_url": {"url": url}})
                                logged.append(f"<image {paths[-1]}>")
                            elif k in captions:
                                images.append({"type": "text", "text": b["text"]})
                                logged.append(b["text"])
                        text = "\n".join(b["text"] for k, b in enumerate(content)
                                         if b["type"] == "text" and k not in captions)
                        if paths:
                            text = (text + "\n" if text else "") + \
                                f"[{len(paths)} image(s), chacune précédée de sa légende, dans le message suivant]"
                    else:
                        text = content
                    messages.append({"role": "tool", "name": name, "content": text, "tool_call_id": c.id})
                    result = _loggable(content, paths)
                    used.append((name, _failure(content, result, tb)))
                    step("tool", tool=name, input=args, result=result, error=tb is not None,
                         traceback=tb, stdout=capture.buf.getvalue() or None,
                         duration_s=round(time.perf_counter() - t0, 2))

                if images:
                    add_user(images, logged)
                # Un tour de plus dépasserait la limite (estimé au coût du dernier) : on conclut.
                if self.spent + last_cost >= limit:
                    stop = "budget"
                    final = last_report(turn + 1, f"Budget atteint ({self.spent:.2f}/{limit:.2f} $).")
                    break
                remaining = agent.max_turns - turn
                if remaining == 0:
                    stop = "tours"
                    final = last_report(turn + 1, "Nombre maximal de tours atteint.")
                    break
                if remaining <= 2 or self.spent >= 0.8 * limit:
                    note = (f"[{remaining} tours restants, {self.spent:.2f}/{limit:.2f} $ dépensés sur ta "
                            "part du budget. Termine maintenant et rends ton rapport.]")
                    add_user([{"type": "text", "text": note}], [note])
            if len(self._stack) > 1:  # sous-agent : son rapport repart vers l'orchestrateur
                final += "\n\n" + _verification(agent.name, used)
        except BaseException as e:
            step("error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            raise
        else:
            step("end", final=final, arret=stop, tools_called=len(used), cost_usd=round(self.spent, 4),
                 duration_s=round(time.perf_counter() - t_agent, 2))
        finally:
            self._stack.pop()
            self._models.pop()
        return final

    def _call(self, **kwargs):
        """Appel au modèle, relancé toutes les minutes sans limite après une erreur passagère du
        fournisseur (retry.forever) : DeepSeek V4 Flash, en préversion chez Mistral, a refusé 7
        délégations sur 13 en 503 sur le banc b3. Les autres erreurs remontent."""
        return retry.forever(lambda: self.completion(**kwargs), kwargs.get("model", "agent"), say=self._say)

    def add_cost(self, usd: float) -> None:
        """Dépense faite hors des appels de modèle de la session (descriptions d'images en batch)."""
        self.spent += usd
        self._save()

    def look(self, content: list[dict]) -> tuple[str, float]:
        """Un appel de vision hors boucle d'agent, sans outils (analyze_errors avec
        analyse_visuelle) : blocs texte et image des outils, envoyés au modèle de l'agent en cours.
        Coût compté dans le budget de session ; renvoie le texte de la réponse et son coût."""
        model = self._models[-1] if self._models else (self.model or DEFAULT_MODEL)
        parts = [{"type": "image_url", "image_url": {
                     "url": f"data:{b['source']['media_type']};base64,{b['source']['data']}"}}
                 if b["type"] == "image" else {"type": "text", "text": b["text"]} for b in content]
        # Raisonnement par défaut du modèle, qui compte dans max_tokens : à 16 000, Large 4 les
        # épuisait à compter les erreurs sans écrire le rapport (run 004), d'où 32 000.
        response = self._call(model=model, max_tokens=32000, messages=[{"role": "user", "content": parts}])
        tokens = _tokens(response.usage)
        cost = self._cost(model, tokens)
        self.spent += cost
        for k, v in tokens.items():
            self.trace["run"]["tokens"][k] += v
        self._save()
        text = "\n\n".join(_split(response.choices[0].message)[1])
        if response.choices[0].finish_reason == "length":
            text += "\n\n[réponse tronquée : limite de tokens atteinte]"
        return text, cost


def _failure(content, result, tb) -> str | None:
    """Message d'erreur si l'appel d'outil a échoué (exception ou {"error": ...} renvoyé), sinon None."""
    if tb is not None:
        return content
    if isinstance(result, dict) and result.get("error"):
        return str(result["error"])
    return None


def _verification(agent: str, used: list[tuple[str, str | None]]) -> str:
    """Bilan factuel des outils appelés, ajouté par le code au rapport d'un sous-agent."""
    head = "--- Vérification automatique (produite par le code, pas par l'agent) ---\n"
    if not used:
        return (head + f"{agent} n'a appelé AUCUN outil : ce rapport ne s'appuie sur aucune donnée, et "
                "aucune action qu'il décrit n'a eu lieu.")
    lines = []
    for name in dict.fromkeys(n for n, _ in used):
        errors = [e for n, e in used if n == name and e is not None]
        ok = sum(1 for n, e in used if n == name and e is None)
        line = f"- {name} : {ok} réussi(s), {len(errors)} échec(s)"
        if errors:
            line += f" ; dernière erreur : {errors[-1][:200]}"
        lines.append(line)
    return head + f"Outils réellement appelés par {agent} :\n" + "\n".join(lines)


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _tokens(usage) -> dict:
    details = _get(usage, "prompt_tokens_details") or {}  # absent des réponses sans cache
    return {"input": _get(usage, "prompt_tokens") or 0,
            "cached_input": _get(details, "cached_tokens") or 0,
            "output": _get(usage, "completion_tokens") or 0}


def _dump(obj) -> Any:
    """Objet du SDK (réponse LiteLLM) en dict JSON."""
    for attr in ("model_dump", "dict"):
        if hasattr(obj, attr):
            try:
                return getattr(obj, attr)()
            except Exception:
                pass
    return obj


def _freeze(value, image_files: dict[str, str]) -> Any:
    """Copie JSON (figée : les messages changent ensuite), images en base64 remplacées par
    « <image fichier> » pour ne pas alourdir le journal."""
    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, str) and v.startswith("data:image/"):
            return f"<image {image_files.get(v, 'non enregistrée')}>"
        return v
    return walk(json.loads(json.dumps(value, default=str)))


def _split(msg) -> tuple[list[str], list[str]]:
    """Raisonnement et texte d'une réponse LiteLLM (reasoning_content, quel que soit le fournisseur)."""
    thinking, content = _get(msg, "reasoning_content"), _get(msg, "content")
    return ([thinking] if thinking and thinking.strip() else []), ([content] if content and content.strip() else [])


def _loggable(content, image_paths: list[str]) -> Any:
    """Résultat d'outil tel qu'enregistré : complet, images remplacées par leur fichier, JSON décodé."""
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return content
    paths = iter(image_paths)
    return [c["text"] if c["type"] == "text" else f"<image {next(paths)}>" for c in content]

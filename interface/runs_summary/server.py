"""Résumé des runs : une ligne par run de runs/ (état, coût, durée, expériences, tests finaux, modèle
mis en production), et le détail court d'un run (étapes par agent avec leur durée et leur coût,
expériences entraînées). Complète les conversations des runs (interface/run_chat), qui relisent un
run message par message. Les journaux sont relus à chaque requête : un run en cours se suit en
direct. Aucun appel payant : le coût Modal d'un run vient du rapport de facturation de Modal (gratuit).

    .venv/Scripts/python.exe interface/runs_summary/server.py [--port 8830]
"""

import argparse
import json
import re
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

from interface import dev_reload  # noqa: E402

# Jetons Modal du rapport de facturation (MODAL_TOKEN_ID / MODAL_TOKEN_SECRET) : sur le VPS, ils ne
# sont que dans .env (pas de ~/.modal.toml), et sans eux le coût Modal des runs restait vide.
load_dotenv(ROOT / ".env")

RUNS = ROOT / "runs"
PROD = ROOT / "model_results" / "production.json"
PAGE = HERE / "index.html"
# Comme run_chat : un run « running » dont le journal n'a pas bougé depuis ce délai a été arrêté
# sans être clôturé, il est affiché « interrompu ».
STALE_S = 15 * 60
OLD_SIGNS = (ROOT / "data" / "batches.json", ROOT / "data" / "videos_samples")
_PROD_RE = re.compile(r"`(exp_\d+)` sur `(split_\d+)`")
# Coût Modal d'un run : les applications du projet (embed_modal.APP, train_modal.APP) dans le rapport
# de facturation de l'espace Modal. Une heure publiée peut encore bouger un peu : relue toutes les
# MODAL_REFRESH tant qu'elle n'a pas MODAL_SETTLED d'ancienneté, puis gardée.
MODAL_APPS = ("agent-embeddings", "agent-training")
HOUR = timedelta(hours=1)
MODAL_REFRESH = timedelta(minutes=5)
MODAL_SETTLED = timedelta(hours=6)
_modal = {"lock": threading.Lock(), "hours": {}, "seen": {}, "retry_at": 0.0}


def _stale(path: Path) -> bool:
    """Aucun signe de vie depuis STALE_S : journal immobile et fichier alive (Session._alive) pas touché.
    Les runs d'avant ce fichier : batches.json et l'arrivée des vidéos, pour le dernier run seulement."""
    alive = path.parent / "alive"
    seen = [path, alive] if alive.exists() else [path]
    if path.parent.name == max(p.parent.name for p in RUNS.glob("*/pipeline.json")):
        seen += [f for f in OLD_SIGNS if f.exists()]
    return time.time() - max(f.stat().st_mtime for f in seen) > STALE_S


def _seconds(a: str | None, b: str | None) -> float | None:
    if not a or not b:
        return None
    return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds()


def _production(run_dir: Path) -> dict | None:
    """Modèle mis en production en fin de run, lu dans la section du rapport écrite par le code."""
    report = run_dir / "report.md"
    if not report.exists():
        return None
    text = report.read_text(encoding="utf-8")
    part = text.split("## Modèle de production", 1)
    m = _PROD_RE.search(part[1]) if len(part) == 2 else None
    if not m:
        return None
    head = part[1][:400]
    kind = "conservé" if "conservé" in head else "non vérifié" if "NON VÉRIFIÉ" in head else "vérifié"
    return {"experiment_id": m[1], "split_id": m[2], "statut": kind}


def _fin(r: dict, steps: list, status: str, finals: list, annotation: float) -> dict | None:
    """Pourquoi le run s'est arrêté, déduit du journal plutôt que du rapport de l'orchestrateur :
    {raison, cls (couleur du verdict), limites (autres budgets à bout)}. None tant qu'il tourne."""
    if status == "running":
        return None
    errors = [str(s["result"]["error"]) for s in steps if s["type"] == "tool"
              and isinstance(s.get("result"), dict) and "error" in s["result"]]
    orch_end = next((s for s in reversed(steps) if s["type"] == "end" and s.get("parent") is None), None)
    # Arrêt forcé de l'orchestrateur : noté dans l'étape end depuis le 08/11, avant dans le
    # message ajouté par le code (runner.last_report).
    forced = (orch_end or {}).get("arret")
    if forced is None:
        notes = " ".join(" ".join(s.get("content") or []) for s in steps
                         if s["type"] == "user" and s.get("parent") is None and s.get("agent") == "orchestrator")
        forced = "budget" if "[Budget atteint" in notes else "tours" if "[Nombre maximal de tours" in notes else None
    tests_budget = r.get("final_tests")
    tests_out = (tests_budget is not None and len(finals) >= tests_budget) or \
        any(e.startswith("plus de final_test") for e in errors)
    ann_budget = r.get("annotation_usd")
    collecte = r.get("data_budget") != 0 and bool(ann_budget)
    limites = []
    if tests_out:
        limites.append("tests finaux épuisés")
    if collecte and (any("budget d'annotation épuisé" in e for e in errors) or annotation >= ann_budget * 0.95):
        limites.append("budget d'annotation épuisé")
    if forced == "budget" or any(e.startswith("budget de délégation épuisé") for e in errors):
        limites.append("budget des agents épuisé")
    if not collecte:
        limites.append("sans collecte")
    reussi = any(t["statut"] == "réussi" for t in finals)

    if status == "interrompu":
        fin = ("processus arrêté : plus de signe de vie, run jamais clôturé", "warn")
    elif r.get("error") or status == "error":
        fin = (f"plantage : {r.get('error') or 'erreur'}", "ko")
    elif forced == "tours":
        fin = ("nombre maximal de tours de l'orchestrateur atteint", "warn")
    elif "budget des agents épuisé" in limites:
        fin = ("budget des agents épuisé", "warn")
    elif reussi:
        fin = ("test final réussi", "ok")
    elif tests_out:
        fin = ("tests finaux épuisés, aucun réussi" if finals else "aucun test final autorisé", "ko")
    elif any(e.startswith("test déjà échoué") for e in errors):
        fin = ("nouveau test bloqué : collecte nécessaire avant de retester", "warn")
    elif any(e.startswith("aucun candidat à tester") for e in errors):
        fin = ("plus aucun candidat à tester", "warn")
    else:
        fin = ("arrêt décidé par l'orchestrateur", "dim")
    return {"raison": fin[0], "cls": fin[1], "limites": [x for x in limites if x not in fin[0]]}


def summarize(run_dir: Path) -> dict:
    path = run_dir / "pipeline.json"
    log = json.loads(path.read_text(encoding="utf-8"))
    r, steps = log.get("run", {}), log.get("steps", [])
    status = r.get("status")
    if status == "running" and _stale(path):
        status = "interrompu"
    last = steps[-1]["time"] if steps else r.get("started")
    now = datetime.now().isoformat(timespec="seconds")
    ended = r.get("ended") or (now if status == "running" else last)

    # Étapes : un appel d'agent par « start » ; le coût des « end » est cumulé sur la session.
    calls, open_calls = {}, {}
    for s in steps:
        if s["type"] == "start":
            calls[s["call"]] = {"call": s["call"], "agent": s["agent"], "parent": s.get("parent"),
                                "start": s["time"], "end": None, "task": (s.get("task") or "")[:160],
                                "tools": 0, "cost_cum": None}
            open_calls[s["call"]] = calls[s["call"]]
        elif s["type"] == "tool" and s.get("call") in calls:
            calls[s["call"]]["tools"] += 1
        elif s["type"] == "end" and s.get("call") in calls:
            c = calls[s["call"]]
            c["end"], c["cost_cum"] = s["time"], s.get("cost_usd")
            open_calls.pop(s["call"], None)
    # Coût d'une étape : par les tours (turn_cost_usd) de cet appel.
    turn_cost: dict[int, float] = {}
    for s in steps:
        if s["type"] == "turn" and s.get("turn_cost_usd") is not None:
            turn_cost[s["call"]] = turn_cost.get(s["call"], 0.0) + s["turn_cost_usd"]
    etapes = []
    for c in calls.values():
        if c["agent"] == "orchestrator":
            continue
        etapes.append({"call": c["call"], "agent": c["agent"], "task": c["task"], "start": c["start"],
                       "duration_s": _seconds(c["start"], c["end"] or ended), "en_cours": c["end"] is None,
                       "cost_usd": round(turn_cost.get(c["call"], 0.0), 4), "tools": c["tools"]})
    orch = next((c for c in calls.values() if c["agent"] == "orchestrator"), None)

    # Expériences, splits, collecte et tests finaux, lus dans les résultats d'outils ; la collecte
    # et les splits aussi par appel d'agent, affichés sous son étape.
    exps, splits, finals = [], [], []
    videos, annotation = 0, 0.0
    per_call: dict = {}
    for s in steps:
        if s["type"] != "tool":
            continue
        res = s.get("result")
        try:
            inp = json.loads(s.get("input") or "{}")
        except (TypeError, ValueError):
            inp = {}
        if s["tool"] == "train_model" and isinstance(res, dict) and "experiment_id" in res:
            v = res.get("val", {})
            # agents.runner.for_agents : ap_par_video dans les runs récents, ap_par_chaine avant
            if "ap_par_video" in v:
                v = {**v, "ap_par_chaine": v["ap_par_video"]}
            exps.append({"id": res["experiment_id"], "embeddings": inp.get("embeddings"), "model": inp.get("model", "logreg"),
                         "params": inp.get("params") or {}, "weights": inp.get("weights") or {},
                         "balance": inp.get("balance") or {}, "ap_par_chaine": v.get("ap_par_chaine", v.get("ap")),
                         "ap_globale": "ap_par_chaine" not in v,  # anciens runs : AP globale seulement
                         "recall": v.get("recall"), "fp": v.get("fp"), "fn": v.get("fn")})
        elif s["tool"] == "make_split" and isinstance(res, dict) and "split_id" in res:
            splits.append(res["split_id"])
            # vidéos du dev et du test, une par chaîne (anciens runs : absentes)
            per_call.setdefault(s.get("call"), {}).setdefault("splits", []).append(
                {"id": res["split_id"], **{part: ((res.get(part) or {}).get("chaines_distinctes")
                                                 or (res.get(part) or {}).get("videos")) for part in ("dev", "test")}})
        elif s["tool"] == "generate_data" and isinstance(res, dict):
            videos += res.get("videos_collectees") or 0
            annotation += res.get("cout_annotation_usd") or 0.0
            c = per_call.setdefault(s.get("call"), {})
            c["videos"] = c.get("videos", 0) + (res.get("videos_collectees") or 0)
            c["annotation_usd"] = round(c.get("annotation_usd", 0.0) + (res.get("cout_annotation_usd") or 0.0), 4)
            # images : extraites des vidéos, envoyées aux annotateurs (sans les quasi identiques),
            # étiquetées (les trois annotateurs d'accord)
            for k, src in (("images_extraites", "total_images_extraites_videos"),
                           ("images_envoyees", "total_images_pour_annotation"),
                           ("images_etiquetees", "total_images_annotees")):
                c[k] = c.get(k, 0) + (res.get(src) or 0)
            c.setdefault("requetes", []).append({"query": inp.get("query"), "orientation": inp.get("orientation"),
                                                 "videos": res.get("videos_collectees") or 0})
        elif s["tool"] in ("final_test", "run_final_test") and isinstance(res, dict) and "test" in res:
            t, target = res["test"], res.get("precision_visee")
            # Les anciens runs n'avaient pas de verdict : même règle que lab._test_status.
            statut = res.get("statut") or (None if target is None or t.get("precision") is None else
                                           "réussi" if t["precision"] >= target else "échoué")
            finals.append({"id": res.get("experiment_id"), "split_id": res.get("split_id"), "statut": statut,
                           "precision_visee": res.get("precision_visee"),
                           "precision": t.get("precision"), "recall": t.get("recall")})
            per_call.setdefault(s.get("call"), {}).setdefault("tests", []).append(finals[-1])
    for e in etapes:
        e.update(per_call.get(e.pop("call"), {}))
    best = max((e for e in exps if e["ap_par_chaine"] is not None), key=lambda e: e["ap_par_chaine"], default=None)
    # L'appel ouvert le plus récent : l'orchestrateur reste ouvert pendant que son sous-agent travaille.
    current = list(open_calls.values())[-1] if status == "running" and open_calls else None
    return {
        "id": run_dir.name, "n": run_dir.name.split("_")[0], "status": status, "started": r.get("started"),
        "ended": r.get("ended"), "duration_s": _seconds(r.get("started"), ended),
        "cost_usd": r.get("cost_usd"), "budget_usd": r.get("budget_usd"), "annotation_usd": round(annotation, 4),
        "annotation_budget_usd": r.get("annotation_usd"),
        "final_tests_budget": r.get("final_tests"),
        "agent_model": r.get("agent_model"), "videos_collectees": videos,
        "splits": splits, "experiences": exps, "best": best, "final_tests": finals,
        "production": _production(run_dir), "etapes": etapes,
        "orchestrateur_s": _seconds(orch["start"], orch["end"] or ended) if orch else None,
        "en_cours": {"agent": current["agent"], "depuis": current["start"]} if current else None,
        "dernier_evenement": last, "error": r.get("error"), "fin": _fin(r, steps, status, finals, annotation),
        "conclusion": " ".join((r.get("report") or "").split())[:300],
    }


def _utc(iso: str) -> datetime:
    """Heure du journal (heure locale de la machine du run, sans fuseau) -> UTC sans fuseau."""
    return datetime.fromisoformat(iso).astimezone(timezone.utc).replace(tzinfo=None)


def _modal_hours(needed: set[datetime]) -> dict[datetime, float] | None:
    """Heure UTC -> dollars facturés par Modal aux applications du projet, pour les heures demandées
    déjà publiées (Modal ne publie que les heures pleines écoulées). Lu dans le rapport de facturation
    de l'espace Modal, gardé en mémoire ; None si Modal ne répond pas (pas d'identifiants, panne)."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with _modal["lock"]:
        if time.time() < _modal["retry_at"]:
            return None
        seen, hours = _modal["seen"], _modal["hours"]
        todo = sorted(h for h in needed if h + HOUR <= now and (
            h not in seen or (seen[h] - h < MODAL_SETTLED and now - seen[h] > MODAL_REFRESH)))
        try:
            while todo:
                # un rapport horaire couvre 7 jours au plus
                part = [h for h in todo if h < todo[0] + timedelta(days=7)]
                todo = todo[len(part):]
                import modal

                rows = modal.billing.workspace_billing_report(start=part[0], end=part[-1] + HOUR, resolution="h")
                got: dict[datetime, float] = {}
                for row in rows:
                    if row["description"] in MODAL_APPS:
                        h = row["interval_start"].astimezone(timezone.utc).replace(tzinfo=None)
                        got[h] = got.get(h, 0.0) + float(row["cost"])
                for h in part:
                    hours[h], seen[h] = got.get(h, 0.0), now
        except Exception:  # noqa: BLE001 — modal absent, identifiants, réseau : la page s'affiche sans ce coût
            _modal["retry_at"] = time.time() + MODAL_REFRESH.total_seconds()
            return None
        return {h: hours[h] for h in needed if h in hours}


def _modal_costs(out: list[dict]) -> None:
    """Ajoute à chaque run modal_usd, ce que Modal a facturé pendant le run (embeddings et
    entraînements sur GPU), et modal_partiel si sa dernière heure n'est pas encore publiée. Modal
    facture par heure et par application, pas par run : une heure partagée entre deux runs est
    répartie au prorata du temps que chacun y a passé."""
    now = datetime.now().isoformat(timespec="seconds")
    spans = {}
    for r in out:
        end = r["ended"] or (now if r["status"] == "running" else r["dernier_evenement"])
        if r["started"] and end:
            spans[r["id"]] = (_utc(r["started"]), max(_utc(end), _utc(r["started"]) + timedelta(seconds=1)))
    # secondes passées par chaque run dans chaque heure
    inside: dict[datetime, dict[str, float]] = {}
    for rid, (a, b) in spans.items():
        h = a.replace(minute=0, second=0, microsecond=0)
        while h < b:
            inside.setdefault(h, {})[rid] = (min(b, h + HOUR) - max(a, h)).total_seconds()
            h += HOUR
    costs = _modal_hours(set(inside))
    for r in out:
        r["modal_usd"], r["modal_partiel"] = None, False
        if costs is None or r["id"] not in spans:
            continue
        mine = [h for h, by in inside.items() if r["id"] in by]
        r["modal_usd"] = round(sum(costs[h] * inside[h][r["id"]] / sum(inside[h].values()) for h in mine if h in costs), 4)
        r["modal_partiel"] = any(h not in costs for h in mine)


def runs() -> dict:
    out, unreadable = [], []
    for path in sorted(RUNS.glob("*/pipeline.json"), reverse=True):
        try:
            out.append(summarize(path.parent))
        except (OSError, ValueError, KeyError):
            unreadable.append(path.parent.name)  # journal vide, abîmé ou en cours d'écriture
    _modal_costs(out)
    prod = json.loads(PROD.read_text(encoding="utf-8")) if PROD.exists() else None
    return {"runs": out, "illisibles": unreadable, "production": prod}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, body: bytes, ctype: str, status=HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status=HTTPStatus.OK) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/__dev" and dev_reload.enabled():
            return self._json(dev_reload.status(PAGE))
        if u.path in ("/", "/index.html"):
            body = dev_reload.page(PAGE) if dev_reload.enabled() else PAGE.read_bytes()
            return self._send(body, "text/html; charset=utf-8")
        if u.path == "/api/runs":
            return self._json(runs())
        return self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    p = argparse.ArgumentParser(prog="interface/runs_summary/server.py")
    p.add_argument("--port", type=int, default=8830)
    a = p.parse_args()
    print(f"résumé des runs — http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""Tool di call center per un'azienda agricola/vivaio, esposti al DataPizza Agent via `@tool`.

Business: vendita e spedizione di piante, alberi da frutto, piante da bacche e prodotto fresco
(frutta e verdura).

Il **catalogo prodotti** (disponibilità, prezzo, quantità, coltivazione, sinonimi) vive in un file
CSV editabile a runtime — vedi `data/catalogo.csv` (path via env `CATALOG_CSV_PATH`). I tool
`check_availability`, `plant_care` e `list_catalog` lo interrogano ad ogni chiamata, con reload
automatico quando il file cambia: aggiungere/rimuovere/modificare articoli NON richiede riavvio.

Ordini e FAQ sono ancora dati **mock** (# TODO): da collegare a gestionale/knowledge base reali.
Import di datapizza a livello di modulo: caricato solo a runtime dall'agent factory.
"""

from __future__ import annotations

import csv
import os
import random
import re
from pathlib import Path

from datapizza.tools import tool
from loguru import logger

_TOKEN_RE = re.compile(r"[0-9a-zàèéìòùç]+")

# Ordini finti: id -> stato leggibile (per la voce).  # TODO: collegare al gestionale reale.
_ORDERS = {
    "12345": "2 meli e 1 pero (alberi da frutto), spedito, consegna prevista domani entro le 18",
    "12346": "cassetta mista di frutta e verdura di stagione, in preparazione, "
             "spedizione in giornata con corriere refrigerato",
    "12347": "piante da bacche (1 mirtillo, 2 lamponi), consegnato ieri alle 14:32, "
             "firmato dal destinatario",
    "99999": "1 ulivo in vaso, in attesa di pagamento, non ancora processato",
}

# FAQ finte: (parole chiave) -> risposta. La prima che matcha vince.
# TODO: contenuti placeholder — sostituire con orari/policy reali dell'azienda.
_FAQ = [
    (("orari", "aperto", "aprite", "apertura", "chiuso", "chiusi"),
     "Vivaio e servizio clienti sono aperti dal lunedì al venerdì dalle 9 alle 18, "
     "il sabato dalle 9 alle 13."),
    (("reso", "resi", "restituire", "restituzione", "ripensamento", "recesso"),
     "Le piante vive non si rendono per ripensamento. Se arrivano danneggiate, inviaci una foto "
     "entro 48 ore dalla consegna e ti spediamo una sostituzione gratuita."),
    (("fresco", "marcio", "ammaccato", "guasto", "rovinato", "deperibile", "muffa"),
     "Per frutta e verdura: se il prodotto arriva non fresco o rovinato, mandaci una foto entro "
     "24 ore e scegli tra rimborso o nuova spedizione."),
    (("spedizione", "spedizioni", "consegna", "corriere", "tempi", "spedite"),
     "Spedizione gratuita sopra i 59 euro. Frutta e verdura viaggiano con corriere refrigerato in "
     "24-48 ore; le piante si spediscono nelle finestre stagionali adatte per non stressarle."),
    (("pagamento", "pagamenti", "pagare", "pago", "paga", "carta", "bonifico", "paypal", "contrassegno"),
     "Accettiamo carte, PayPal, bonifico e contrassegno."),
    (("garanzia", "attecchimento", "attecchisce", "seccata", "secca", "morta"),
     "Piante e alberi da frutto hanno garanzia di attecchimento: se entro 30 giorni la pianta non "
     "attecchisce, la sostituiamo una volta gratuitamente."),
    (("zone", "regioni", "isole", "estero", "sicilia", "sardegna"),
     "Spediamo in tutta Italia, isole comprese. Per le isole i tempi possono allungarsi di 1-2 giorni."),
]


# ── Catalogo prodotti da CSV (editabile a runtime) ────────────────────────────────────────────
# Cache in memoria invalidata sull'mtime del file: il CSV viene riletto solo quando cambia.
_CATALOG_CACHE: dict = {"mtime": None, "rows": {}, "aliases": {}}


def _catalog_path() -> str:
    """Percorso del CSV: env CATALOG_CSV_PATH, altrimenti default robusto (indip. dalla cwd)."""
    env = os.environ.get("CATALOG_CSV_PATH")
    if env:
        return env
    return str(Path(__file__).resolve().parents[3] / "data" / "catalogo.csv")


def _load_catalog() -> tuple[dict, dict]:
    """Ritorna (righe_per_nome, alias->nome), rileggendo il CSV solo se cambiato (mtime)."""
    path = _catalog_path()
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        if _CATALOG_CACHE["mtime"] != "missing":
            logger.warning(f"Catalogo CSV non trovato: {path} (i tool prodotto risponderanno vuoto)")
            _CATALOG_CACHE.update(mtime="missing", rows={}, aliases={})
        return _CATALOG_CACHE["rows"], _CATALOG_CACHE["aliases"]

    if mtime == _CATALOG_CACHE["mtime"]:
        return _CATALOG_CACHE["rows"], _CATALOG_CACHE["aliases"]

    rows: dict[str, dict] = {}
    aliases: dict[str, str] = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                nome = (r.get("nome") or "").strip().lower()
                if not nome:
                    continue
                try:
                    prezzo = float((r.get("prezzo_eur") or "0").replace(",", ".") or 0)
                except ValueError:
                    prezzo = 0.0
                try:
                    quantita = int(float(r.get("quantita") or 0))
                except ValueError:
                    quantita = 0
                rows[nome] = {
                    "categoria": (r.get("categoria") or "").strip(),
                    "prezzo": prezzo,
                    "unita": (r.get("unita") or "").strip() or "pz",
                    "quantita": quantita,
                    "disponibilita": (r.get("disponibilita") or "").strip(),
                    "coltivazione": (r.get("coltivazione") or "").strip(),
                }
                aliases[nome] = nome
                for syn in (r.get("sinonimi") or "").split(";"):
                    syn = syn.strip().lower()
                    if syn:
                        aliases[syn] = nome
    except Exception as exc:  # noqa: BLE001 (non rompere la pipeline per un CSV malformato)
        logger.warning(f"Errore leggendo il catalogo CSV {path}: {exc}; tengo l'ultimo valido")
        return _CATALOG_CACHE["rows"], _CATALOG_CACHE["aliases"]

    _CATALOG_CACHE.update(mtime=mtime, rows=rows, aliases=aliases)
    logger.info(f"Catalogo caricato da {path}: {len(rows)} articoli")
    return rows, aliases


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _match(query: str, rows: dict, aliases: dict) -> str | None:
    """Nome canonico che combacia con la query: alias/sinonimo esatto, poi singolare/plurale e stem."""
    for token in _tokens(query):
        if len(token) < 3:
            continue
        if token in aliases:  # nome esatto o sinonimo dal CSV (es. 'olivi' -> 'ulivo')
            return aliases[token]
        for name in rows:
            if name in token or token in name or name[:4] == token[:4]:
                return name
    return None


def _stock_band(quantita: int) -> str:
    """Fascia scorte (niente numero esatto al cliente)."""
    if quantita <= 0:
        return "al momento esaurito"
    if quantita <= 3:
        return "disponibile, ultimi pezzi"
    return "disponibile"


def _fmt_price(prezzo: float) -> str:
    return f"{prezzo:.2f}".replace(".", ",") + " €"


def _matches(question: str, keywords: tuple[str, ...]) -> bool:
    """Vero se la domanda combacia con una keyword del topic.

    Robusto agli argomenti parziali del modello (es. 'res' per 'reso'): oltre alla keyword contenuta
    nella domanda (caso pieno, es. "informazioni sul reso"), se la domanda è cortissima (<=2 token,
    tipico dei frammenti) accetta anche un token >=3 lettere che sia prefisso di / uguale a una
    keyword. Il vincolo sui 2 token evita falsi positivi su parole comuni dentro una frase intera.
    """
    q = question.lower()
    if any(k in q for k in keywords):
        return True
    tokens = _tokens(q)
    if len(tokens) <= 2:
        for k in keywords:
            for t in tokens:
                if len(t) >= 3 and (k.startswith(t) or t.startswith(k)):
                    return True
    return False


@tool
def lookup_order(order_id: str) -> str:
    """Restituisce lo stato di un ordine dato il suo identificativo (numero ordine)."""
    key = "".join(ch for ch in order_id if ch.isdigit())
    status = _ORDERS.get(key)
    logger.info(f"[tool] lookup_order({order_id!r}) -> {'trovato' if status else 'non trovato'}")
    if status:
        return f"Ordine {key}: {status}."
    return f"Non trovo un ordine con numero {key or order_id}. Puoi verificare il numero?"


@tool
def search_faq(question: str) -> str:
    """Cerca nella FAQ: orari, resi, prodotto fresco, spedizioni, pagamenti, garanzia, zone servite."""
    for keywords, answer in _FAQ:
        if _matches(question, keywords):
            logger.info(f"[tool] search_faq({question!r}) -> match {keywords[0]!r}")
            return answer
    logger.info(f"[tool] search_faq({question!r}) -> nessun match")
    return "Non ho una risposta pronta a questa domanda; posso passarti un operatore se vuoi."


@tool
def check_availability(product: str) -> str:
    """Disponibilità, prezzo e scorte di una pianta, albero da frutto o prodotto fresco a catalogo."""
    rows, aliases = _load_catalog()
    name = _match(product, rows, aliases)
    if not name:
        logger.info(f"[tool] check_availability({product!r}) -> non a catalogo")
        return (
            f"Non trovo '{product}' a catalogo. Posso far verificare la disponibilità da un "
            "operatore, se vuoi."
        )
    row = rows[name]
    prezzo = _fmt_price(row["prezzo"])
    unita = row["unita"]
    disp = row["disponibilita"]
    logger.info(f"[tool] check_availability({product!r}) -> {name} (q={row['quantita']})")
    if row["quantita"] <= 0:
        msg = f"{name.capitalize()}: al momento esaurito. Prezzo {prezzo} al {unita}."
    else:
        msg = f"{name.capitalize()}: {_stock_band(row['quantita'])}, {prezzo} al {unita}."
    if disp:
        msg += f" {disp}."
    return msg


@tool
def plant_care(plant: str) -> str:
    """Dà istruzioni di cura/coltivazione sintetiche per una pianta o un albero da frutto."""
    rows, aliases = _load_catalog()
    name = _match(plant, rows, aliases)
    if name and rows[name]["coltivazione"]:
        logger.info(f"[tool] plant_care({plant!r}) -> {name}")
        return f"{name.capitalize()}: {rows[name]['coltivazione']}"
    logger.info(f"[tool] plant_care({plant!r}) -> scheda non disponibile")
    return (
        f"Non ho una scheda di cura pronta per '{plant}'. In generale: posizione luminosa, terreno "
        "ben drenato e irrigazioni regolari senza ristagni. Un operatore può darti dettagli specifici."
    )


@tool
def list_catalog() -> str:
    """Elenca i prodotti principali a catalogo (piante, alberi da frutto, piante da bacche, orto)."""
    rows, _ = _load_catalog()
    logger.info(f"[tool] list_catalog -> {len(rows)} articoli")
    if not rows:
        return "Al momento il catalogo non è disponibile; posso passarti un operatore, se vuoi."
    nomi = ", ".join(sorted(rows))
    return (
        f"A catalogo: {nomi}. Oltre a frutta e verdura fresca di stagione. "
        "Vuoi che controlli disponibilità e prezzo di un articolo in particolare?"
    )


@tool
def shipping_quote(destination: str) -> str:
    """Stima costo e tempi di spedizione verso una città o un CAP."""
    dest = destination.strip().lower()
    isole = any(x in dest for x in ("sicilia", "sardegna", "isola", "isole"))
    giorni = "3-4" if isole else "1-2"
    logger.info(f"[tool] shipping_quote({destination!r}) -> isole={isole}")
    return (
        f"Spedizione verso {destination.strip()}: circa 6,90 euro, gratuita sopra i 59 euro, "
        f"consegna in {giorni} giorni lavorativi. Frutta e verdura viaggiano in corriere refrigerato."
    )


@tool
def escalate_to_human(reason: str) -> str:
    """Inoltra la conversazione a un operatore umano, con la motivazione."""
    ticket = f"T-{random.randint(10000, 99999)}"
    logger.info(f"[tool] escalate_to_human({reason!r}) -> ticket {ticket}")
    return (
        f"Ho aperto il ticket {ticket} e un operatore ti richiamerà a breve. "
        f"Motivo registrato: {reason}."
    )


CALL_CENTER_TOOLS = [
    lookup_order,
    search_faq,
    check_availability,
    list_catalog,
    shipping_quote,
    plant_care,
    escalate_to_human,
]

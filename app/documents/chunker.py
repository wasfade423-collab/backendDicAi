"""Découpage du texte d'un PDF en morceaux adaptés aux embeddings."""
from __future__ import annotations

import re

# Cible : 500 à 800 tokens, avec 10 à 15 % de chevauchement.
TAILLE_MIN = 500
TAILLE_MAX = 800
TAILLE_CIBLE = 650
TAUX_CHEVAUCHEMENT = 0.12

_JETON = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def compter_tokens(texte: str) -> int:
    """Compte les tokens de façon déterministe, sans télécharger de modèle."""
    return len(_JETON.findall(texte or ""))


def _jetons_avec_pages(pages: list[dict]) -> tuple[str, list[tuple[int, int, int]]]:
    """Concatène les pages et retourne (texte, liste de (début, fin, numéro de page))."""
    morceaux: list[str] = []
    jetons: list[tuple[int, int, int]] = []
    curseur = 0
    for page in pages:
        texte = page.get("texte") or ""
        if not texte:
            continue
        if morceaux:
            morceaux.append("\n\n")
            curseur += 2
        morceaux.append(texte)
        for match in _JETON.finditer(texte):
            jetons.append((curseur + match.start(), curseur + match.end(), int(page["page_number"])))
        curseur += len(texte)
    return "".join(morceaux), jetons


def _contenu(texte: str, jetons: list[tuple[int, int, int]], debut: int, fin: int) -> str:
    return texte[jetons[debut][0] : jetons[fin - 1][1]].strip()


def decouper_pages(
    pages: list[dict],
    taille: int = TAILLE_CIBLE,
    taux_chevauchement: float = TAUX_CHEVAUCHEMENT,
) -> list[dict]:
    """Découpe les pages en morceaux de `taille` tokens, avec chevauchement.

    Chaque morceau conserve le numéro de la page où il commence.
    Le dernier morceau peut être plus court que TAILLE_MIN.
    """
    if not TAILLE_MIN <= taille <= TAILLE_MAX:
        raise ValueError(f"La taille d'un morceau doit être entre {TAILLE_MIN} et {TAILLE_MAX} tokens")
    if not 0.10 <= taux_chevauchement <= 0.15:
        raise ValueError("Le chevauchement doit être compris entre 10 % et 15 %")

    texte, jetons = _jetons_avec_pages(pages)
    if not jetons:
        return []

    chevauchement = max(1, round(taille * taux_chevauchement))
    pas = max(1, taille - chevauchement)
    chunks: list[dict] = []
    debut = 0
    index = 0
    while debut < len(jetons):
        fin = min(debut + taille, len(jetons))
        chunks.append(
            {
                "chunk_index": index,
                "page_number": jetons[debut][2],
                "content": _contenu(texte, jetons, debut, fin),
            }
        )
        if fin >= len(jetons):
            break
        debut += pas
        index += 1
    return chunks

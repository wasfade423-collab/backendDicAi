"""Transforme du HTML en texte propre, en gardant les liens (utile pour Gemini)."""
from __future__ import annotations

from urllib.parse import urljoin

from bs4 import BeautifulSoup

_REMOVE = ["script", "style", "noscript", "svg", "iframe", "form", "footer", "nav", "template"]


def html_to_text(html: str, base_url: str, max_chars: int = 20000) -> tuple[str, list[str]]:
    """Retourne (texte, liste des liens absolus trouvés).
    Chaque lien est écrit dans le texte sous la forme : intitulé <https://...>"""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(_REMOVE):
        tag.decompose()

    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        label = a.get_text(" ", strip=True)
        if not href or not label or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        absolute = urljoin(base_url, href)
        links.append(absolute)
        a.replace_with(f"{label} <{absolute}>")

    lines: list[str] = []
    seen: set[str] = set()
    for line in soup.get_text("\n", strip=True).splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) > 15:  # évite les longues lignes répétées (liens en double)
            if line in seen:
                continue
            seen.add(line)
        lines.append(line)

    text = ""
    for line in lines:
        if len(text) + len(line) + 1 > max_chars:
            break
        text += line + "\n"
    return text.strip(), links

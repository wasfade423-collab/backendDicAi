# DIC AI — API Backend

Assistant intelligent du Digital Innovation Club (DIC) de l'INSTI-Lokossa (Bénin).
Ce backend FastAPI combine la veille des opportunités, l'ingestion de PDF, le RAG
(Gemini + ChromaDB), le chat vocal et une administration protégée.

L'hébergement cible est **Render** (offre gratuite). Le disque de cette offre est
éphémère : MySQL externe reste la source de vérité, et `POST /admin/reindex`
reconstruit ChromaDB après un redémarrage.

## Architecture

```
Site DIC (dicsite.onrender.com)
        │  HTTPS, CORS limité
        ▼
FastAPI  ─┬─ POST /chat, POST /chat/voice     RAG + voix
          ├─ GET  /opportunities, /sources/status, POST /scrape/run
          ├─ /admin/documents, /admin/reindex  (X-Admin-Token)
          └─ GET  /health                      health check Render
                │
                ├─ MySQL          documents, chunks, conversations, opportunités
                ├─ ChromaDB       dic_documents, dic_opportunities (reconstructible)
                ├─ Gemini         extraction de veille + réponses
                ├─ Groq Whisper   transcription audio (fr), API gratuite
                └─ edge-tts       synthèse vocale française
```

| Dossier / fichier | Rôle |
|---|---|
| `app/config.py` | Lit toutes les variables d'environnement |
| `app/db.py` | Modèles SQLAlchemy et sessions |
| `app/documents/` | PDF : extraction, découpage, ingestion |
| `app/rag/` | Recherche, prompt, Gemini, service de chat |
| `app/voice/` | Groq Whisper + edge-tts |
| `app/security.py` | Jetons et limitation de débit |
| `app/collectors/`, `app/pipeline.py` | Module de veille |
| `Dockerfile`, `render.yaml` | Image et blueprint Render |
| `docker-compose.yml` | MySQL 8 + API en local |

## Installation locale (Python 3.10 ou plus)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # puis remplis les clés et jetons
python -m pytest -q         # tests sans réseau
uvicorn app.main:app --reload
```

Documentation interactive : [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
et [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc).

## Lancement avec docker-compose

```bash
cp .env.example .env
docker compose up --build
```

L'API écoute sur le port 8000. Compose force `DATABASE_URL` vers le service MySQL 8
(`dic` / `dic`, base `dic_veille`). Les autres variables viennent de `.env`.

## Variables d'environnement

Aucune clé n'est écrite dans le code. Copie `.env.example` et renseigne les secrets.

| Variable | Rôle | Défaut / note |
|---|---|---|
| `DATABASE_URL` | URL SQLAlchemy | SQLite en local, MySQL en production |
| `SOURCES_FILE` | Fichier des sources de veille | `config/sources.yaml` |
| `GEMINI_API_KEY` | Clé Gemini | secret, vide par défaut |
| `GEMINI_MODEL` | Modèle Gemini | `gemini-2.5-flash` |
| `LLM_DELAY_SECONDS` | Pause entre appels Gemini | `4` |
| `GROQ_API_KEY` | Clé Groq Whisper (STT gratuit principal) | secret, vide par défaut |
| `GROQ_WHISPER_MODEL` | Modèle de transcription Groq | `whisper-large-v3-turbo` |
| `OPENAI_API_KEY` | Ancienne clé OpenAI, optionnelle | non utilisée par le STT |
| `TTS_ENGINE` | Moteur de synthèse | `edge-tts` |
| `TTS_VOICE` | Voix française | `fr-FR-DeniseNeural` |
| `KAGGLE_USERNAME` / `KAGGLE_KEY` | Source Kaggle | optionnel |
| `SCRAPE_TOKEN` | Jeton `POST /scrape/run` | secret |
| `ADMIN_TOKEN` | Jeton des routes `/admin/*` | secret |
| `CONTACT_EMAIL` | Contact dans le User-Agent | vide |
| `REQUEST_DELAY_SECONDS` | Pause entre requêtes vers un site | `3` |
| `SCHEDULER_ENABLED` | Active APScheduler | `true` |
| `SCHEDULER_TICK_MINUTES` | Intervalle du planificateur | `60` |
| `CORS_ORIGINS` | Origines autorisées | `https://dicsite.onrender.com` |
| `ENABLE_VECTORSTORE` | Indexation veille dans ChromaDB | `false` |
| `CHROMA_PATH` | Dossier ChromaDB | `./chroma_data` |
| `EMBEDDING_MODEL` | Modèle d'embeddings | `paraphrase-multilingual-MiniLM-L12-v2` |
| `CHROMA_COLLECTION_DOCUMENTS` | Collection PDF | `dic_documents` |
| `CHROMA_COLLECTION_OPPORTUNITIES` | Collection opportunités | `dic_opportunities` |
| `MAX_PDF_BYTES` / `MAX_AUDIO_BYTES` | Taille max d'upload | `10485760` (10 Mo) |
| `CHAT_RATE_LIMIT` | Débit `POST /chat` | `30/minute` |
| `CHAT_VOICE_RATE_LIMIT` | Débit `POST /chat/voice` | `10/minute` |
| `LOG_LEVEL` | Niveau des journaux | `INFO` |

## Routes principales

| Route | Auth | Rôle |
|---|---|---|
| `GET /health` | non | Health check Render |
| `POST /chat` | non | Question écrite, réponse sourcée |
| `POST /chat/voice` | non | Question audio wav/mp3/webm |
| `GET /opportunities` | non | Annonces de la veille |
| `GET /sources/status` | non | Dernier passage de chaque source |
| `POST /scrape/run` | `X-Scrape-Token` | Lance la veille |
| `POST /admin/documents` | `X-Admin-Token` | Dépose un PDF |
| `GET /admin/documents` | `X-Admin-Token` | Liste les PDF |
| `DELETE /admin/documents/{id}` | `X-Admin-Token` | Supprime un PDF |
| `POST /admin/reindex` | `X-Admin-Token` | Reconstruit ChromaDB depuis MySQL |
| `GET /docs`, `GET /redoc` | non | Swagger / ReDoc |

## Déploiement sur Render (offre gratuite)

1. Crée une base **MySQL externe** (Render n'offre pas MySQL gratuit). Note l'URL
   `mysql+pymysql://utilisateur:motdepasse@hote:3306/dic_veille?charset=utf8mb4`.
2. Pousse ce dépôt sur GitHub.
3. Dans Render : **New > Blueprint**, choisis le dépôt. `render.yaml` crée un
   service web Docker, plan `free`, health check `/health`.
4. Renseigne les secrets (`sync: false`) : `DATABASE_URL`, `GEMINI_API_KEY`,
   `GROQ_API_KEY`, `ADMIN_TOKEN`, `SCRAPE_TOKEN`. `OPENAI_API_KEY` peut rester vide.
5. Laisse `CORS_ORIGINS=https://dicsite.onrender.com` sauf si le site change d'adresse.
6. Déploie. Vérifie `https://<ton-service>.onrender.com/health` puis `/docs`.
7. Après **chaque redémarrage** (le disque gratuit est effacé), reconnecte-toi
   et appelle `POST /admin/reindex` avec l'en-tête `X-Admin-Token`. MySQL n'est
   pas perdu ; seuls les vecteurs ChromaDB sont à reconstruire.
8. Dans GitHub, ajoute les secrets `APP_URL` et `SCRAPE_TOKEN` pour que
   `.github/workflows/scrape.yml` réveille le service et lance la veille.

Le `Dockerfile` utilise Python 3.11-slim, un utilisateur non-root, et
**un seul worker** uvicorn (`--workers 1`) pour économiser la RAM et garder
APScheduler ainsi que le limiteur de débit cohérents. Render injecte `PORT`.
PyTorch est installé en version **CPU uniquement**
(`https://download.pytorch.org/whl/cpu`) avant `requirements.txt` : l'offre
gratuite n'a pas de GPU, et la roue CUDA rendait l'image beaucoup trop lourde.

N'utilise pas SQLite ni un volume local pour ChromaDB en production sur
l'offre gratuite.

## Module de veille

```
sources.yaml ─► collecteur ─► extraction ─► déduplication ─► MySQL ─► (ChromaDB)
                 html / rss    Gemini ou      empreinte        + journal
                 playwright    direct (RSS)   du lien+titre    des passages
                 kaggle_api
```

```bash
python -m app.cli run --force --source Tekbot
python -m app.cli status
python -m app.cli list
```

- **Devpost** (`playwright`) : Chromium peut manquer de mémoire sur 512 Mo.
  Lance cette source depuis un PC ou désactive-la (`enabled: false`).
- **Kaggle** : renseigne `KAGGLE_USERNAME` et `KAGGLE_KEY`.
- **CTFtime** : flux RSS, sans Gemini.

Pour ajouter une source, ajoute un bloc dans `config/sources.yaml`.

## Limites connues

- Un titre légèrement modifié par Gemini peut créer un doublon d'annonce.
- Une annonce sans date reste `open` tant qu'elle est visible.
- Les tests automatisés tournent sur SQLite, sans réseau.
- L'offre gratuite Render s'endort et efface le disque local au redémarrage.
- L'image Docker embarque sentence-transformers et PyTorch CPU : plus légère
  sans CUDA, mais les 512 Mo de RAM de l'offre gratuite peuvent encore être
  justes pour le RAG.

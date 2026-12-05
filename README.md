# Buscador RAG local (multimodal + RAG + BM25 + reranker + CAG + KAG)

Buscador y asistente **100 % local** para Mac con Apple Silicon. Indexa fotos, vídeos y textos, busca por
significado y responde preguntas con un LLM de tu elección **usando solo tus documentos**, citando fuentes y
diciendo «no lo tengo» cuando no está.

- **Búsqueda multimodal:** imágenes y fotogramas de vídeo (con el minuto) y texto, con
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2).
- **Híbrida:** vectores + BM25 (SQLite FTS5), con fusión RRF ponderable.
- **Reranker / cross-encoder:** bge-reranker-v2-m3 en MLX (`reranker_mlx.py`).
- **Métodos de respuesta:** RAG, RAG + reranker, **CAG** (todo el contexto o top-N, ordenado para reutilizar la
  caché K/V del motor) y **KAG** (grafo de rangos en SQLite: Python compara los números y el LLM explica).
- **Chat** con historial, colecciones y categorías para no mezclar temas.
- **Todo en un archivo SQLite.** Sin Postgres ni Neo4j.
- Web sencilla accesible desde otros equipos de la red local; kit de doble clic para indexar desde otro Mac.

Explicaciones: [RAG para dummies](docs/RAG_para_dummies.md) · [CAG y caché K/V](docs/CAG_y_cache_KV.md)

## Requisitos

- macOS con Apple Silicon, Python 3.11+, [uv](https://docs.astral.sh/uv/), `ffmpeg` (`brew install ffmpeg`).
- Un servidor de inferencia compatible con OpenAI que sirva **embeddings** y **chat**:
  [Nativ](https://github.com/Neywa-Labs/nativ) (por defecto, `127.0.0.1:8080`) y/o
  oMLX (`127.0.0.1:8000`, clave en `~/.omlx_key`).
- Modelos en una carpeta (por defecto `~/modelos`): `embeddinggemma-2-bf16`, un reranker (opcional) y los LLM que
  quieras usar.

## Configuración (variables de entorno)

| Variable | Por defecto |
|---|---|
| `MODELS_DIR` | `~/modelos` |
| `EMBED_MODEL` | `~/modelos/embeddinggemma-2-bf16` |
| `RERANK_MODEL` | `~/modelos/bge-reranker-v2-m3` |
| `NATIV_URL` | `http://127.0.0.1:8080` |
| `OMLX_URL` | `http://127.0.0.1:8000` |
| `PORT` | `8765` |
| `DESTILADO_DIR` | `~/finanzas_destilado` (salida de `destilar.py`) |

## Uso

```bash
uv run server.py                                   # web en http://localhost:8765
python3 indexer.py ~/Fotos                         # fotos y vídeos
python3 indexer.py ~/notas --collection Gambas     # textos (.txt/.md) en una colección
```

Desde otro equipo: `python3 indexer.py <carpeta> --server http://<ip-del-servidor>:8765`
(o descarga el «Kit para el portátil» desde la web).

## Píldoras de conocimiento y KAG

Formato recomendado para textos de conocimiento: [`pildoras_ejemplo/FORMATO.md`](pildoras_ejemplo/FORMATO.md).
Las tablas `| especie | parámetro | mín | máx | unidad | nota |` alimentan el grafo (`grafo.py`), y
`ficha_maestra.csv` actúa como referencia principal (valores de consenso, **a verificar**).
`migrar_pildoras.py` convierte píldoras antiguas al formato nuevo con un LLM local (el texto se copia, nunca se
reescribe; los números del LLM se comprueban contra el original).

## Siri

Con [RagBase](https://github.com/Z3NN-AI/RagBase) puedes preguntarle a Siri por lo que tienes indexado (con el nombre que tú elijas para la app) y chatear desde una app de Mac con los mismos controles que esta web, incluido el esfuerzo de razonamiento (`effort` en `/api/ask_stream`, que llega al modelo como `reasoning_effort`).

## Arranque automático (macOS)

Ver `buscador.plist.example`.

## Aviso

Sin autenticación: pensado para una red doméstica de confianza.

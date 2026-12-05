# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "mlx", "tokenizers"]
# ///
"""Servidor RAG: colecciones, búsqueda (vectores + BM25), preguntas a un LLM y la web.

  uv run server.py            -> http://<ip-del-mini>:8765
Embeddings y LLM los sirve Nativ. Los archivos originales nunca se tocan: el servidor solo
recibe fotogramas, miniaturas y texto que le manda indexer.py.
"""
import base64, io, json, os, re, sqlite3, sys, threading, time, urllib.request, zipfile
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np

HERE = Path(__file__).parent
DB = HERE / "datos" / "rag.sqlite"
NATIV = os.environ.get("NATIV_URL", "http://127.0.0.1:8080")
MODEL = os.environ.get("EMBED_MODEL", os.path.expanduser("~/modelos/embeddinggemma-2-bf16"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", os.path.expanduser("~/modelos")))
PORT = int(os.environ.get("PORT", 8765))
MEDIA_COLLECTION = "Fotos y vídeos"
# Carpetas de modelos que no son LLM de chat (embeddings, OCR, clasificadores, segmentación…)
NOT_CHAT = re.compile(r"embed|bge|bert|gliner|ocr|sam\d|sam_|xlm|colbert|cnmv|detector|_vl_|-vl-|whisper", re.I)
LOCK = threading.Lock()
_cache = {"M": None, "rows": None}


# ---------------------------------------------------------------- base de datos
def conn():
    DB.parent.mkdir(exist_ok=True)  # en una instalación nueva datos/ no existe (no va en git)
    c = sqlite3.connect(DB, check_same_thread=False)
    c.executescript("""
    CREATE TABLE IF NOT EXISTS files(id INTEGER PRIMARY KEY, device TEXT, path TEXT, name TEXT,
        kind TEXT, mtime REAL, size INTEGER, UNIQUE(device, path));
    CREATE TABLE IF NOT EXISTS items(id INTEGER PRIMARY KEY, file_id INTEGER, t REAL, model TEXT,
        vec BLOB, thumb BLOB);
    CREATE INDEX IF NOT EXISTS items_file ON items(file_id);
    CREATE VIRTUAL TABLE IF NOT EXISTS names USING fts5(name, file_id UNINDEXED);
    CREATE VIRTUAL TABLE IF NOT EXISTS texts USING fts5(text, item_id UNINDEXED);
    """)
    cols = {r[1] for r in c.execute("PRAGMA table_info(files)")}
    if "collection" not in cols:  # migración: las filas antiguas son fotos/vídeos
        c.execute("ALTER TABLE files ADD COLUMN collection TEXT")
        c.execute("UPDATE files SET collection=?", (MEDIA_COLLECTION,))
    if "text" not in {r[1] for r in c.execute("PRAGMA table_info(items)")}:
        c.execute("ALTER TABLE items ADD COLUMN text TEXT")
    if "category" not in cols:  # categoría de la píldora (parametros, cria…) y cabecera completa
        c.execute("ALTER TABLE files ADD COLUMN category TEXT")
        c.execute("ALTER TABLE files ADD COLUMN meta TEXT")
    c.commit()
    return c


C = conn()


# ---------------------------------------------------------------- Nativ
def post(path, body, timeout=600):
    req = urllib.request.Request(NATIV + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def embed_omlx(batch):
    key = (Path.home() / ".omlx_key").read_text().strip()
    req = urllib.request.Request(OMLX + "/v1/embeddings",
                                 json.dumps({"model": Path(MODEL).name, "input": batch}).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return [d["embedding"] for d in json.load(r)["data"]]


def embed(inputs):
    """Mismo modelo (EmbeddingGemma 2). Primero Nativ; si no responde, oMLX."""
    out = []
    for k in range(0, len(inputs), 8):
        try:
            out += [d["embedding"] for d in post("/v1/embeddings", {"model": MODEL, "input": inputs[k:k + 8]})["data"]]
        except OSError:
            out += embed_omlx(inputs[k:k + 8])
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def chat_models():
    ms = sorted(d.name for d in MODELS_DIR.iterdir()
                if (d / "config.json").exists() and not NOT_CHAT.search(d.name))
    try:
        with urllib.request.urlopen(NATIV + "/health", timeout=5) as r:
            cur = json.load(r).get("loaded_models", {}).get("text_generation", {}).get("model")
    except Exception:
        cur = None
    return {"models": ms, "loaded": Path(cur).name if cur else None}


# ---------------------------------------------------------------- índice
def matrix():
    if _cache["M"] is None:
        rows = C.execute("""SELECT i.id, i.file_id, i.t, f.kind, f.collection, f.device, f.category, i.vec
                            FROM items i JOIN files f ON f.id=i.file_id WHERE i.model=?""", (MODEL,)).fetchall()
        _cache["rows"] = [r[:7] for r in rows]
        _cache["M"] = (np.stack([np.frombuffer(r[7], dtype=np.float32) for r in rows])
                       if rows else np.zeros((0, 768), np.float32))
    return _cache["M"], _cache["rows"]


def ingest(d):
    kind = d["kind"]
    coll = d.get("collection") or (MEDIA_COLLECTION if kind in ("imagen", "video") else "General")
    h = (d.get("meta") or {}).get("hash_texto")
    if h:  # mismo libro ya indexado con otro nombre/ruta → no se duplica
        r = C.execute("SELECT name FROM files WHERE collection=? AND json_extract(meta,'$.hash_texto')=? "
                      "AND NOT (device=? AND path=?)", (coll, h, d["device"], d["path"])).fetchone()
        if r:
            return {"ok": False, "dup": r[0]}
    if kind == "texto":
        units = d["units"]
        vecs = embed([f"title: {u.get('title') or 'none'} | text: {u['text']}" for u in units]) if units else []
    else:
        units = d["frames"]
        vecs = embed([{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + f["jpg"]}}
                      for f in units]) if units else []
    with LOCK:
        old = C.execute("SELECT id FROM files WHERE device=? AND path=?", (d["device"], d["path"])).fetchone()
        if old:
            ids = [r[0] for r in C.execute("SELECT id FROM items WHERE file_id=?", old)]
            C.executemany("DELETE FROM texts WHERE item_id=?", [(i,) for i in ids])
            C.execute("DELETE FROM items WHERE file_id=?", old)
            C.execute("DELETE FROM names WHERE file_id=?", old)
            C.execute("DELETE FROM files WHERE id=?", old)
        fid = C.execute("INSERT INTO files(device,path,name,kind,mtime,size,collection,category,meta) "
                        "VALUES(?,?,?,?,?,?,?,?,?)",
                        (d["device"], d["path"], d["name"], kind, d["mtime"], d["size"], coll,
                         d.get("category"), json.dumps(d.get("meta") or {}, ensure_ascii=False))).lastrowid
        tags = d.get("tags") or ""  # las etiquetas van solo a BM25, no al embedding
        for u, v in zip(units, vecs):
            if kind == "texto":
                iid = C.execute("INSERT INTO items(file_id,t,model,vec,text) VALUES(?,?,?,?,?)",
                                (fid, u.get("n"), MODEL, v.tobytes(), u["text"])).lastrowid
                C.execute("INSERT INTO texts(text,item_id) VALUES(?,?)",
                          ((u.get("title") or "") + "\n" + tags + "\n" + u["text"], iid))
            else:
                C.execute("INSERT INTO items(file_id,t,model,vec,thumb) VALUES(?,?,?,?,?)",
                          (fid, u.get("t"), MODEL, v.tobytes(), base64.b64decode(u["thumb"])))
        C.execute("INSERT INTO names(name,file_id) VALUES(?,?)", (name_words(d["name"]), fid))
        C.commit()
        _cache["M"] = None
        if kind == "texto":
            _kg_dirty.set()  # el grafo se reconstruye antes de la próxima pregunta KAG
    return {"ok": True, "units": len(vecs)}


_kg_dirty = threading.Event()


def kg_query(q, colls):
    import grafo
    with LOCK:
        if _kg_dirty.is_set():
            grafo.build(C); _kg_dirty.clear()
    return grafo.query(C, q, colls)


STOP = set("""a al algo como con cual cuál cuales cuáles de del donde dónde el ella ellos en entre es esa ese eso
esta este esto estos fue ha hay la las le les lo los mas más me mi muy no o para pero por porque que qué se si sí sin
sobre son su sus tal te tiene tienen un una unas uno unos y ya yo puedo puede pueden debo debe hacer hago darles dar
the of and or to in is are what how why""".split())


def fts_query(q):
    """Palabras útiles, con prefijo para tolerar plurales/género: 'espinacas' -> espinac*."""
    out = []
    for x in re.findall(r"\w+", q.lower()):
        if len(x) < 2 or x in STOP:
            continue
        if len(x) <= 3:  # siglas (PER, ROE, EV): exactas; con prefijo, «per» traía performance, pérdida…
            out.append(f'"{x}"')
            continue
        stem = x[:max(4, len(x) - 2)] if len(x) > 5 else x
        out.append(f'"{stem}"*')
    return " OR ".join(out)


def name_words(name):
    return Path(name).stem.replace("_", " ").replace("-", " ")


PER_FILE = int(os.environ.get("PER_FILE", 3))  # máx. trozos por archivo en los resultados


def search(q, k=24, kinds=None, colls=None, device=None, mode="hybrid", min_sim=0.0, w=0.5, cats=None, per_file=None):
    """Devuelve resultados agrupados: 1 por archivo en fotos/vídeos, 1 por unidad en texto.
    mode: hybrid | vector | bm25.  min_sim: umbral de vectores.  w: peso de vectores en la fusión.
    cats: categorías (solo afecta a textos que tienen categoría)."""
    M, rows = matrix()
    keep = [i for i, r in enumerate(rows) if (not kinds or r[3] in kinds) and (not colls or r[4] in colls)
            and (not device or r[5] == device) and (not cats or not r[6] or r[6] in cats)]
    if not keep:
        return []
    rows = [rows[i] for i in keep]
    if mode == "bm25":  # solo palabras: no hace falta el modelo de embeddings (Nativ/oMLX)
        sims = np.zeros(len(rows), dtype=np.float32)
    else:
        sims = M[keep] @ embed([f"task: search result | query: {q}"])[0]
    best = {}  # clave -> (sim, iid)
    key_of = {}
    for (iid, fid, t, kind, coll, dev, cat), s in zip(rows, sims):
        key = ("i", iid) if kind == "texto" else ("f", fid)
        key_of[iid] = key
        if key not in best or s > best[key][0]:
            best[key] = (float(s), iid)
    vec = [kk for kk in sorted(best, key=lambda kk: -best[kk][0]) if best[kk][0] >= min_sim]

    bm, terms = [], fts_query(q)
    if terms:
        valid_files = {r[1] for r in rows}
        hits = []  # (rank bm25, clave)
        for item_id, rank in C.execute("SELECT item_id, bm25(texts) FROM texts WHERE texts MATCH ? "
                                       "ORDER BY bm25(texts) LIMIT 200", (terms,)):
            if item_id in key_of:
                hits.append((rank, ("i", item_id)))
        for fid, rank in C.execute("SELECT file_id, bm25(names) FROM names WHERE names MATCH ? "
                                   "ORDER BY bm25(names) LIMIT 200", (terms,)):
            if fid in valid_files and ("f", fid) in best:
                hits.append((rank, ("f", fid)))
        seen = set()
        for _, kk in sorted(hits):
            if kk not in seen:
                seen.add(kk); bm.append(kk)

    if mode == "vector":
        order = vec
    elif mode == "bm25":
        order = bm
    else:  # fusión RRF ponderada
        score = {}
        for lst, wt in ((vec, w), (bm, 1 - w)):
            for r, kk in enumerate(lst):
                score[kk] = score.get(kk, 0) + wt / (60 + r)
        order = sorted(score, key=lambda kk: -score[kk])

    # diversidad: como mucho PER_FILE trozos de un mismo libro/archivo; si no hay bastante variedad, se rellena
    fid_of = {iid: fid for iid, fid, *_ in rows}
    per_file = per_file or PER_FILE
    picked, extra, count = [], [], {}
    for kk in order:
        f = fid_of[best[kk][1]]
        if count.get(f, 0) < per_file:
            picked.append(kk); count[f] = count.get(f, 0) + 1
        else:
            extra.append(kk)
        if len(picked) >= k:
            break
    picked += extra[:k - len(picked)]

    bmset, res = set(bm), []
    for kk in picked:
        s, iid = best[kk]
        fid, t, text = C.execute("SELECT file_id, t, text FROM items WHERE id=?", (iid,)).fetchone()
        dev, path, name, kd, coll, cat, meta = C.execute(
            "SELECT device,path,name,kind,collection,category,meta FROM files WHERE id=?", (fid,)).fetchone()
        r = {"name": name, "path": path, "device": dev, "kind": kd, "collection": coll, "sim": round(s, 3),
             "bm25": kk in bmset, "category": cat}
        if kd == "texto":
            r.update(text=text, part=t, title=json.loads(meta or "{}").get("titulo"))
        else:
            r.update(t=t, thumb=f"/api/thumb/{iid}")
        res.append(r)
    return res


# ---------------------------------------------------------------- preguntas
SYSTEM = """Eres un asistente que responde ÚNICAMENTE con la información de las FUENTES que se te dan.
Reglas:
- Usa solo las fuentes. No añadas conocimiento propio ni inventes datos, cifras o rangos.
- Cita las fuentes que uses con su número entre corchetes, por ejemplo [1] o [2][3].
- SOLO si las fuentes no permiten responder nada de la pregunta, di: "No tengo esa información en {colls}."
  y menciona brevemente qué temas sí aparecen. Si has podido responder, NO añadas esa frase.
- Responde en español, claro y directo."""


KAG_RULES = """
- Si los HECHOS DEL GRAFO responden a la pregunta (aunque sea en parte), NO digas «No tengo esa información»:
  responde con ellos. Si falta algún dato, dilo al final, en una frase.
- Los hechos [FICHA MAESTRA] son la referencia principal para rangos: básate en ellos. Los [píldora] son
  secundarios; si difieren («⚠ difiere de la ficha maestra»), menciónalo brevemente y explica por la nota si se puede.
  La ficha está marcada «a verificar»: no la presentes como verdad absoluta.
- Para números (rangos, umbrales, si un valor está dentro o fuera) usa los HECHOS DEL GRAFO y cítalos como [G1], [G2]…
  Los «→ FUERA / DENTRO / RIESGO» ya están calculados: úsalos tal cual.
- Los marcados [UMBRAL DE RIESGO] son zonas de peligro, no rangos ideales. Los [variación/dosis] no son rangos.
- Si un hecho tiene «⚠ rangos distintos», dilo: explica que las píldoras no coinciden y por qué puede ser (notas).
- Si el grafo da hechos de especies distintas, no los mezcles: di de qué especie es cada uno."""


RERANK_PATH = os.environ.get("RERANK_MODEL", os.path.expanduser("~/modelos/bge-reranker-v2-m3"))
_RR, _RR_LOCK = None, threading.Lock()


def rerank(q, hits):
    """Cross-encoder (bge-reranker-v2-m3, MLX 8 bits): lee pregunta + texto juntos y reordena."""
    global _RR
    with _RR_LOCK:
        if _RR is None:
            import reranker_mlx
            _RR = (reranker_mlx,) + reranker_mlx.load(RERANK_PATH)
        mod, m, tok = _RR
        scores = []
        for i in range(0, len(hits), 8):
            scores += mod.score(m, tok, q, [h["text"] for h in hits[i:i + 8]])
    for h, s in zip(hits, scores):
        h["rerank"] = round(1 / (1 + float(np.exp(-s))), 3)
    if os.environ.get("RERANK_FUSION", "1") == "0":  # modo antiguo: el reranker decide solo
        return sorted(hits, key=lambda h: -h["rerank"])
    # Fusión RRF: posición en la búsqueda híbrida + posición del reranker. Así un error del reranker (puntúa por
    # tema, no por respuesta) no puede echar del top una fuente que la búsqueda tenía bien colocada.
    rr_pos = {id(h): i for i, h in enumerate(sorted(hits, key=lambda h: -h["rerank"]))}
    for i, h in enumerate(hits):
        h["fused"] = 1 / (60 + i) + 1 / (60 + rr_pos[id(h)])
    return sorted(hits, key=lambda h: -h["fused"])


def ask(q, model, colls=None, k=6, min_sim=0.55, mode="hybrid", w=0.5, cats=None, rr=True, cand=30):
    t0 = time.time()
    hits = search(q, k=max(cand, k) if rr else k, kinds={"texto"}, colls=colls, mode=mode, min_sim=min_sim,
                  w=w, cats=cats)
    if rr and hits:
        hits = rerank(q, hits)[:k]
    where = ", ".join(sorted(colls)) if colls else "las colecciones"
    if not hits:
        return {"answer": f"No tengo información sobre eso en {where}: ninguna unidad supera la similitud mínima "
                          f"({min_sim:.2f}).", "sources": [], "model": None, "secs": round(time.time() - t0, 1)}
    ctx = "\n\n".join(f"[{i}] ({h['collection']} · {h.get('title') or Path(h['name']).stem})\n{h['text']}"
                      for i, h in enumerate(hits, 1))
    msgs = [{"role": "system", "content": SYSTEM.replace("{colls}", where)},
            {"role": "user", "content": f"FUENTES:\n{ctx}\n\nPREGUNTA: {q}"}]
    r = post("/v1/chat/completions", {"model": str(MODELS_DIR / model), "messages": msgs,
                                      "max_tokens": 4000, "temperature": 0.2}, timeout=900)
    m = r["choices"][0]["message"]
    return {"answer": (m.get("content") or "").strip(), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
            "sources": hits, "model": model, "secs": round(time.time() - t0, 1)}


OMLX = os.environ.get("OMLX_URL", "http://127.0.0.1:8000")


# ---------------------------------------------------------------- biblioteca (alambique, destilar.py)
JOB = {"proc": None, "ids": [], "modelo": None, "inicio": None}
JOB_LOG = HERE / "logs" / "destilar_web.log"


def biblioteca(coll="Finanzas"):
    import destilar
    C.execute("""CREATE TABLE IF NOT EXISTS destilado(file_id INTEGER, nivel TEXT, orden INTEGER, capitulo TEXT,
                 texto TEXT, modelo TEXT, citas_ok INTEGER, citas_mal INTEGER, fecha TEXT,
                 PRIMARY KEY(file_id, nivel, orden))""")
    libros = []
    for fid, tit, aut, fmt, n in C.execute(
            """SELECT f.id, coalesce(json_extract(f.meta,'$.titulo'), f.name), json_extract(f.meta,'$.autor'),
                      json_extract(f.meta,'$.formato'), COUNT(i.id) FROM files f JOIN items i ON i.file_id=f.id
               WHERE f.collection=? AND f.kind='texto' AND coalesce(f.category,'') NOT IN ('Glosario','Manual')
               GROUP BY f.id ORDER BY 2""", (coll,)).fetchall():
        caps = C.execute("SELECT COUNT(*) FROM destilado WHERE file_id=? AND nivel='cap'", (fid,)).fetchone()[0]
        lib = C.execute("SELECT modelo, citas_ok, citas_mal, fecha FROM destilado WHERE file_id=? AND nivel='libro'",
                        (fid,)).fetchone()
        libros.append({"id": fid, "titulo": tit, "autor": aut, "formato": fmt or "epub", "trozos": n,
                       "bloques": len(destilar.chapters(C, fid)), "caps_hechos": caps,
                       "hecho": bool(lib), "modelo": lib[0] if lib else None,
                       "citas_ok": lib[1] if lib else None, "citas_mal": lib[2] if lib else None,
                       "fecha": lib[3] if lib else None})
    running = JOB["proc"] is not None and JOB["proc"].poll() is None
    log = JOB_LOG.read_text()[-4000:] if JOB_LOG.exists() else ""
    try:
        key = (Path.home() / ".omlx_key").read_text().strip()
        req = urllib.request.Request(OMLX + "/v1/models", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=5) as r:
            ms = [m["id"] for m in json.load(r)["data"]]
        ms = [m for m in ms if not re.search(r"embed|rerank|ocr|bge|gliner|xlm|sam3|docling|VL|vl-|d3-|D3-|MarkItDown|"
                                             r"CNMV|vllm|omni|350M|M3|MiniCPM-V", m, re.I)]
    except Exception:
        ms = []
    return {"libros": libros, "modelos": ms, "por_defecto": "Ornith_1.5_35B_A3B_Abliterated_MLX_4bit",
            "trabajando": running, "job": {k: JOB[k] for k in ("ids", "modelo", "inicio")}, "log": log}


def destilar_start(ids, modelo):
    import subprocess
    if JOB["proc"] is not None and JOB["proc"].poll() is None:
        return {"ok": False, "error": "Ya hay un destilado en marcha; espera a que acabe o páralo."}
    if not ids:
        return {"ok": False, "error": "Elige al menos un libro."}
    log = open(JOB_LOG, "w")
    JOB.update(proc=subprocess.Popen([sys.executable, "-u", str(HERE / "destilar.py"), "--ids",
                                      ",".join(map(str, ids)), "--modelo", modelo],
                                     cwd=HERE, stdout=log, stderr=subprocess.STDOUT),
               ids=ids, modelo=modelo, inicio=time.strftime("%H:%M"))
    return {"ok": True}


def destilar_stop():
    if JOB["proc"] is not None and JOB["proc"].poll() is None:
        JOB["proc"].terminate()
    return {"ok": True}


def glosario(fid=None, coll="Finanzas"):
    """Diccionario: lista de conceptos (categoría Glosario) o un concepto con su definición y qué dicen tus libros."""
    if not fid:
        return [{"id": i, "titulo": tt} for i, tt in C.execute(
            """SELECT id, coalesce(json_extract(meta,'$.titulo'), name) FROM files
               WHERE collection=? AND category='Glosario' ORDER BY 2 COLLATE NOCASE""", (coll,))]
    tit, meta = C.execute("SELECT coalesce(json_extract(meta,'$.titulo'), name), meta FROM files WHERE id=?",
                          (fid,)).fetchone()
    texto = "\n\n".join(r[0] for r in C.execute("SELECT text FROM items WHERE file_id=? ORDER BY t", (fid,)))
    libros = [h for h in search(re.sub(r"\s*\(.*?\)", "", tit) + " " + " ".join(re.findall(r"\((.*?)\)", tit)),
                                k=40, colls=[coll], per_file=1) if h.get("category") not in ("Glosario", "Manual")][:6]
    try:
        ficha = C.execute("SELECT texto, modelo FROM manual WHERE file_id=?", (fid,)).fetchone()
    except sqlite3.OperationalError:
        ficha = None
    return {"titulo": tit, "fuente": json.loads(meta or "{}").get("fuente", ""), "texto": texto, "libros": libros,
            "ficha": ficha[0] if ficha else None, "modelo": ficha[1] if ficha else None}


def destilado(fid):
    lib = C.execute("SELECT texto, modelo, citas_ok, citas_mal, fecha FROM destilado WHERE file_id=? AND nivel='libro'",
                    (fid,)).fetchone()
    caps = C.execute("SELECT capitulo, texto, citas_ok, citas_mal FROM destilado WHERE file_id=? AND nivel='cap' "
                     "ORDER BY orden", (fid,)).fetchall()
    tit = C.execute("SELECT coalesce(json_extract(meta,'$.titulo'), name), json_extract(meta,'$.autor') FROM files "
                    "WHERE id=?", (fid,)).fetchone()
    return {"titulo": tit[0], "autor": tit[1], "ficha": lib[0] if lib else None, "modelo": lib[1] if lib else None,
            "citas_ok": lib[2] if lib else None, "citas_mal": lib[3] if lib else None, "fecha": lib[4] if lib else None,
            "capitulos": [{"capitulo": c, "texto": t, "ok": o, "mal": m} for c, t, o, m in caps]}


def llm_target(motor, model):
    """(url, cabeceras, id del modelo). Nativ: ruta completa. oMLX: nombre de carpeta + clave de ~/.omlx_key."""
    if motor == "omlx":
        key = (Path.home() / ".omlx_key").read_text().strip()
        return OMLX, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, model
    return NATIV, {"Content-Type": "application/json"}, str(MODELS_DIR / model)


def cag_units(colls, cats):
    """CAG: TODAS las unidades de texto de las colecciones/categorías elegidas, siempre en el mismo orden
    (mismo prefijo en cada pregunta, para que el motor pueda reutilizar la caché)."""
    sql = ("SELECT i.text, i.t, f.name, f.path, f.device, f.collection, f.category, f.meta FROM items i "
           "JOIN files f ON i.file_id = f.id WHERE f.kind = 'texto'")
    res = []
    for text, t, name, path, dev, coll, cat, meta in C.execute(sql + " ORDER BY f.collection, f.category, f.name, i.t"):
        if (colls and coll not in colls) or (cats and cat and cat not in cats):
            continue
        res.append({"name": name, "path": path, "device": dev, "kind": "texto", "collection": coll, "sim": 1.0,
                    "bm25": False, "category": cat, "text": text, "part": t,
                    "title": json.loads(meta or "{}").get("titulo")})
    return res


def ask_stream(out, q, model, colls=None, k=6, min_sim=0.55, mode="hybrid", w=0.5, cats=None, rr=True, cand=30,
               metodo="rag", max_chars=120000, motor="nativ", think=True, history=None, per_file=None, effort=None):
    """Igual que ask(), pero va escribiendo líneas JSON: sources, luego trozos (r = razonamiento, c = texto), done."""
    t0 = time.time()
    emit = lambda o: (out.write((json.dumps(o, ensure_ascii=False) + "\n").encode()), out.flush())
    if metodo == "cagtop":
        # Búsqueda (híbrida + reranker) y las N mejores al contexto, ordenadas por nombre: si la siguiente
        # pregunta trae las mismas unidades, el prefijo es idéntico y el motor reutiliza la caché.
        hits = search(q, k=max(cand, k), kinds={"texto"}, colls=colls, mode=mode, min_sim=min_sim, w=w, cats=cats,
                      per_file=per_file)
        if rr and hits:
            hits = rerank(q, hits)
        hits = sorted(hits[:cand], key=lambda h: (h["name"], h.get("part") or 0))
    elif metodo == "cag":
        hits = cag_units(colls, cats)
        total = sum(len(h["text"]) for h in hits)
        if total > max_chars:
            emit({"type": "sources", "sources": [], "secs": 0})
            emit({"type": "c", "t": f"CAG: lo elegido ocupa {total // 1000}k caracteres (~{total // 4000}k tokens, {len(hits)} "
                                    f"unidades) y el máximo está en {max_chars // 1000}k caracteres. Marca menos "
                                    f"categorías o sube «Máx. contexto»."})
            return emit({"type": "done", "secs": 0, "model": None})
    else:  # rag y kag
        hits = search(q, k=max(cand, k) if rr else k, kinds={"texto"}, colls=colls, mode=mode, min_sim=min_sim,
                      w=w, cats=cats, per_file=per_file)
        if rr and hits:
            hits = rerank(q, hits)[:k]
    facts = []
    if metodo == "kag":
        import grafo
        facts = kg_query(q, colls)
        emit({"type": "graph", "facts": facts})
    where = ", ".join(sorted(colls)) if colls else "las colecciones"
    # Chat: los turnos anteriores (pregunta, respuesta y las fuentes que se añadieron en cada uno) se vuelven a
    # mandar igual y en el mismo orden; así el prefijo no cambia y oMLX reutiliza la caché. Solo se añaden las
    # fuentes nuevas, numeradas a continuación de las que el modelo ya ha leído.
    hlab = lambda h: f"({h['collection']} · {h.get('title') or Path(h['name']).stem})\n{h['text']}"
    hkey = lambda h: (h["name"], h.get("part"))
    msgs, known, n = [{"role": "system", "content": SYSTEM.replace("{colls}", where)}], set(), 0
    for turn in history or []:
        blk = []
        for h in turn.get("sources") or []:
            n += 1; known.add(hkey(h)); blk.append(f"[{n}] {hlab(h)}")
        msgs.append({"role": "user", "content": (f"FUENTES NUEVAS:\n" + "\n\n".join(blk) + "\n\n" if blk else "")
                     + f"PREGUNTA: {turn['q']}"})
        msgs.append({"role": "assistant", "content": turn.get("a") or ""})
    new = [h for h in hits if hkey(h) not in known]
    for h in new:
        n += 1; h["n"] = n
    emit({"type": "sources", "sources": new, "secs": round(time.time() - t0, 1), "already": len(hits) - len(new)})
    if not hits and not history and not facts:
        emit({"type": "c", "t": f"No tengo información sobre eso en {where}: ninguna unidad supera la similitud "
                                f"mínima ({min_sim:.2f})."})
        return emit({"type": "done", "secs": round(time.time() - t0, 1), "model": None})
    blk = [f"[{h['n']}] {hlab(h)}" for h in new]
    gtxt = ""
    if facts:
        gtxt = ("HECHOS DEL GRAFO (sacados de las tablas de rangos de las píldoras; las comparaciones → ya las ha "
                "calculado el programa y son EXACTAS: no las recalcules ni las contradigas):\n"
                + grafo.as_text(facts) + "\n\n")
        msgs[0]["content"] += KAG_RULES
    msgs.append({"role": "user", "content": gtxt + (f"FUENTES NUEVAS:\n" + "\n\n".join(blk) + "\n\n" if blk else "")
                 + f"PREGUNTA: {q}"})
    url, hdr, mid = llm_target(motor, model)
    body = {"model": mid, "messages": msgs, "max_tokens": 4000, "temperature": 0.2, "stream": True}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    elif effort:  # low | medium | high: campo estándar que entienden oMLX y Nativ
        body["reasoning_effort"] = effort
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), hdr)
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ch = json.loads(data)["choices"][0]
            except Exception:
                continue
            d = ch.get("delta") or ch.get("message") or {}
            if d.get("reasoning_content") or d.get("reasoning"):
                emit({"type": "r", "t": d.get("reasoning_content") or d.get("reasoning")})
            if d.get("content"):
                emit({"type": "c", "t": d["content"]})
    emit({"type": "done", "secs": round(time.time() - t0, 1), "model": f"{model} ({motor})"})


# ---------------------------------------------------------------- kit para el portátil
INDEXAR_COMMAND = """#!/bin/bash
# Doble clic: eliges una carpeta y una colección, y se indexa en el buscador del Mac mini.
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
SERVER="http://{host}"
DIR=$(osascript -e 'POSIX path of (choose folder with prompt "¿Qué carpeta quieres añadir al buscador?")') || exit 0
COL=$(osascript -e 'text returned of (display dialog "¿En qué colección? (Gambas, Finanzas, IA, Filosofía, Ficción…)\\nDéjalo vacío para fotos y vídeos." default answer "")') || exit 0
if ! command -v ffmpeg >/dev/null; then
  echo "Aviso: falta ffmpeg (brew install ffmpeg). Sin él solo se indexan textos."
fi
if [ -n "$COL" ]; then python3 indexer.py "$DIR" --server "$SERVER" --collection "$COL"
else python3 indexer.py "$DIR" --server "$SERVER"; fi
read -p "Terminado. Pulsa Enter para cerrar."
"""


def kit_zip(host):
    """Kit para el portátil, generado al vuelo para que siempre lleve el indexer.py actual."""
    url = f"http://{host}/"
    webloc = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
              '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0"><dict><key>URL</key>'
              f'<string>{url}</string></dict></plist>\n')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name, data, exe=False):
            zi = zipfile.ZipInfo("Buscador/" + name)
            zi.external_attr = ((0o755 if exe else 0o644) | 0o100000) << 16
            z.writestr(zi, data)
        add("Abrir buscador.webloc", webloc)
        add("Indexar una carpeta.command", INDEXAR_COMMAND.replace("{host}", host), exe=True)
        add("indexer.py", (HERE / "indexer.py").read_text())
    return buf.getvalue()


# ---------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if ctype.startswith(("text/html", "application/json")):  # que el navegador no enseñe versiones viejas
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        lst = lambda key: set(filter(None, qs.get(key, "").split("|"))) or None
        try:
            if u.path == "/":
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/descargas/kit_portatil.zip":
                return self.send(200, kit_zip(self.headers.get("Host", f"localhost:{PORT}")), "application/zip")
            if u.path == "/api/search":
                return self.send(200, search(qs.get("q", ""), int(qs.get("k", 24)), lst("kinds"), lst("colls"),
                                             qs.get("device") or None, qs.get("mode", "hybrid"),
                                             float(qs.get("min_sim", 0)), float(qs.get("w", 0.5)), lst("cats"),
                                             int(qs.get("per_file") or 0) or None))
            if u.path.startswith("/api/thumb/"):
                r = C.execute("SELECT thumb FROM items WHERE id=?", (int(u.path.rsplit("/", 1)[1]),)).fetchone()
                return self.send(200, r[0], "image/jpeg") if r and r[0] else self.send(404, {"error": "no"})
            if u.path == "/biblioteca":
                return self.send(200, (HERE / "biblioteca.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/biblioteca":
                with LOCK:
                    return self.send(200, biblioteca(qs.get("coll", "Finanzas")))
            if u.path == "/diccionario":
                return self.send(200, (HERE / "diccionario.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/glosario":
                with LOCK:
                    return self.send(200, glosario(int(qs.get("id", 0)) or None))
            if u.path == "/api/destilado":
                with LOCK:
                    return self.send(200, destilado(int(qs.get("id", 0))))
            if u.path == "/grafo":
                return self.send(200, (HERE / "grafo.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/grafo":
                import entidades
                with LOCK:
                    return self.send(200, entidades.grafo(C, qs.get("coll", "Finanzas")))
            if u.path == "/api/entidad":
                import entidades
                with LOCK:
                    f = entidades.ficha_web(C, qs.get("nombre", ""), qs.get("coll", "Finanzas"))
                return self.send(200, f) if f else self.send(404, {"error": "no existe"})
            if u.path == "/api/known":
                rows = C.execute("SELECT path, mtime FROM files WHERE device=?", (qs.get("device"),)).fetchall()
                return self.send(200, dict(rows))
            if u.path == "/api/models":
                return self.send(200, chat_models())
            if u.path == "/api/stats":
                f = C.execute("SELECT device, kind, COUNT(*) FROM files GROUP BY device, kind").fetchall()
                cl = C.execute("""SELECT f.collection, COUNT(DISTINCT f.id), COUNT(i.id) FROM files f
                                  JOIN items i ON i.file_id=f.id GROUP BY f.collection""").fetchall()
                n = C.execute("SELECT COUNT(*) FROM items").fetchone()[0]
                ct = C.execute("""SELECT collection, category, COUNT(*) FROM files WHERE category IS NOT NULL
                                  GROUP BY collection, category ORDER BY COUNT(*) DESC""").fetchall()
                return self.send(200, {"files": f, "collections": cl, "categories": ct, "units": n,
                                       "model": Path(MODEL).name})
            self.send(404, {"error": "not found"})
        except Exception as e:
            self.send(500, {"error": str(e)})

    def do_POST(self):
        try:
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/ingest":
                return self.send(200, ingest(d))
            if self.path == "/api/destilar":
                return self.send(200, destilar_start([int(x) for x in d.get("ids", [])],
                                                     d.get("modelo") or "Ornith_1.5_35B_A3B_Abliterated_MLX_4bit"))
            if self.path == "/api/destilar_parar":
                return self.send(200, destilar_stop())
            if self.path == "/api/ask_stream":
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    ask_stream(self.wfile, d["q"], d["model"], set(d.get("colls") or []) or None, int(d.get("k", 6)),
                               float(d.get("min_sim", 0.55)), d.get("mode", "hybrid"), float(d.get("w", 0.5)),
                               set(d.get("cats") or []) or None, bool(d.get("rerank", False)), int(d.get("cand", 30)),
                               d.get("metodo", "rag"), int(d.get("max_chars", 120000)), d.get("motor", "nativ"), bool(d.get("think", True)), d.get("history"),
                               int(d.get("per_file") or 0) or None, d.get("effort") or None)
                except Exception as e:
                    self.wfile.write((json.dumps({"type": "error", "t": str(e)}) + "\n").encode())
                return
            if self.path == "/api/ask":
                return self.send(200, ask(d["q"], d["model"], set(d.get("colls") or []) or None,
                                          int(d.get("k", 6)), float(d.get("min_sim", 0.55)),
                                          d.get("mode", "hybrid"), float(d.get("w", 0.5)),
                                          set(d.get("cats") or []) or None,
                                          bool(d.get("rerank", False)), int(d.get("cand", 30))))
            self.send(404, {"error": "not found"})
        except Exception as e:
            self.send(500, {"error": str(e)})


if __name__ == "__main__":
    # El índice de nombres solo lleva el nombre del archivo (la ruta metía ruido: "gambas" en todas).
    C.execute("DELETE FROM names")
    C.executemany("INSERT INTO names(name,file_id) VALUES(?,?)",
                  [(name_words(n), i) for i, n in C.execute("SELECT id, name FROM files").fetchall()])
    C.commit()
    import grafo
    print(f"Grafo (KAG): {grafo.build(C)} hechos")
    print(f"RAG en http://0.0.0.0:{PORT}  (modelo: {Path(MODEL).name})")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()

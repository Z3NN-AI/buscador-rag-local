#!/usr/bin/env python3
"""Alambique: saca la esencia de un libro ya indexado, con un LLM local (oMLX, por defecto Ornith 35B A3B).

1) Por capítulo: ideas clave (con cita literal corta), reglas/fórmulas, ejemplo principal, cuánto es «relleno».
   Python COMPRUEBA cada cita contra el texto original y marca las que no aparecen.
2) Por libro: ficha de esencia (tesis, claves, reglas, qué aporta de nuevo, densidad de ideas, para quién).

Se guarda en rag.sqlite (tabla `destilado`) y en $DESTILADO_DIR (por defecto ~/finanzas_destilado)/<libro>.md.
Se puede cortar y relanzar: los capítulos ya hechos no se repiten.

  python3 destilar.py --lista                     # libros de la colección
  python3 destilar.py greenblatt                  # uno o varios libros (trozo del título o del archivo)
  python3 destilar.py "pequeño libro que" marks --modelo Qwen3.8_27B_AWQ_4.85bpw
"""
import argparse, json, os, re, sqlite3, sys, time, unicodedata, urllib.request
from pathlib import Path

DB = Path(__file__).parent / "datos" / "rag.sqlite"
KEY = (Path.home() / ".omlx_key").read_text().strip()
URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "Ornith_1.5_35B_A3B_Abliterated_MLX_4bit"
OUT = Path(os.environ.get("DESTILADO_DIR", Path.home() / "finanzas_destilado"))
MAX_IN = 28000  # caracteres por llamada (~7k tokens); capítulos más largos se parten

P_CAP = """Eres un lector experto en inversión. Destila este fragmento del libro «{libro}» ({cap}).
Responde SOLO con este formato en Markdown, en español, sin introducciones:

### Ideas clave
- <idea en una frase> — «<cita literal corta, máx. 25 palabras, copiada EXACTA del texto>»
(entre 0 y 5 ideas; solo ideas de verdad, no anécdotas. Si no hay ninguna nueva, escribe «- (ninguna)»)

### Reglas, criterios o fórmulas
- <regla/fórmula concreta tal como la da el autor, con números si los hay> (o «- (ninguna)»)

### Ejemplo principal
<una línea: el caso o historia que usa para ilustrarlo, o «(ninguno)»>

### Relleno
<un número del 0 al 100: % del fragmento que es ilustración, anécdota o repetición, no idea nueva>

TEXTO:
{texto}"""

P_LIBRO = """Eres un lector experto en inversión. Abajo tienes las notas por capítulo del libro «{libro}» de {autor}.
Escribe su FICHA DE ESENCIA en Markdown, en español, sin introducciones, con este formato:

## Tesis central
<2-3 frases>

## Las claves (lo que hay que quedarse)
1. ... (de 5 a 10, ordenadas por importancia; cada una con el capítulo de donde sale entre paréntesis)

## Reglas y fórmulas concretas
- ... (solo las que da el autor; si no da ninguna, dilo)

## Qué aporta de distinto
<qué enfoque o idea tiene este libro que no es lo típico de la inversión en valor/dividendos>

## Densidad
<cuántas páginas ocuparían las ideas de verdad, y qué parte del libro es ilustración/anécdota/repetición>

## Para quién y cuándo leerlo
<1-2 frases>

NOTAS POR CAPÍTULO:
{notas}"""


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def llm(prompt, model, max_tokens=1800):
    body = {"model": model, "temperature": 0.2, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        t = json.load(r)["choices"][0]["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


def check_quotes(nota, original):
    """Marca con ✓ las citas que están en el original y con ⚠ las que no (el LLM se las ha inventado o cambiado)."""
    orig = norm(original)
    ok = bad = 0
    def mark(m):
        nonlocal ok, bad
        q = norm(m.group(1))
        words = q.split()
        found = q in orig or (len(words) >= 6 and " ".join(words[:6]) in orig and " ".join(words[-4:]) in orig)
        ok, bad = ok + found, bad + (not found)
        return f"«{m.group(1)}» {'✓' if found else '⚠ cita no encontrada'}"
    return re.sub(r"«([^»]{8,400})»", mark, nota), ok, bad


def chapters(C, fid):
    """[(capítulo, texto)] en orden, reagrupando los trozos por la cabecera [Libro — Capítulo (k/n)]."""
    caps = []
    for (text,) in C.execute("SELECT text FROM items WHERE file_id=? ORDER BY t", (fid,)):
        m = re.match(r"\[(.*?)\]\s*", text)
        head = m.group(1) if m else ""
        cap = re.sub(r"\s*\(\d+/\d+\)$", "", head.split(" — ", 1)[1] if " — " in head else head)
        if re.match(r"pág\. ", cap):  # PDF: agrupar de 10 en 10 páginas
            n = int(re.findall(r"\d+", cap)[0])
            cap = f"págs. {(n - 1) // 10 * 10 + 1}–{(n - 1) // 10 * 10 + 10}"
        body = text[m.end():] if m else text
        if caps and caps[-1][0] == cap:
            caps[-1][1].append(body)
        else:
            caps.append((cap, [body]))
    return [(c, "\n\n".join(b)) for c, b in caps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("libros", nargs="*", help="trozos del título o del nombre de archivo")
    ap.add_argument("--lista", action="store_true")
    ap.add_argument("--ids", default="", help="ids de archivo separados por comas (lo usa la web)")
    ap.add_argument("--coll", default="Finanzas")
    ap.add_argument("--modelo", default=MODEL)
    ap.add_argument("--rehacer", action="store_true", help="repite también los capítulos ya hechos")
    a = ap.parse_args()
    C = sqlite3.connect(DB)
    C.execute("""CREATE TABLE IF NOT EXISTS destilado(file_id INTEGER, nivel TEXT, orden INTEGER, capitulo TEXT,
                 texto TEXT, modelo TEXT, citas_ok INTEGER, citas_mal INTEGER, fecha TEXT,
                 PRIMARY KEY(file_id, nivel, orden))""")
    books = C.execute("""SELECT f.id, f.name, coalesce(json_extract(f.meta,'$.titulo'), f.name),
                         coalesce(json_extract(f.meta,'$.autor'), '?'), COUNT(i.id) FROM files f
                         JOIN items i ON i.file_id=f.id WHERE f.collection=? AND f.kind='texto' AND coalesce(f.category,'') NOT IN ('Glosario','Manual')
                         GROUP BY f.id ORDER BY 3""", (a.coll,)).fetchall()
    if a.ids:
        want = {int(x) for x in a.ids.split(",") if x.strip()}
        a.libros = ["(ids)"]
    if a.lista or not a.libros:
        hechos = {r[0] for r in C.execute("SELECT file_id FROM destilado WHERE nivel='libro'")}
        for fid, name, tit, aut, n in books:
            print(f"{'✔' if fid in hechos else ' '} {n:5d} trozos  {tit[:70]}  ({aut[:30]})")
        return
    sel = [b for b in books if b[0] in want] if a.ids else \
        [b for b in books if any(norm(x) in norm(b[1]) or norm(x) in norm(b[2]) for x in a.libros)]
    if not sel:
        sys.exit("Ningún libro coincide. Mira la lista con --lista")
    OUT.mkdir(parents=True, exist_ok=True)
    for fid, name, tit, aut, n in sel:
        t0 = time.time()
        caps = chapters(C, fid)
        print(f"\n== {tit} ({aut}) — {len(caps)} capítulos/bloques", flush=True)
        notas, tok, tbad = [], 0, 0
        for k, (cap, text) in enumerate(caps):
            row = C.execute("SELECT texto, citas_ok, citas_mal FROM destilado WHERE file_id=? AND nivel='cap' AND orden=?",
                            (fid, k)).fetchone()
            if row and not a.rehacer:
                notas.append((cap, row[0])); tok += row[1]; tbad += row[2]; continue
            if len(text) < 400:
                continue
            parts = [text[i:i + MAX_IN] for i in range(0, len(text), MAX_IN)]
            outs = []
            for j, part in enumerate(parts):
                label = cap + (f" (parte {j + 1}/{len(parts)})" if len(parts) > 1 else "")
                outs.append(llm(P_CAP.format(libro=tit, cap=label, texto=part), a.modelo))
            nota, ok, bad = check_quotes("\n\n".join(outs), text)
            C.execute("INSERT OR REPLACE INTO destilado VALUES(?,?,?,?,?,?,?,?,datetime('now'))",
                      (fid, "cap", k, cap, nota, a.modelo, ok, bad))
            C.commit()
            notas.append((cap, nota)); tok += ok; tbad += bad
            print(f"  [{k + 1}/{len(caps)}] {cap[:60]}: citas {ok}✓ {bad}⚠  ({time.time() - t0:.0f} s)", flush=True)
        # ficha del libro (si las notas no caben, solo ideas y reglas)
        txt = "\n\n".join(f"#### {c}\n{n}" for c, n in notas)
        if len(txt) > 60000:
            txt = "\n\n".join(f"#### {c}\n" + re.split(r"### Ejemplo principal", n)[0] for c, n in notas)[:60000]
        ficha = llm(P_LIBRO.format(libro=tit, autor=aut, notas=txt), a.modelo, max_tokens=3000)
        C.execute("INSERT OR REPLACE INTO destilado VALUES(?,?,?,?,?,?,?,?,datetime('now'))",
                  (fid, "libro", 0, None, ficha, a.modelo, tok, tbad))
        C.commit()
        rel = [int(m) for _, n in notas for m in re.findall(r"### Relleno\s*\n\s*(\d+)", n)]
        md = (f"# {tit}\n*{aut}* · destilado con {a.modelo} · citas comprobadas: {tok}✓ {tbad}⚠"
              + (f" · relleno medio por capítulo: {sum(rel) // len(rel)} %" if rel else "")
              + f"\n\n{ficha}\n\n---\n\n# Notas por capítulo\n\n"
              + "\n\n".join(f"## {c}\n{n}" for c, n in notas))
        dst = OUT / (re.sub(r"[^\w\- ]+", "", tit)[:90].strip() + ".md")
        dst.write_text(md)
        print(f"  → {dst}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

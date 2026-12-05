#!/usr/bin/env python3
"""Páginas de entidad (estilo «backlinks» de Obsidian), sin LLM.

Cada entidad (concepto o autor) tiene sinónimos; se buscan en el texto de cada trozo de una colección y se guarda
qué trozo menciona qué. Tablas en rag.sqlite: ent(id, coll, nombre, tipo), ent_men(ent_id, item_id, n).

  python3 entidades.py                       # construye para Finanzas y enseña el resumen
  python3 entidades.py "margen de seguridad" # ficha: en qué libros/capítulos sale y con quién aparece
"""
import re, sqlite3, sys, unicodedata
from collections import Counter
from pathlib import Path

DB = Path(__file__).parent / "datos" / "rag.sqlite"

# nombre: (tipo, [sinónimos]) — en minúsculas; se comparan sin tildes y por palabras completas
FINANZAS = {
    "margen de seguridad": ("concepto", ["margen de seguridad", "margin of safety"]),
    "valor intrínseco": ("concepto", ["valor intrinseco", "intrinsic value"]),
    "valoración relativa": ("concepto", ["valoracion relativa", "relative valuation", "multiplos comparables"]),
    "descuento de flujos de caja": ("concepto", ["descuento de flujos", "flujos de caja descontados", "dcf",
                                                 "discounted cash flow"]),
    "flujo de caja libre": ("concepto", ["flujo de caja libre", "free cash flow", "fcf"]),
    "coste de capital": ("concepto", ["coste de capital", "costo de capital", "wacc", "cost of capital",
                                      "tasa de descuento"]),
    "PER": ("concepto", ["per", "precio/beneficio", "price to earnings", "p/e", "relacion precio beneficio"]),
    "PEG": ("concepto", ["peg"]),
    "valor contable": ("concepto", ["valor contable", "valor en libros", "book value", "precio valor contable"]),
    "ROE": ("concepto", ["roe", "rentabilidad sobre fondos propios", "rentabilidad sobre el capital",
                         "return on equity"]),
    "ROIC": ("concepto", ["roic", "rentabilidad sobre el capital invertido", "return on invested capital"]),
    "ventaja competitiva": ("concepto", ["ventaja competitiva", "foso", "moat", "competitive advantage"]),
    "dividendos": ("concepto", ["dividendo", "dividendos", "dividend", "dividends"]),
    "rentabilidad por dividendo": ("concepto", ["rentabilidad por dividendo", "dividend yield"]),
    "recompra de acciones": ("concepto", ["recompra de acciones", "recompras", "buyback", "buybacks"]),
    "interés compuesto": ("concepto", ["interes compuesto", "compound interest", "capitalizacion compuesta"]),
    "diversificación": ("concepto", ["diversificacion", "diversificar", "diversification"]),
    "fondos indexados": ("concepto", ["fondo indexado", "fondos indexados", "index fund", "index funds",
                                      "gestion pasiva"]),
    "deuda": ("concepto", ["deuda", "apalancamiento", "endeudamiento", "debt", "leverage"]),
    "Mr. Market": ("concepto", ["mr. market", "senor mercado", "mister market", "señor mercado"]),
    "círculo de competencia": ("concepto", ["circulo de competencia", "circle of competence"]),
    "inversión en valor": ("concepto", ["inversion en valor", "value investing", "inversor en valor"]),
    "especulación": ("concepto", ["especulacion", "especulador", "speculation"]),
    "riesgo": ("concepto", ["riesgo", "risk"]),
    "volatilidad": ("concepto", ["volatilidad", "volatility"]),
    "inflación": ("concepto", ["inflacion", "inflation"]),
    "bonos": ("concepto", ["bono", "bonos", "renta fija", "bond", "bonds"]),
    "ciclos de mercado": ("concepto", ["ciclo de mercado", "ciclos", "burbuja", "burbujas", "bubble"]),
    "fórmula mágica": ("concepto", ["formula magica", "magic formula"]),
    "beneficio por acción": ("concepto", ["beneficio por accion", "bpa", "eps", "earnings per share"]),
    "márgenes": ("concepto", ["margen bruto", "margen operativo", "margen neto", "gross margin",
                              "operating margin"]),
    "balance": ("concepto", ["balance", "balance sheet", "activo corriente", "pasivo corriente"]),
    "cuenta de resultados": ("concepto", ["cuenta de resultados", "income statement", "cuenta de perdidas"]),
    "asignación de activos": ("concepto", ["asignacion de activos", "asset allocation"]),
    "costes y comisiones": ("concepto", ["comisiones", "comision de gestion", "fees", "gastos de gestion"]),
    # autores / inversores
    "Warren Buffett": ("persona", ["buffett", "buffet"]),
    "Charlie Munger": ("persona", ["munger"]),
    "Benjamin Graham": ("persona", ["graham"]),
    "Philip Fisher": ("persona", ["fisher"]),
    "Seth Klarman": ("persona", ["klarman"]),
    "Aswath Damodaran": ("persona", ["damodaran"]),
    "Howard Marks": ("persona", ["howard marks"]),
    "Joel Greenblatt": ("persona", ["greenblatt"]),
    "Peter Lynch": ("persona", ["peter lynch", "lynch"]),
    "John Bogle": ("persona", ["bogle"]),
    "Jeremy Siegel": ("persona", ["siegel"]),
    "Francisco García Paramés": ("persona", ["parames"]),
    "Berkshire Hathaway": ("empresa", ["berkshire"]),
}
COLLS = {"Finanzas": FINANZAS}


def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def patterns(ents):
    out = {}
    for name, (tipo, syns) in ents.items():
        alts = sorted({norm(x) for x in syns}, key=len, reverse=True)
        # «per»/«roe»/«eps»… solo en mayúsculas en el original para no confundir con palabras normales
        out[name] = (tipo, re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a in alts) + r")(?!\w)"))
    return out


SHORT_UPPER = {"PER", "PEG", "ROE", "ROIC", "BPA", "EPS", "FCF", "DCF", "WACC"}


def build(C, coll="Finanzas"):
    C.executescript("""CREATE TABLE IF NOT EXISTS ent(id INTEGER PRIMARY KEY, coll TEXT, nombre TEXT, tipo TEXT);
                       CREATE TABLE IF NOT EXISTS ent_men(ent_id INTEGER, item_id INTEGER, n INTEGER);
                       CREATE INDEX IF NOT EXISTS ent_men_e ON ent_men(ent_id);
                       CREATE INDEX IF NOT EXISTS ent_men_i ON ent_men(item_id);""")
    old = [r[0] for r in C.execute("SELECT id FROM ent WHERE coll=?", (coll,))]
    C.executemany("DELETE FROM ent_men WHERE ent_id=?", [(i,) for i in old])
    C.execute("DELETE FROM ent WHERE coll=?", (coll,))
    pats = patterns(COLLS[coll])
    ids = {n: C.execute("INSERT INTO ent(coll,nombre,tipo) VALUES(?,?,?)", (coll, n, t)).lastrowid
           for n, (t, _) in pats.items()}
    rows = C.execute("SELECT i.id, i.text FROM items i JOIN files f ON f.id=i.file_id "
                     "WHERE f.collection=? AND f.kind='texto'", (coll,)).fetchall()
    men = []
    for iid, text in rows:
        body = re.sub(r"^\[[^\]]*\]\n*", "", text or "")  # sin la cabecera [Libro — Capítulo]
        low = norm(body)
        for name, (tipo, rx) in pats.items():
            hits = rx.findall(low)
            if not hits:
                continue
            if name in ("PER", "PEG", "ROE", "ROIC", "beneficio por acción", "flujo de caja libre",
                        "descuento de flujos de caja", "coste de capital"):
                # siglas: contar solo si en el original aparecen en mayúsculas (evita «per» de «per cápita»)
                short = [h for h in hits if len(h) <= 4]
                if short and len(short) == len(hits) and \
                        not re.search(r"(?<!\w)(" + "|".join(re.escape(h.upper()) for h in set(short)) + r")(?!\w)", body):
                    continue
            men.append((ids[name], iid, len(hits)))
    C.executemany("INSERT INTO ent_men VALUES(?,?,?)", men)
    C.commit()
    return len(rows), len(men)


def ficha(C, nombre, coll="Finanzas", top=12):
    e = C.execute("SELECT id, nombre, tipo FROM ent WHERE coll=? AND lower(nombre)=lower(?)", (coll, nombre)).fetchone()
    if not e:
        return None
    eid = e[0]
    libros = C.execute("""SELECT json_extract(f.meta,'$.titulo'), COUNT(*), SUM(m.n) FROM ent_men m
                          JOIN items i ON i.id=m.item_id JOIN files f ON f.id=i.file_id
                          WHERE m.ent_id=? GROUP BY f.id ORDER BY SUM(m.n) DESC""", (eid,)).fetchall()
    trozos = C.execute("""SELECT i.id, substr(i.text,1,200), m.n FROM ent_men m JOIN items i ON i.id=m.item_id
                          WHERE m.ent_id=? ORDER BY m.n DESC LIMIT ?""", (eid, top)).fetchall()
    co = C.execute("""SELECT e2.nombre, COUNT(*) FROM ent_men a JOIN ent_men b ON a.item_id=b.item_id
                      JOIN ent e2 ON e2.id=b.ent_id WHERE a.ent_id=? AND b.ent_id<>? GROUP BY e2.id
                      ORDER BY COUNT(*) DESC LIMIT 10""", (eid, eid)).fetchall()
    return {"nombre": e[1], "tipo": e[2], "libros": libros, "trozos": trozos, "relacionadas": co}


def ensure(C, coll="Finanzas"):
    t = C.execute("SELECT name FROM sqlite_master WHERE name='ent'").fetchone()
    if not t or not C.execute("SELECT 1 FROM ent WHERE coll=? LIMIT 1", (coll,)).fetchone():
        build(C, coll)


def grafo(C, coll="Finanzas", per_node=4):
    """Nodos (entidades con nº de trozos y libros) y aristas por co-aparición en el mismo trozo.
    Fuerza de la arista = co / sqrt(a·b) (así las entidades genéricas no se lo llevan todo); cada nodo se queda
    con sus per_node aristas más fuertes."""
    ensure(C, coll)
    nodes = C.execute("""SELECT e.id, e.nombre, e.tipo, COUNT(m.item_id), COUNT(DISTINCT i.file_id) FROM ent e
                         JOIN ent_men m ON m.ent_id=e.id JOIN items i ON i.id=m.item_id
                         WHERE e.coll=? GROUP BY e.id""", (coll,)).fetchall()
    size = {n[0]: n[3] for n in nodes}
    co = C.execute("""SELECT a.ent_id, b.ent_id, COUNT(*) FROM ent_men a JOIN ent_men b
                      ON a.item_id=b.item_id AND a.ent_id<b.ent_id
                      WHERE a.ent_id IN (SELECT id FROM ent WHERE coll=?) GROUP BY a.ent_id, b.ent_id""",
                   (coll,)).fetchall()
    best = {}
    for a, b, c in co:
        if a in size and b in size and c >= 2:
            w = c / (size[a] * size[b]) ** 0.5
            for x in (a, b):
                best.setdefault(x, []).append((w, a, b, c))
    keep = {}
    for x, lst in best.items():
        for w, a, b, c in sorted(lst, reverse=True)[:per_node]:
            keep[(a, b)] = (w, c)
    return {"nodes": [{"id": i, "nombre": n, "tipo": t, "trozos": k, "libros": l} for i, n, t, k, l in nodes],
            "edges": [{"a": a, "b": b, "w": round(w, 3), "co": c} for (a, b), (w, c) in keep.items()]}


def ficha_web(C, nombre, coll="Finanzas"):
    ensure(C, coll)
    f = ficha(C, nombre, coll, top=8)
    if not f:
        return None
    trozos = []
    for iid, _, n in f["trozos"]:
        text, name = C.execute("SELECT i.text, f.name FROM items i JOIN files f ON f.id=i.file_id WHERE i.id=?",
                               (iid,)).fetchone()
        trozos.append({"id": iid, "n": n, "text": text[:1200], "name": name})
    return dict(f, trozos=trozos, libros=[{"titulo": t, "trozos": k, "menciones": m} for t, k, m in f["libros"]],
                relacionadas=[{"nombre": n, "co": c} for n, c in f["relacionadas"]])


if __name__ == "__main__":
    C = sqlite3.connect(DB)
    if len(sys.argv) > 1:
        f = ficha(C, " ".join(sys.argv[1:]))
        if not f:
            sys.exit("No existe esa entidad (o falta construir: python3 entidades.py)")
        print(f"== {f['nombre']} ({f['tipo']})\n-- Libros (trozos, menciones):")
        for t, n, m in f["libros"]:
            print(f"   {n:4d} {m:5d}  {t}")
        print("-- Aparece junto a:", ", ".join(f"{n} ({c})" for n, c in f["relacionadas"]))
        print("-- Trozos con más menciones:")
        for iid, t, n in f["trozos"][:6]:
            print(f"   [{iid}] x{n} {t.splitlines()[0][:110]}")
    else:
        n, m = build(C)
        print(f"{n} trozos revisados, {m} menciones")
        for nombre, tipo, ntr, nlib in C.execute(
                """SELECT e.nombre, e.tipo, COUNT(m.item_id), COUNT(DISTINCT i.file_id) FROM ent e
                   LEFT JOIN ent_men m ON m.ent_id=e.id LEFT JOIN items i ON i.id=m.item_id
                   WHERE e.coll='Finanzas' GROUP BY e.id ORDER BY COUNT(m.item_id) DESC"""):
            print(f"  {ntr:5d} trozos  {nlib:2d} libros  {nombre} ({tipo})")

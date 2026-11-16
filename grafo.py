"""KAG: grafo de conocimiento dentro de rag.sqlite (sin Neo4j ni Postgres).

Nodos: especies y parámetros (normalizados).  Aristas/hechos: especie -[parámetro]-> rango (mín, máx, unidad),
cada uno con la píldora de la que sale.  Se construye leyendo las tablas «## Rangos» de las unidades de texto:
SIN LLM, así que no puede inventar nada.

Al preguntar: se detectan especies, parámetros y números en la pregunta; Python compara el número con los rangos
(dentro / fuera, por cuánto) y avisa si dos píldoras dan rangos distintos para lo mismo.
"""
import json, re, unicodedata

# ---------------------------------------------------------------- normalización
def _n(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


# especie canónica -> palabras que la identifican (sin tildes, minúsculas)
SPECIES = {
    "Neocaridina davidi": ["neocaridina", "cherry", "sakura", "fire red", "painted", "blue dream", "blue velvet",
                           "green jade", "yellow", "snow white", "bloody mary", "chocolate", "rili", "carbon rili"],
    "Caridina multidentata (Amano)": ["multidentata", "amano", "yamato", "japonica"],
    "Caridina de Sulawesi": ["sulawesi", "dennerli", "cardinal", "spongicola", "woltereckae", "masapi", "caerulea"],
    "Caridina cantonensis (Cristal, Abeja, Taiwán)": ["cantonensis", "cristal", "crystal", "abeja", "bee", "taiwan",
                                                      "tigre", "tiger", "pinto", "king kong", "panda", "shadow"],
    "Atyopsis / Atya (filtradoras)": ["atyopsis", "atya", "bambu", "camaleon"],
    "Macrobrachium": ["macrobrachium", "langostino"],
    "Palaemonetes (fantasma)": ["palaemonetes", "fantasma"],
}
GENERIC = {"", "gambas", "gamba", "crias", "neocaridina / caridina", "caridina / neocaridina", "acuario maduro",
           "agua ro/di"}

# parámetro canónico -> (expresión regular sobre texto normalizado)
PARAMS = {
    "pH": r"\bph\b",
    "KH": r"\bkh\b|dureza de carbonatos|alcalinidad",
    "GH": r"\bgh\b|dureza general|dureza total",
    "temperatura": r"temperatura|\btemp\b|grados|°c",
    "TDS": r"\btds\b|solidos disueltos",
    "nitratos": r"nitrato|\bno3|no₃",
    "nitritos": r"nitrito|\bno2|no₂",
    "amoníaco": r"amoniaco|amonio|\bnh3|\bnh4",
    "cobre": r"cobre|\bcu\b",
    "salinidad": r"salinidad|\bppt\b",
    "tamaño": r"tamano|longitud|mide|miden",
}
UNIT_EQ = {"mg/l": "ppm", "ppm": "ppm", "°c": "°C", "ºc": "°C", "c": "°C", "dkh": "dKH", "dgh": "dGH"}
# unidad con la que se compara cada parámetro (lo que no encaje no se usa para comparar)
UNITS_OK = {"pH": {"", "ph"}, "KH": {"", "dkh", "°kh", "dh", "°dh", "kh"}, "GH": {"", "dgh", "°gh", "dh", "°dh", "gh"},
            "temperatura": {"°c", "ºc", "c", "grados"}, "TDS": {"ppm", "mg/l", ""},
            "nitratos": {"ppm", "mg/l"}, "nitritos": {"ppm", "mg/l"}, "amoníaco": {"ppm", "mg/l"},
            "cobre": {"ppm", "mg/l"}, "salinidad": {"ppt", "‰", "g/l"}}
CANON_UNIT = {"pH": "", "KH": "dKH", "GH": "dGH", "temperatura": "°C", "TDS": "ppm", "nitratos": "ppm",
              "nitritos": "ppm", "amoníaco": "ppm", "cobre": "ppm", "salinidad": "ppt"}


def check_unit(param, unit, p_raw):
    """(parámetro, unidad) finales.  Si la unidad no cuadra (pH en ppm, temperatura en días…) el hecho se queda
    con su nombre original y no entra en las comparaciones."""
    u = unit.strip().lower()
    if param in UNITS_OK:
        if u in UNITS_OK[param]:
            return param, CANON_UNIT[param]
        return f"{p_raw.strip().lower()} ({unit.strip()})", unit.strip()
    return param, UNIT_EQ.get(u, unit.strip())


def norm_param(raw):
    t = _n(raw)
    for p, rx in PARAMS.items():
        if re.search(rx, t):
            # «cambio de temperatura», «diferencia de temperatura»… no son el rango de temperatura
            if p == "temperatura" and re.search(r"cambio|diferencia|subida|bajada", t):
                return raw.strip().lower()
            return p
    return raw.strip().lower()


def species_in(text):
    t = _n(text)
    return [s for s, words in SPECIES.items() if any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in words)]


def norm_species(raw, context):
    """Devuelve (especie canónica, ambiguo).  «context» = título + especies de la píldora."""
    t = _n(raw).strip()
    found = species_in(raw)
    if len(found) == 1:
        return found[0], False
    if t in GENERIC or len(found) > 1:
        ctx = species_in(context)
        if len(ctx) == 1:
            return ctx[0], False
        return "general", False
    if t.startswith("caridina"):  # «Caridina» a secas: decide la píldora
        ctx = [s for s in species_in(context) if s.startswith("Caridina")]
        if len(ctx) == 1:
            return ctx[0], False
        return "Caridina (sin especificar)", True
    return raw.strip(), False  # peces, plantas… se quedan tal cual


CAMBIO = re.compile(r"unidades|por semana|por dia|por cada|aumento|subida|bajada|reduccion|cambio|gradual|dosis|"
                    r"por litro|/\d+ ?l\b|cucharad|gotas|ml\b", re.I)
RIESGO = re.compile(r"toxic|estres|riesgo|peligro|mortal|letal|causa|agrava|dano|muerte|problema|favorece|"
                    r"conversion|(alto|bajo|alta|baja) que|evitar|critico|no tolera|[<>]\s*\d", re.I)
ARRIBA = re.compile(r"\balt[oa]s?\b|>|superior|encima|exceso|elevad", re.I)
ABAJO = re.compile(r"\bbaj[oa]s?\b|<|inferior|debajo|insuficiente|falta", re.I)


OTRO = re.compile(r"osmosis|ro/di|\bro\b|congel|conserv|diferencia|igualacion|incubacion|transporte|"
                  r"vida util|caducidad|del agua del grifo|grifo", re.I)
# valores con sentido para un rango de una especie (fuera de esto, no se compara)
SANE = {"pH": (3, 10), "KH": (0, 30), "GH": (0, 40), "temperatura": (5, 40), "TDS": (20, 1000),
        "nitratos": (0, 200), "nitritos": (0, 10), "amoníaco": (0, 10)}


def tipo(unit, nota, param=None, vmin=None, vmax=None):
    """rango (lo que la especie necesita) | riesgo (umbral de peligro) | cambio (variación, dosis…) |
    otro (agua de ósmosis, conservación, diferencias… o valores sin sentido: no se compara)."""
    t = _n(f"{unit} {nota}")
    if OTRO.search(t):
        return "otro"
    if param in SANE:
        lo, hi = SANE[param]
        if any(v is not None and not (lo <= v <= hi) for v in (vmin, vmax)):
            return "otro"
        if param == "TDS" and vmax is not None and vmax < 50:
            return "otro"
    if CAMBIO.search(t):
        return "cambio"
    if RIESGO.search(t):
        return "riesgo"
    return "rango"


def num(s):
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(s))
    return float(m.group(0).replace(",", ".")) if m else None


# ---------------------------------------------------------------- construcción
def build(C):
    C.executescript("""
    DROP TABLE IF EXISTS kg_facts;
    CREATE TABLE kg_facts(id INTEGER PRIMARY KEY, file_id INTEGER, especie TEXT, ambiguo INTEGER,
        parametro TEXT, vmin REAL, vmax REAL, unidad TEXT, nota TEXT, tipo TEXT,
        especie_raw TEXT, parametro_raw TEXT, min_raw TEXT, max_raw TEXT);
    CREATE INDEX kg_sp ON kg_facts(especie, parametro);
    DROP TABLE IF EXISTS kg_mentions;
    CREATE TABLE kg_mentions(file_id INTEGER, especie TEXT);
    """)
    rows = C.execute("""SELECT f.id, f.meta, i.text FROM files f JOIN items i ON i.file_id = f.id
                        WHERE f.kind = 'texto'""").fetchall()
    n = 0
    for fid, meta, text in rows:
        meta = json.loads(meta or "{}")
        context = f"{meta.get('titulo', '')} {meta.get('especies', '')}"
        for sp in species_in(meta.get("especies", "")):
            C.execute("INSERT INTO kg_mentions VALUES(?,?)", (fid, sp))
        for line in re.findall(r"^\|(?!\s*especie\s*\|)(?!\s*-)(.*)\|\s*$", text or "", re.M):
            c = [x.strip() for x in line.split("|")]
            if len(c) < 5:
                continue
            c += [""] * (6 - len(c))
            sp_raw, p_raw, mn, mx, un, nota = c[:6]
            vmin, vmax = num(mn), num(mx)
            if vmin is None and vmax is None:
                continue
            if mn.strip().startswith("<"):
                vmin, vmax = None, vmin
            if mn.strip().startswith(">"):
                vmax = None
            sp, amb = norm_species(sp_raw, context)
            param, unit = check_unit(norm_param(p_raw), un, p_raw)
            C.execute("""INSERT INTO kg_facts(file_id, especie, ambiguo, parametro, vmin, vmax, unidad, nota, tipo,
                         especie_raw, parametro_raw, min_raw, max_raw) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (fid, sp, int(amb), param, vmin, vmax, unit, nota, tipo(un, nota, param, vmin, vmax),
                       sp_raw, p_raw, mn, mx))
            n += 1
    load_master(C)
    C.commit()
    return n


# ---------------------------------------------------------------- ficha maestra
MASTER = __import__("pathlib").Path(__file__).with_name("ficha_maestra.csv")


def load_master(C):
    """ficha_maestra.csv -> kg_master.  Es la referencia principal: se edita a mano (una línea por valor)."""
    import csv
    C.executescript("""DROP TABLE IF EXISTS kg_master;
    CREATE TABLE kg_master(especie TEXT, parametro TEXT, vmin REAL, vmax REAL, imin REAL, imax REAL,
                           unidad TEXT, fuente TEXT, confianza TEXT);""")
    if not MASTER.exists():
        return 0
    with MASTER.open(newline="") as f:
        rows = [(r["especie"].strip(), r["parametro"].strip(), num(r["min"]), num(r["max"]), num(r["ideal_min"]),
                 num(r["ideal_max"]), r["unidad"].strip(), r["fuente"].strip(), r["confianza"].strip())
                for r in csv.DictReader(f) if r.get("especie")]
    C.executemany("INSERT INTO kg_master VALUES(?,?,?,?,?,?,?,?,?)", rows)
    return len(rows)


def master_facts(C, sps, params, pval, val0=None):
    sql, args = "SELECT * FROM kg_master WHERE 1=1", []
    if sps:
        sql += " AND especie IN (%s)" % ",".join("?" * len(sps)); args += sps
    if params:
        sql += " AND parametro IN (%s)" % ",".join("?" * len(params)); args += params
    out = []
    for sp, p, lo, hi, ilo, ihi, un, fuente, conf in C.execute(sql, args):
        val = pval.get(p, val0)
        f = {"especie": sp, "parametro": p, "vmin": lo, "vmax": hi, "imin": ilo, "imax": ihi, "unidad": un,
             "nota": f"ideal {_fmt(ilo)}–{_fmt(ihi)}", "fuente": f"Ficha maestra · {fuente} · {conf}",
             "archivo": "ficha_maestra.csv", "ambiguo": False, "tipo": "maestra"}
        if val is not None:
            if val < lo:
                f["veredicto"] = f"FUERA: {val:g} está {lo - val:g} por DEBAJO del mínimo tolerable ({lo:g})"
            elif val > hi:
                f["veredicto"] = f"FUERA: {val:g} está {val - hi:g} por ENCIMA del máximo tolerable ({hi:g})"
            elif ilo is not None and ihi is not None and not (ilo <= val <= ihi):
                f["veredicto"] = f"TOLERABLE pero fuera del ideal ({ilo:g}–{ihi:g})"
            else:
                f["veredicto"] = f"DENTRO: {val:g} está en el rango ideal ({_fmt(ilo)}–{_fmt(ihi)})"
        out.append(f)
    return out


# ---------------------------------------------------------------- consulta
def _fmt(v):
    return "—" if v is None else (f"{v:g}")


def query(C, q, colls=None):
    """Hechos del grafo relevantes para la pregunta, con comparaciones ya calculadas.
    Devuelve lista de dicts: {especie, parametro, rango, unidad, fuente, veredicto, aviso}."""
    tq = _n(q)
    sps = species_in(q)
    params = [p for p, rx in PARAMS.items() if re.search(rx, tq)]
    if not params and not sps:
        return []
    # números de la pregunta, cada uno emparejado con el parámetro más cercano («23 grados y pH 7,8»)
    nums_q = [(m.start(), float(m.group(1).replace(",", "."))) for m in
              re.finditer(r"(?<![\w.,])(\d+(?:[.,]\d+)?)(?![\w])|(?<![\w.,])(\d+(?:[.,]\d+)?)(?=\s*(?:°|º|grados|ppm|dkh|dgh))",
                          q, re.I) if m.group(1)]
    ppos = []
    for p, rx in PARAMS.items():
        for m in re.finditer(rx, tq):
            ppos.append((m.start(), p))
    pval = {}
    for pos, v in nums_q:
        if ppos:
            p = min(ppos, key=lambda x: abs(x[0] - pos))[1]
            pval.setdefault(p, v)
    val0 = nums_q[0][1] if len(nums_q) == 1 else None  # un solo número sin parámetro claro: vale para todos
    sql = """SELECT k.especie, k.ambiguo, k.parametro, k.vmin, k.vmax, k.unidad, k.nota, f.name, f.meta, f.collection,
             k.tipo FROM kg_facts k JOIN files f ON f.id = k.file_id WHERE 1=1"""
    args = []
    if params:
        sql += " AND k.parametro IN (%s)" % ",".join("?" * len(params)); args += params
    if sps:
        sql += " AND (k.especie IN (%s) OR k.especie = 'general')" % ",".join("?" * len(sps)); args += sps
    else:  # sin especie en la pregunta: solo gambas (no peces ni plantas)
        sql += " AND (k.especie IN (%s) OR k.especie IN ('general', 'Caridina (sin especificar)'))" % \
               ",".join("?" * len(SPECIES)); args += list(SPECIES)
    facts = []
    for sp, amb, p, vmin, vmax, un, nota, name, meta, coll, tp in C.execute(sql, args):
        val = pval.get(p, val0)
        if colls and coll not in colls:
            continue
        title = json.loads(meta or "{}").get("titulo") or name
        f = {"especie": sp, "parametro": p, "vmin": vmin, "vmax": vmax, "unidad": un, "nota": nota,
             "fuente": title, "archivo": name, "ambiguo": bool(amb), "tipo": tp}
        if val is not None and (vmin is not None or vmax is not None):
            lo, hi = vmin, vmax
            if tp == "rango":
                if lo is not None and val < lo:
                    f["veredicto"] = f"FUERA: {val:g} está {lo - val:g} por DEBAJO del mínimo ({lo:g})"
                elif hi is not None and val > hi:
                    f["veredicto"] = f"FUERA: {val:g} está {val - hi:g} por ENCIMA del máximo ({hi:g})"
                else:
                    f["veredicto"] = f"DENTRO: {val:g} está dentro del rango"
            elif tp == "riesgo":
                # umbral de peligro: la dirección la dice la nota («pH alto (>7)…», «pH bajo…»);
                # si no la dice: «8–» = desde 8; «0–6» / «–6» = hasta 6; «a–b» = dentro de a–b
                nn = _n(nota or "")
                thr = lo if lo not in (None, 0) else hi
                if ARRIBA.search(nn) and not ABAJO.search(nn) and thr is not None:
                    zona = val >= thr
                elif ABAJO.search(nn) and not ARRIBA.search(nn) and thr is not None:
                    zona = val <= (hi if hi is not None else lo)
                elif lo is not None and hi is None:
                    zona = val >= lo
                elif hi is not None and (lo is None or lo <= 0):
                    zona = val <= hi
                else:
                    zona = (lo is None or val >= lo) and (hi is None or val <= hi)
                f["veredicto"] = (f"RIESGO: {val:g} está en la zona de peligro" if zona
                                  else f"sin riesgo por este umbral")
        facts.append(f)
    facts = [f for f in facts if f["tipo"] != "otro"]  # ósmosis, conservación, valores sin sentido…
    # ficha maestra: referencia principal; si existe para especie+parámetro, las píldoras se comparan con ella
    master = master_facts(C, sps, params, pval, val0)
    mkey = {(m["especie"], m["parametro"]): m for m in master}
    for f in facts:
        m = mkey.get((f["especie"], f["parametro"]))
        if m and f["tipo"] == "rango" and (f["vmin"], f["vmax"]) != (m["vmin"], m["vmax"]) \
                and (f["vmin"], f["vmax"]) != (m["imin"], m["imax"]):
            f["aviso"] = (f"esta píldora difiere de la ficha maestra ({_fmt(m['vmin'])}–{_fmt(m['vmax'])}, "
                          f"ideal {_fmt(m['imin'])}–{_fmt(m['imax'])})")
    # discrepancias entre píldoras (solo donde no hay ficha maestra)
    groups = {}
    for f in facts:
        if f["especie"] != "general" and f["tipo"] == "rango" and (f["especie"], f["parametro"]) not in mkey:
            groups.setdefault((f["especie"], f["parametro"], f["unidad"]), []).append(f)
    for key, fs in groups.items():
        rangos = {(f["vmin"], f["vmax"]) for f in fs}
        if len(rangos) > 1:
            txt = "; ".join(f"{_fmt(a)}–{_fmt(b)}" for a, b in sorted(rangos, key=lambda r: (r[0] or -1e9, r[1] or 1e9)))
            for f in fs:
                f["aviso"] = (f"tus píldoras dan rangos distintos para {key[0]} / {key[1]}: {txt} "
                              f"(puede ser contexto distinto: ideal, máximo, adultos…; mira las notas)")
    # orden: especie preguntada antes que general; rango > riesgo > cambio; sin duplicados exactos
    orden = {"rango": 0, "riesgo": 1, "cambio": 2}
    seen, out = set(), []
    for f in sorted(facts, key=lambda f: (f["especie"] == "general", orden[f["tipo"]], f["especie"], f["parametro"])):
        k = (f["especie"], f["parametro"], f["vmin"], f["vmax"], f["unidad"])
        if k not in seen:
            seen.add(k); out.append(f)
    return master + out[:max(5, 25 - len(master))]


def as_text(facts):
    lines = []
    for i, f in enumerate(facts, 1):
        etq = {"maestra": " [FICHA MAESTRA: referencia principal]", "rango": " [píldora]",
               "riesgo": " [UMBRAL DE RIESGO]", "cambio": " [variación/dosis, no es un rango]"}[f["tipo"]]
        s = (f"[G{i}] {f['especie']} · {f['parametro']}{etq}: {_fmt(f['vmin'])}–{_fmt(f['vmax'])} {f['unidad']}".rstrip()
             + (f" ({f['nota']})" if f['nota'] else "") + f" — fuente: {f['fuente']}")
        if f.get("ambiguo"):
            s += " — OJO: la píldora no dice qué Caridina"
        if f.get("veredicto"):
            s += f"\n     → {f['veredicto']}"
        if f.get("aviso"):
            s += f"\n     ⚠ {f['aviso']}"
        lines.append(s)
    return "\n".join(lines)

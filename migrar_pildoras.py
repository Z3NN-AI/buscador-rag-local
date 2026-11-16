#!/usr/bin/env python3
"""Pasa las píldoras al formato v2 (ver pildoras_ejemplo/FORMATO.md) en una carpeta NUEVA.
Los originales solo se leen.

Lo que se COPIA tal cual (sin LLM): texto, id, fuentes, etiquetas (sin repetidas).
Lo que añade el LLM: título legible, especies, categoría, tabla de rangos, posibles errores.
En las píldoras de «no puedo responder», el LLM además quita esas frases/órdenes.
Comprobación: cada número que ponga el LLM debe existir en el original; si no, se marca.

  python3 migrar_pildoras.py                     # todas
  python3 migrar_pildoras.py --solo PH_ GAMBA_AMANO   # solo las que empiecen así
"""
import argparse, json, os, re, time, urllib.request
from pathlib import Path

SRC = Path(os.environ.get("PILDORAS_SRC", Path.home() / "pildoras"))
DST = Path(os.environ.get("PILDORAS_DST", Path.home() / "pildoras_v2"))
MODELS = Path(os.environ.get("MODELS_DIR", Path.home() / "modelos"))
NATIV = "http://127.0.0.1:8080/v1/chat/completions"
CATS = ["parametros", "alimentacion", "cria", "hardscape", "plantas", "algas", "fauna", "enfermedades", "productos",
        "mantenimiento", "especies"]
# Solo frases que hablan del «sistema» como chatbot o dan órdenes sobre qué responder.
# OJO: no usar «usuario» ni «sistema» a secas: hay datos buenos como «usuarios experimentados»
# o «sistema de cambios de agua».
DROP_SEC = re.compile(r"si el usuario|activan esta|activadores|nota t[ée]cnica para el sistema|respuesta est[áa]ndar",
                      re.I)
EXCL = re.compile(r"no pued[eo] proporcionar|mi conocimiento est|no (cubre|cubiert[ao]s?)\b|(este|el) sistema (no\b|est[áa] (especializado|diseñado)|es exclusivo|se centra|solo\b)|"
                  r"para el sistema|si el usuario|el usuario (pregunta|insiste)|especializado exclusivamente|"
                  r"fuera del (alcance|ámbito)|desviar|exclusi[óo]n|activan esta|no tengo informaci[óo]n", re.I)
# Etiquetas basura que venían de las píldoras de exclusión
TAG_JUNK = re.compile(r"^(sistema.*|consultas?|desviar|relevancia|insiste|información especializada|exclusi[óo]n.*)$", re.I)

PROMPT = """Analiza esta ficha de conocimiento sobre gambas de acuario y devuelve SOLO un JSON válido:
{{
 "titulo": "frase corta y natural que diga de qué trata (no una lista de palabras)",
 "especies": ["especies a las que se aplica, nombre científico y común si aparece"],
 "categoria": "UNA de: {cats}",
 "rangos": [{{"especie": "", "parametro": "", "min": "", "max": "", "unidad": "", "nota": ""}}]{extra}
}}
Reglas:
- "titulo": describe el CONTENIDO (la especie, el tema). Nunca hables de «sistema», «exclusión» ni de qué se cubre.
- "rangos": SOLO valores numéricos que aparezcan literalmente en la ficha (pH, KH, GH, temperatura, nitratos, tamaños, dosis…). Si no hay, lista vacía. No inventes ni conviertas.
{extra_rule}
FICHA:
{text}"""

EXTRA = ',\n "cuerpo": "el texto de la ficha SIN las frases sobre qué cubre o no cubre «el sistema» y SIN instrucciones del tipo «si el usuario pregunta…». Conserva TODOS los datos y números exactamente igual."'
EXTRA_RULE = "- \"cuerpo\": no resumas ni reescribas: copia el resto del texto igual, solo quita esas frases.\n"


def parse(raw):
    title = re.match(r"title:\s*(.*)", raw).group(1).strip() if raw.startswith("title:") else ""
    body = re.sub(r"^title:.*\n\s*text:\s*", "", raw, count=1)
    tags = []
    m = re.match(r"\[METADATOS:\s*:?\s*(.*?)\]\s*", body, re.S)
    if m:
        seen = set()
        for t in m.group(1).split("/"):
            t = t.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower()); tags.append(t)
        body = body[m.end():]
    pid, fuentes = "", ""
    m = re.search(r"\[ID:\s*(\d+)\]", body)
    if m:
        pid = m.group(1)
    m = re.search(r"(?m)^\**FUENTES?\**:\s*(.*?)(\[FUENTE:.*)?\Z", body.strip(), re.S)
    if m:
        fuentes = m.group(1).strip().rstrip(".")
        body = body.strip()[:m.start()]
    body = re.sub(r"\[FUENTE:[^\]]*\]|\[ID:\s*\d+\]", "", body).strip()
    return title, tags, pid, fuentes, body


HEADER = re.compile(r"^\s*(\*\*[^*\n]+\*\*:?|[A-ZÁÉÍÓÚÑ¿][A-ZÁÉÍÓÚÑ0-9 ,()«»\"'/¿?-]{3,}:)\s*$")


def limpiar_exclusion(text):
    """Sin LLM: quita las secciones cuyo título es de «no cubro / si el usuario pregunta» y las frases
    sueltas de ese tipo. Lo demás (datos) queda igual."""
    out, drop = [], False
    for line in text.split("\n"):
        if HEADER.match(line):
            drop = bool(DROP_SEC.search(line))  # solo secciones que son órdenes al modelo
            if not drop and EXCL.search(line):  # sección con datos: se queda, con título neutro
                if re.search(r"por qu[ée]", line, re.I):
                    line = "**DIFERENCIAS CON NEOCARIDINA:**"
                elif re.search(r"no cubiert", line, re.I):
                    line = re.sub(r"\s*NO CUBIERT[AO]S?|\s*\(EXCLUSI[ÓO]N\)", "", line, flags=re.I)
                else:  # p. ej. «ESTE SISTEMA NO TIENE INFORMACIÓN SOBRE X:» -> avisos útiles debajo
                    line = "**IMPORTANTE:**"
                out.append(line)
                continue
        if drop:
            continue
        if EXCL.search(line):
            # quitar solo las frases problemáticas de la línea
            frases = re.split(r"(?<=[.!?])\s+", line)
            line = " ".join(f for f in frases if not EXCL.search(f))
            if not line.strip():
                continue
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def llm(model, text, excl):
    p = PROMPT.format(cats=", ".join(CATS), extra=EXTRA if excl else "", extra_rule=EXTRA_RULE if excl else "",
                      text=text)
    body = {"model": str(MODELS / model), "messages": [{"role": "user", "content": p}],
            "temperature": 0, "max_tokens": 3000,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(NATIV, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", out, re.S)
    return json.loads(m.group(0), strict=False)


nums = lambda s: set(re.findall(r"\d+(?:[.,]\d+)?", str(s).replace(",", ".")))


def md(d):
    out = ["---", f"id: {d['id']}", f"titulo: {d['titulo']}", f"especies: {'; '.join(d['especies'])}",
           f"categoria: {d['categoria']}", f"etiquetas: {', '.join(d['etiquetas'])}", "confianza: revisar",
           f"fuentes: {d['fuentes'] or 'sin fuente concreta'}", f"origen: {d['origen']}",
           f"actualizado: {time.strftime('%Y-%m-%d')}", "---", "", d["cuerpo"].strip(), ""]
    if d["rangos"]:
        out += ["## Rangos", "", "| especie | parámetro | mín | máx | unidad | nota |", "|---|---|---|---|---|---|"]
        out += [f"| {r.get('especie','')} | {r.get('parametro','')} | {r.get('min','')} | {r.get('max','')} | "
                f"{r.get('unidad','')} | {r.get('nota','')} |" for r in d["rangos"]]
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Ornith_1.5_35B_A3B_Abliterated_MLX_4bit")
    ap.add_argument("--solo", nargs="*", help="prefijos de nombre de archivo")
    ap.add_argument("--rehacer", action="store_true", help="volver a procesar las ya hechas")
    a = ap.parse_args()
    DST.mkdir(exist_ok=True)
    files = sorted(SRC.glob("*.txt"))
    if a.solo:
        files = [f for f in files if any(f.name.startswith(s) for s in a.solo)]
    informe = DST / "_INFORME.jsonl"
    t0 = time.time()
    for i, f in enumerate(files, 1):
        dst = DST / (f.stem + ".md")
        if dst.exists() and not a.rehacer:
            continue
        raw = f.read_text(errors="replace").strip()
        title, tags, pid, fuentes, body = parse(raw)
        excl = bool(EXCL.search(body))
        try:
            # El LLM nunca reescribe el texto: solo aporta metadatos, rangos y avisos.
            r = llm(a.model, f"TÍTULO ORIGINAL: {title}\n\n{body}", False)
        except Exception as e:
            print(f"[{i}/{len(files)}] {f.name}: ERROR {e}")
            continue
        avisos = []
        tags = [t for t in tags if not EXCL.search(t) and not TAG_JUNK.match(t)]
        cuerpo = limpiar_exclusion(body) if excl else body
        orig = nums(cuerpo)  # los rangos deben salir del texto que se queda
        perdidos = nums(body) - nums(cuerpo)
        if perdidos:
            avisos.append(f"[script] al quitar las frases de exclusión se han ido estos números: {sorted(perdidos)}")
        rangos = []
        for rg in r.get("rangos") or []:
            if not isinstance(rg, dict):
                continue
            bad =(nums(rg.get("min", "")) | nums(rg.get("max", ""))) - orig
            if bad:
                avisos.append(f"[script] rango descartado, números no presentes en el original: {rg}")
            else:
                rangos.append(rg)
        if excl and EXCL.search(cuerpo):
            avisos.append("[script] siguen quedando frases de «no cubro / si el usuario pregunta»")
        rangos = [rg for rg in rangos if isinstance(rg, dict)]
        cat = str(r.get("categoria", "")).lower().strip()
        if cat not in CATS:
            avisos.append(f"[script] categoría desconocida: {cat}")
        esp = r.get("especies") or []
        esp = [e if isinstance(e, str) else " ".join(str(v) for v in e.values()) if isinstance(e, dict) else str(e)
               for e in (esp if isinstance(esp, list) else [esp])]
        titulo = str(r.get("titulo") or title)
        titulo = re.sub(r"\s*(,|\by\b)?\s*(especies\s+)?no cubiert\w*|\s*(,|\by\b)?\s*exclusi[óo]n[^,:]*", "", titulo,
                        flags=re.I).strip(" ,:")
        d = {"id": pid, "titulo": titulo, "especies": esp,
             "categoria": cat, "etiquetas": tags, "fuentes": fuentes, "origen": f.name,
             "cuerpo": cuerpo, "rangos": rangos}
        dst.write_text(md(d))
        with informe.open("a") as fo:
            fo.write(json.dumps({"archivo": dst.name, "categoria": cat, "exclusion": excl, "avisos": avisos},
                                ensure_ascii=False) + "\n")
        el = time.time() - t0
        print(f"[{i}/{len(files)}] {f.name[:60]}: {cat}, {len(rangos)} rangos, {len(avisos)} avisos "
              f"({el/ i:.0f}s/píldora)")


if __name__ == "__main__":
    main()

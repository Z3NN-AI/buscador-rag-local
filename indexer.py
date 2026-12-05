#!/usr/bin/env python3
"""Indexador: recorre una carpeta y manda al servidor RAG fotogramas (imágenes/vídeos) o texto.
Solo usa la librería estándar de Python (+ ffmpeg para imágenes y vídeos).
Los archivos originales SOLO se leen; nunca se modifican ni borran.

  python3 indexer.py ~/Fotos
  python3 indexer.py ~/pildoras --collection Gambas
  python3 indexer.py ~/Libros  --collection Finanzas --server http://localhost:8765
  python3 indexer.py ~/Libros/Finanzas --collection Finanzas --dry-run   # solo enseña qué leería

Libros .epub: se leen directamente (sin descomprimir), un capítulo = una unidad (troceado si es largo).
La primera subcarpeta bajo la carpeta indicada se usa como categoría (p. ej. Finanzas/Inversion/x.epub).
"""
import argparse, base64, hashlib, html, html.parser, json, posixpath, re, shutil, socket, subprocess, sys, tempfile, \
    urllib.request, urllib.parse, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

IMG = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".bmp", ".tif", ".tiff"}
VID = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".webm"}
TXT = {".txt", ".md", ".markdown"}
BOOK = {".epub"}
PDF = {".pdf"}
SKIP_DIRS = {"Library", "node_modules", ".git", "__pycache__"}
MAX_FRAMES = 400
UNIT_MAX = 6000      # un texto más corto que esto es UNA unidad (p. ej. una píldora)
CHUNK = 1800         # si es más largo, se trocea por secciones/párrafos hasta ~este tamaño


# ---------------------------------------------------------------- imágenes y vídeos
def duration(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def frames(p: Path, tmp: Path, video: bool):
    """Devuelve [(t, jpg768_b64, thumb_b64)]."""
    every = max(5.0, duration(p) / MAX_FRAMES) if video else None
    pre = f"fps=1/{every}," if video else ""
    fc = f"[0:v]{pre}split=2[a][b];[a]scale='min(768,iw)':-2[e];[b]scale='min(320,iw)':-2[t]"
    one = [] if video else ["-frames:v", "1"]
    cmd = (["ffmpeg", "-loglevel", "error", "-y", "-i", str(p), "-filter_complex", fc,
            "-map", "[e]", "-q:v", "4"] + one + [str(tmp / "e_%05d.jpg"),
           "-map", "[t]", "-q:v", "6"] + one + [str(tmp / "t_%05d.jpg")])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and not video and sys.platform == "darwin":  # p. ej. HEIC: convertir con sips
        jpg = tmp / "src.jpg"
        subprocess.run(["sips", "-s", "format", "jpeg", str(p), "--out", str(jpg)], capture_output=True, check=True)
        return frames(jpg, tmp, False)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[:300])
    es, ts = sorted(tmp.glob("e_*.jpg")), sorted(tmp.glob("t_*.jpg"))
    b64 = lambda f: base64.b64encode(f.read_bytes()).decode()
    return [((i * every) if video else None, b64(e), b64(t)) for i, (e, t) in enumerate(zip(es, ts))]


# ---------------------------------------------------------------- texto
def front_matter(raw):
    """Cabecera de las píldoras v2: líneas «clave: valor» entre dos «---»."""
    m = re.match(r"---\n(.*?)\n---\n", raw, re.S)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).split("\n"):
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, raw[m.end():].strip()


def text_units(p: Path):
    """Un archivo corto = una unidad. Uno largo se trocea por títulos y párrafos."""
    raw = p.read_text(errors="replace").strip()
    meta, raw = front_matter(raw)
    title = meta.get("titulo") or p.stem.replace("_", " ").strip()
    if meta:
        return [{"title": title, "text": raw, "n": 0}] if len(raw) <= UNIT_MAX else \
            [dict(u, title=title) for u in split_long(raw)]
    m = re.match(r"title:\s*(.+)\n", raw)  # formato de las píldoras: "title: ...\ntext: ..."
    if m:
        title = m.group(1).strip()
        raw = re.sub(r"^title:.*\n\s*text:\s*", "", raw, count=1)
    if len(raw) <= UNIT_MAX:
        return [{"title": title, "text": raw, "n": 0}]
    return [dict(u, title=title) for u in split_long(raw)]


def split_long(raw):
    blocks = re.split(r"\n(?=#{1,6} )|\n\s*\n", raw)
    units, cur = [], ""
    for b in blocks:
        if cur and len(cur) + len(b) > CHUNK:
            units.append(cur.strip()); cur = ""
        cur += b + "\n\n"
    if cur.strip():
        units.append(cur.strip())
    return [{"text": u, "n": i} for i, u in enumerate(units)]


# ---------------------------------------------------------------- libros EPUB (zip con capítulos HTML)
class _HTML2Text(html.parser.HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "section", "article", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6",
             "table", "ul", "ol", "pre", "hr", "dd", "dt", "figcaption"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.head, self.headings = [], 0, None, []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n\n")
            if tag in ("h1", "h2", "h3"):
                self.head = []
                self.out.append("#" * int(tag[1]) + " ")
        elif tag == "td":
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head"):
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            if tag in ("h1", "h2", "h3") and self.head is not None:
                t = " ".join("".join(self.head).split())
                if t:
                    self.headings.append(t)
                self.head = None
            self.out.append("\n\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)
            if self.head is not None:
                self.head.append(data)

    def text(self):
        t = "".join(self.out).replace("\xa0", " ")
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r" *\n *", "\n", t)
        t = re.sub(r"\n(#{1,3} )?\n+", lambda m: "\n\n" + (m.group(1) or ""), t)
        return re.sub(r"\n{3,}", "\n\n", t).strip()


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def epub_book(p: Path):
    """Lee el EPUB sin descomprimirlo en disco. Devuelve (meta, [(capítulo, texto)]) en orden de lectura."""
    with zipfile.ZipFile(p) as z:
        names = set(z.namelist())
        if "META-INF/encryption.xml" in names:  # fuentes ofuscadas = normal; capítulos cifrados = DRM
            enc = ET.fromstring(z.read("META-INF/encryption.xml"))
            uris = [e.get("URI", "") for e in enc.iter() if _local(e.tag) == "CipherReference"]
            if any(not u.lower().endswith((".ttf", ".otf", ".woff", ".woff2")) for u in uris):
                raise RuntimeError("EPUB con DRM (texto cifrado): no se puede leer")
        cont = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = next(e.get("full-path") for e in cont.iter() if _local(e.tag) == "rootfile")
        opf = ET.fromstring(z.read(opf_path))
        base = posixpath.dirname(opf_path)
        meta = {}
        for e in opf.iter():
            k = {"title": "titulo", "creator": "autor", "language": "idioma"}.get(_local(e.tag))
            if k and (e.text or "").strip() and k not in meta:
                v = e.text.strip()
                try:  # «Ã©xito» → «éxito» (UTF-8 leído como Latin-1)
                    v = v.encode("latin1").decode("utf-8") if re.search("[ÃÂ][\x80-\xbf]", v) else v
                except UnicodeError:
                    pass
                meta[k] = v
        manifest = {e.get("id"): e for e in opf.iter() if _local(e.tag) == "item"}
        order = [e.get("idref") for e in opf.iter() if _local(e.tag) == "itemref"]
        full = lambda h, rel=base: posixpath.normpath(posixpath.join(rel, urllib.parse.unquote(h.split("#")[0])))
        toc, skip = epub_toc(z, opf, manifest, base, full), set()
        for e in opf.iter():  # página de índice: se salta (solo son títulos)
            if (_local(e.tag) == "reference" and e.get("type") == "toc") or \
               (_local(e.tag) == "item" and "nav" in (e.get("properties") or "").split()):
                skip.add(full(e.get("href")))
        chapters = []
        for idref in order:
            it = manifest.get(idref)
            if it is None or "html" not in (it.get("media-type") or ""):
                continue
            href = full(it.get("href"))
            if href not in names or href in skip:
                continue
            h = _HTML2Text()
            h.feed(z.read(href).decode("utf-8", errors="replace"))
            txt = h.text()
            if len(txt) < 300:  # portada, créditos, páginas en blanco
                continue
            if re.match(r"(#+ )?(table of contents|contents|índice( de contenidos)?|sumario)\s*$", txt.split("\n")[0], re.I) \
                    and len(txt) < 8000:
                continue
            if re.match(r"(index|índice alfabético|índice analítico)$", (toc.get(href) or "").strip(), re.I):
                continue  # índice alfabético: solo listas de términos, mete ruido en BM25
            chapters.append((toc.get(href) or (h.headings[0] if h.headings else f"sección {len(chapters) + 1}"), txt))
    return meta, chapters


def epub_toc(z, opf, manifest, base, full):
    """Títulos de capítulo del índice del propio libro: {archivo: título} (EPUB 2 toc.ncx o EPUB 3 nav)."""
    toc = {}
    try:
        spine = next((e for e in opf.iter() if _local(e.tag) == "spine"), None)
        ncx = manifest.get(spine.get("toc")) if spine is not None and spine.get("toc") else None
        if ncx is None:
            ncx = next((e for e in manifest.values() if e.get("media-type") == "application/x-dtbncx+xml"), None)
        if ncx is not None:
            path = full(ncx.get("href"))
            for nav in ET.fromstring(z.read(path)).iter():
                if _local(nav.tag) != "navPoint":
                    continue
                label = next((" ".join("".join(t.itertext()).split()) for t in nav.iter() if _local(t.tag) == "text"), "")
                src = next((c.get("src") for c in nav if _local(c.tag) == "content"), None)
                if label and src:
                    toc.setdefault(full(src, posixpath.dirname(path)), label)
        nav = next((e for e in manifest.values() if "nav" in (e.get("properties") or "").split()), None)
        if not toc and nav is not None:
            path = full(nav.get("href"))
            for m in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', z.read(path).decode("utf-8", "replace"), re.S):
                label = " ".join(re.sub(r"<[^>]+>", "", m.group(2)).split())
                if label:
                    toc.setdefault(full(m.group(1), posixpath.dirname(path)), html.unescape(label))
    except Exception:
        pass  # sin índice: se usan los encabezados
    return toc


def epub_units(p: Path):
    meta, chapters = epub_book(p)
    book = meta.get("titulo") or p.stem
    units = []
    for cap, txt in chapters:
        cap = cap[:120]
        parts = [txt] if len(txt) <= UNIT_MAX else [u["text"] for u in split_long(txt)]
        for k, part in enumerate(parts):
            head = f"[{book} — {cap}" + (f" ({k + 1}/{len(parts)})" if len(parts) > 1 else "") + "]"
            units.append({"title": f"{book} — {cap}", "text": head + "\n\n" + part, "n": len(units)})
    meta["capitulos"] = str(len(chapters))
    meta["hash_texto"] = hashlib.sha1("".join(t for _, t in chapters).encode()).hexdigest()[:16]
    return meta, units


# ---------------------------------------------------------------- PDF con texto (los escaneados necesitan OCR)
def _norm(s):
    import unicodedata
    s = unicodedata.normalize("NFKD", s.lower())
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip()


def pdf_pages(p: Path):
    if shutil.which("pdftotext"):
        r = subprocess.run(["pdftotext", "-enc", "UTF-8", str(p), "-"], capture_output=True)
        if r.returncode == 0:
            return r.stdout.decode("utf-8", "replace").split("\f")
    try:
        import pymupdf
        return [pg.get_text() for pg in pymupdf.open(p)]
    except ImportError:
        raise RuntimeError("para PDF hace falta pdftotext (brew install poppler) o pymupdf")


def pdf_units(p: Path):
    pages = [pg for pg in pdf_pages(p)]
    while pages and not pages[-1].strip():
        pages.pop()
    total = sum(len(pg.strip()) for pg in pages)
    if not pages or total / len(pages) < 150:
        raise RuntimeError(f"PDF escaneado (sin texto, {len(pages)} pág.): necesita OCR → ocr_pdf.py")
    parts = [x.strip() for x in p.stem.split(" -- ")]
    title = re.sub(r"\s*\(Spanish Edition\).*", "", parts[0]).replace("_ ", ": ").replace("_", " ").strip()
    title = re.sub(r"^\d+ ", "", title)
    meta = {"titulo": title, "paginas": str(len(pages)), "formato": "pdf"}
    if len(parts) > 1:
        meta["autor"] = parts[1].replace("_", ".")
    units, cur, first, last = [], "", 1, 1
    def flush():
        nonlocal cur
        if cur.strip():
            pg = f"pág. {first}" if first == last else f"pág. {first}–{last}"
            units.append({"title": f"{title} — {pg}", "text": f"[{title} — {pg}]\n\n{cur.strip()}", "n": len(units)})
        cur = ""
    for i, pg in enumerate(pages, 1):
        pg = re.sub(r"(\w)-\n(\w)", r"\1\2", pg)                 # palabras cortadas a final de línea
        pg = re.sub(r"(?<![.:!?»\n])\n(?!\n)", " ", pg)             # une líneas del mismo párrafo
        for para in re.split(r"\n\s*\n", pg):
            para = " ".join(para.split())
            if len(para) < 3:
                continue
            if not cur:
                first = i
            cur += para + "\n\n"; last = i
            if len(cur) > CHUNK:
                flush()
    flush()
    meta["hash_texto"] = hashlib.sha1("".join(pages).encode()).hexdigest()[:16]
    return meta, units


def pdf_has_epub(p: Path):
    """¿Hay en la misma carpeta un EPUB del mismo libro? (mismo comienzo de nombre) → el EPUB es mejor."""
    key = _norm(re.split(r" -- |_ ", p.stem)[0])[:30]
    return next((e.name for e in p.parent.glob("*.epub") if _norm(re.split(r" -- |_ ", e.stem)[0])[:30] == key), None)


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--device", default=socket.gethostname().split(".")[0])
    ap.add_argument("--collection", default="", help="Gambas, Finanzas, IA… (vacío: fotos y vídeos)")
    ap.add_argument("--no-recursive", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="no envía nada: muestra lo que leería de cada libro")
    a = ap.parse_args()

    have_ffmpeg = shutil.which("ffmpeg") is not None
    exts = TXT | BOOK | PDF | ((IMG | VID) if have_ffmpeg else set())
    if not have_ffmpeg:
        print("Aviso: no hay ffmpeg; se omiten imágenes y vídeos.")
    root = Path(a.folder).expanduser().resolve()
    known = {}
    if not a.dry_run:
        with urllib.request.urlopen(f"{a.server}/api/known?device={urllib.parse.quote(a.device)}") as r:
            known = json.load(r)
    walk = root.iterdir() if a.no_recursive else root.rglob("*")
    files = []
    for p in walk:
        if any(part.startswith(".") or part in SKIP_DIRS or part.endswith((".app", ".photoslibrary"))
               for part in p.relative_to(root).parts):
            continue
        if p.is_file() and p.suffix.lower() in exts and known.get(str(p)) != p.stat().st_mtime:
            files.append(p)
    print(f"{len(files)} archivos nuevos o cambiados en {root} "
          f"(equipo: {a.device}, colección: {a.collection or 'fotos y vídeos / General'})")

    if a.dry_run:
        seen = {}
        for p in sorted(files):
            if p.suffix.lower() in PDF:
                try:
                    dup = pdf_has_epub(p)
                    if dup:
                        print(f"\n== {p.name}: ya está en EPUB, se saltaría"); continue
                    meta, units = pdf_units(p)
                    print(f"\n== {p.name}\n   {meta}\n   {len(units)} unidades; primeras:")
                    for u in units[:2]:
                        print("   -", u["text"][:200].replace("\n", " "))
                except Exception as e:
                    print(f"\n== {p.name}: {e}")
            if p.suffix.lower() in BOOK:
                try:
                    meta, units = epub_units(p)
                    if meta["hash_texto"] in seen:
                        print(f"\n== {p.name}: DUPLICADO de «{seen[meta['hash_texto']]}», se saltaría")
                        continue
                    seen[meta["hash_texto"]] = p.name
                    print(f"\n== {p.name}\n   {meta}\n   {len(units)} unidades; primeras:")
                    for u in units[:3]:
                        print("   -", u["title"], "|", u["text"][:160].replace("\n", " "))
                except Exception as e:
                    print(f"\n== {p.name}: ERROR {e}")
        return

    seen = {}  # hash del texto de cada libro → nombre (para no indexar dos veces el mismo libro)
    for i, p in enumerate(sorted(files), 1):
        ext = p.suffix.lower()
        st = p.stat()
        body = {"device": a.device, "path": str(p), "name": p.name, "mtime": st.st_mtime, "size": st.st_size,
                "collection": a.collection or None}
        try:
            if ext in TXT:
                meta, _ = front_matter(p.read_text(errors="replace").strip())
                body.update(kind="texto", units=text_units(p), category=meta.get("categoria") or None,
                            tags=meta.get("etiquetas", ""), meta=meta)
                what = f"{len(body['units'])} unidad(es)"
            elif ext in BOOK:
                meta, units = epub_units(p)
                if meta["hash_texto"] in seen:
                    print(f"[{i}/{len(files)}] {p.name}: DUPLICADO de «{seen[meta['hash_texto']]}», se salta")
                    continue
                seen[meta["hash_texto"]] = p.name
                if not units:
                    raise RuntimeError("no se encontró texto (¿libro de imágenes o escaneado?)")
                rel = p.parent.relative_to(root).parts
                body.update(kind="texto", units=units, category=rel[0] if rel else None, meta=meta,
                            tags=" ".join(meta.get(k, "") for k in ("titulo", "autor")))
                what = (f"«{meta.get('titulo', p.stem)}» ({meta.get('idioma', '?')}): "
                        f"{meta['capitulos']} capítulos, {len(units)} unidades")
            elif ext in PDF:
                dup = pdf_has_epub(p)
                if dup:
                    print(f"[{i}/{len(files)}] {p.name}: ya está en EPUB («{dup[:60]}»), se salta")
                    continue
                meta, units = pdf_units(p)
                if meta["hash_texto"] in seen:
                    print(f"[{i}/{len(files)}] {p.name}: DUPLICADO, se salta"); continue
                seen[meta["hash_texto"]] = p.name
                rel = p.parent.relative_to(root).parts
                body.update(kind="texto", units=units, category=rel[0] if rel else None, meta=meta,
                            tags=" ".join(meta.get(k, "") for k in ("titulo", "autor")))
                what = f"«{meta['titulo']}» (PDF, {meta['paginas']} pág.): {len(units)} unidades"
            else:
                video = ext in VID
                with tempfile.TemporaryDirectory() as td:
                    fr = frames(p, Path(td), video)
                body.update(kind="video" if video else "imagen",
                            frames=[{"t": t, "jpg": e, "thumb": th} for t, e, th in fr])
                what = f"{len(fr)} {'fotogramas' if video else 'imagen'}"
            req = urllib.request.Request(f"{a.server}/api/ingest", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                resp = json.load(r)
            if resp.get("dup"):
                print(f"[{i}/{len(files)}] {p.name}: DUPLICADO de «{resp['dup'][:60]}» (ya indexado), se salta")
                continue
            print(f"[{i}/{len(files)}] {p.name}: {what}")
        except Exception as e:
            print(f"[{i}/{len(files)}] {p.name}: ERROR {e}")


if __name__ == "__main__":
    main()

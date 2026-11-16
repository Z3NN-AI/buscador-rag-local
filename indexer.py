#!/usr/bin/env python3
"""Indexador: recorre una carpeta y manda al servidor RAG fotogramas (imágenes/vídeos) o texto.
Solo usa la librería estándar de Python (+ ffmpeg para imágenes y vídeos).
Los archivos originales SOLO se leen; nunca se modifican ni borran.

  python3 indexer.py ~/Fotos
  python3 indexer.py ~/pildoras --collection Gambas
  python3 indexer.py ~/Libros  --collection Finanzas --server http://localhost:8765
"""
import argparse, base64, json, re, shutil, socket, subprocess, sys, tempfile, urllib.request, urllib.parse
from pathlib import Path

IMG = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".heic", ".bmp", ".tif", ".tiff"}
VID = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".webm"}
TXT = {".txt", ".md", ".markdown"}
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


# ---------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--device", default=socket.gethostname().split(".")[0])
    ap.add_argument("--collection", default="", help="Gambas, Finanzas, IA… (vacío: fotos y vídeos)")
    ap.add_argument("--no-recursive", action="store_true")
    a = ap.parse_args()

    have_ffmpeg = shutil.which("ffmpeg") is not None
    exts = TXT | ((IMG | VID) if have_ffmpeg else set())
    if not have_ffmpeg:
        print("Aviso: no hay ffmpeg; se omiten imágenes y vídeos.")
    root = Path(a.folder).expanduser().resolve()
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
                json.load(r)
            print(f"[{i}/{len(files)}] {p.name}: {what}")
        except Exception as e:
            print(f"[{i}/{len(files)}] {p.name}: ERROR {e}")


if __name__ == "__main__":
    main()

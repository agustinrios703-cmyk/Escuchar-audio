#!/usr/bin/env python3
"""Escucha un audio/video: transcribe con tiempos, compara con un guion y detecta
silencios, picos (posibles efectos) y sonido sin voz (musica/efectos).

Uso:
  python escuchar.py ARCHIVO [--guion guion.txt] [--idioma es] [--modelo small] [--salida carpeta]
"""
import argparse, difflib, re, subprocess, sys, unicodedata, wave
from pathlib import Path

import numpy as np


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"Error ejecutando {' '.join(cmd[:3])}...:\n{r.stderr[-800:]}")
    return r


def a_wav(src, out):
    run(["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(out)])


def cargar_wav(path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        datos = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return datos.astype(np.float32) / 32768.0, sr


def fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def srt_t(t):
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


# ---------- Analisis de sonido ----------
def analizar(x, sr, win=0.25):
    n = int(sr * win)
    total = len(x) // n
    ventanas = []
    for i in range(total):
        seg = x[i * n:(i + 1) * n]
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        db = max(-90.0, 20 * np.log10(rms))
        esp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) + 1e-9
        freqs = np.fft.rfftfreq(len(seg), 1 / sr)
        plano = float(np.exp(np.mean(np.log(esp))) / np.mean(esp))
        centroide = float(np.sum(freqs * esp) / np.sum(esp))
        ventanas.append({"t": i * win, "db": db, "plano": plano, "centroide": centroide})
    dbs = np.array([v["db"] for v in ventanas]) if ventanas else np.array([-90.0])

    silencios, ini = [], None
    for v in ventanas:
        if v["db"] < -45 and ini is None:
            ini = v["t"]
        elif v["db"] >= -45 and ini is not None:
            if v["t"] - ini >= 0.4:
                silencios.append((ini, v["t"]))
            ini = None
    if ini is not None and len(x) / sr - ini >= 0.4:
        silencios.append((ini, len(x) / sr))

    picos, ultimo = [], -99.0
    for i in range(4, len(ventanas)):
        previo = np.median(dbs[i - 4:i])
        if dbs[i] > -32 and dbs[i] - previo >= 9 and ventanas[i]["t"] - ultimo >= 1.0:
            ultimo = ventanas[i]["t"]
            v = ventanas[i]
            tipo = "ruido/impacto/whoosh" if v["plano"] > 0.25 else "golpe tonal/musical"
            picos.append((v["t"], float(dbs[i]), float(previo), tipo, v["centroide"]))
    return {
        "duracion": len(x) / sr,
        "db_medio": float(np.mean(dbs)),
        "db_max": float(np.max(dbs)),
        "silencios": silencios,
        "picos": picos,
        "ventanas": ventanas,
        "win": win,
    }


# ---------- Transcripcion ----------
def transcribir(wav, idioma, modelo):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("Falta faster-whisper. Instala con: pip install faster-whisper")
    try:
        m = WhisperModel(modelo, compute_type="int8")
    except Exception as e:
        sys.exit(f"No se pudo cargar/descargar el modelo '{modelo}': {e}\n"
                 "Si no hay internet, descarga el modelo antes o pasa una ruta local con --modelo.")
    segs, _ = m.transcribe(str(wav), language=idioma, vad_filter=True,
                           word_timestamps=True, beam_size=5)
    out = []
    for s in segs:
        palabras = [{"w": w.word.strip(), "ini": w.start, "fin": w.end} for w in (s.words or [])]
        out.append({"ini": s.start, "fin": s.end, "texto": s.text.strip(), "palabras": palabras})
    return out


# ---------- Comparacion con guion ----------
def norm(t):
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z0-9]+", t)


def lineas_guion(path):
    lineas = []
    for l in Path(path).read_text(encoding="utf-8").splitlines():
        l = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", l)       # quita [SFX] y (acotaciones)
        l = re.sub(r"^\s*(\d+[\.\)]|[-*|#])\s*", "", l)    # numeracion / vinetas
        if len(norm(l)) >= 2:
            lineas.append(l.strip())
    return lineas


def comparar(guion_lineas, segs):
    pal = [(norm(p["w"]), p["ini"], p["fin"]) for s in segs for p in s["palabras"]]
    toks, tiempos = [], []
    for ws, a, b in pal:
        for w in ws:
            toks.append(w); tiempos.append((a, b))
    res, cursor = [], 0
    for linea in guion_lineas:
        g = norm(linea)
        if not g:
            continue
        mejor = (0.0, None, None)
        for ini in range(cursor, max(cursor + 1, len(toks) - 1)):
            for largo in {max(1, len(g) - 2), len(g), len(g) + 2}:
                ventana = toks[ini:ini + largo]
                if not ventana:
                    continue
                r = difflib.SequenceMatcher(None, g, ventana).ratio()
                if r > mejor[0]:
                    mejor = (r, ini, ini + len(ventana))
            if mejor[0] > 0.98:
                break
        r, a, b = mejor
        if a is None or r < 0.4:
            res.append({"linea": linea, "ratio": r, "no_dicho": g, "extra": [], "ini": None, "fin": None})
            continue
        oyo = toks[a:b]
        sm = difflib.SequenceMatcher(None, g, oyo)
        faltan, sobran = [], []
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op in ("delete", "replace"):
                faltan += g[i1:i2]
            if op in ("insert", "replace"):
                sobran += oyo[j1:j2]
        res.append({"linea": linea, "ratio": r, "no_dicho": faltan, "extra": sobran,
                    "ini": tiempos[a][0], "fin": tiempos[b - 1][1]})
        cursor = b
    return res


# ---------- Reporte ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archivo")
    ap.add_argument("--guion")
    ap.add_argument("--idioma", default="es")
    ap.add_argument("--modelo", default="small")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--sin-transcribir", action="store_true",
                    help="solo analisis de sonido (sin Whisper)")
    a = ap.parse_args()

    src = Path(a.archivo)
    if not src.exists():
        sys.exit(f"No existe: {src}")
    out = Path(a.salida) if a.salida else src.parent / f"{src.stem}_escucha"
    out.mkdir(parents=True, exist_ok=True)

    wav = out / "audio16k.wav"
    a_wav(src, wav)
    x, sr = cargar_wav(wav)
    an = analizar(x, sr)

    subprocess.run(["ffmpeg", "-y", "-i", str(wav), "-lavfi", "showspectrumpic=s=1400x600:legend=1",
                    str(out / "espectro.png")], capture_output=True)

    segs = []
    if not a.sin_transcribir:
        segs = transcribir(wav, a.idioma, a.modelo)

    L = [f"# Reporte de escucha: {src.name}", ""]
    L += [f"- Duracion: {fmt(an['duracion'])} ({an['duracion']:.1f} s)",
          f"- Volumen medio: {an['db_medio']:.1f} dBFS, pico: {an['db_max']:.1f} dBFS",
          f"- Espectrograma: {out / 'espectro.png'} (abrirlo con Read)", ""]

    if segs:
        (out / "transcripcion.txt").write_text("\n".join(s["texto"] for s in segs), encoding="utf-8")
        with open(out / "transcripcion.srt", "w", encoding="utf-8") as f:
            for i, s in enumerate(segs, 1):
                f.write(f"{i}\n{srt_t(s['ini'])} --> {srt_t(s['fin'])}\n{s['texto']}\n\n")
        L += ["## Transcripcion con tiempos", ""]
        L += [f"- [{fmt(s['ini'])}-{fmt(s['fin'])}] {s['texto']}" for s in segs]
        L.append("")

        # sonido sin voz: ventanas con energia fuera de segmentos hablados
        hablado = [(s["ini"] - 0.15, s["fin"] + 0.15) for s in segs]
        sin_voz, ini = [], None
        for v in an["ventanas"]:
            en_voz = any(a0 <= v["t"] <= b0 for a0, b0 in hablado)
            if v["db"] > -40 and not en_voz:
                ini = v["t"] if ini is None else ini
                fin = v["t"] + an["win"]
            elif ini is not None:
                if fin - ini >= 0.5:
                    sin_voz.append((ini, fin))
                ini = None
        if ini is not None and fin - ini >= 0.5:
            sin_voz.append((ini, fin))
        L += ["## Sonido sin voz (musica/efectos/ruido)", ""]
        L += [f"- {fmt(a0)}-{fmt(b0)}" for a0, b0 in sin_voz] or ["- (ninguno)"]
        L.append("")

    L += ["## Silencios (>0.4 s)", ""]
    L += [f"- {fmt(a0)}-{fmt(b0)} ({b0 - a0:.1f} s)" for a0, b0 in an["silencios"]] or ["- (ninguno)"]
    L += ["", "## Picos de volumen (posibles efectos de sonido)", ""]
    L += [f"- {fmt(t)}: +{min(db - prev, 60):.0f} dB sobre lo anterior, {tipo}, centroide ~{c:.0f} Hz"
          for t, db, prev, tipo, c in an["picos"]] or ["- (ninguno)"]
    L.append("")

    if a.guion and segs:
        comp = comparar(lineas_guion(a.guion), segs)
        L += ["## Guion vs audio", ""]
        malas = 0
        for c in comp:
            ok = c["ratio"] >= 0.9 and not c["no_dicho"] and not c["extra"]
            malas += (not ok)
            marca = "OK " if ok else "REVISAR"
            t = f"[{fmt(c['ini'])}-{fmt(c['fin'])}]" if c["ini"] is not None else "[no encontrada]"
            L.append(f"- {marca} {t} coincidencia {c['ratio']:.0%}: {c['linea']}")
            if c["no_dicho"]:
                L.append(f"    - en el guion pero NO se oye: {' '.join(c['no_dicho'])}")
            if c["extra"]:
                L.append(f"    - se oye pero NO esta en el guion: {' '.join(c['extra'])}")
        L += ["", f"Lineas a revisar: {malas} de {len(comp)}"]

    (out / "reporte.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\nArchivos en: {out}")


if __name__ == "__main__":
    main()

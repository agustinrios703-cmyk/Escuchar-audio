---
name: escuchar-audio
description: Escucha un audio o video del usuario: transcribe con tiempos, compara con el guion, y detecta silencios, picos (efectos de sonido) y musica sin voz. Usar cuando el usuario manda un audio/video y quiere verificar que el texto o guion coincide con lo que suena, o simplemente saber que dice.
---

# Escuchar audio y video

Claude no oye directamente; este skill le da oidos con herramientas locales:
Whisper (voz a texto con tiempos) + analisis de la señal (efectos, silencios, musica).

## Requisitos (una sola vez)
- `ffmpeg` instalado (`ffmpeg -version`).
- Python 3 y: `pip install faster-whisper numpy`
- La primera vez Whisper descarga el modelo (~500 MB el `small`); requiere internet esa vez.

## Como usarlo
1. Ubicar el archivo del usuario (mp3, m4a, ogg, opus, wav, mp4, mov, webm).
2. Si el usuario dio un guion, guardarlo en un .txt (una linea por escena/frase). Las acotaciones entre [ ] o ( ) se ignoran en la comparacion pero sirven como referencia de efectos.
3. Ejecutar:
```
python ~/.claude/skills/escuchar-audio/scripts/escuchar.py ARCHIVO --guion guion.txt --idioma es --modelo small
```
   - Sin guion: omitir `--guion`. Solo sonido sin Whisper: `--sin-transcribir`.
   - Modelo mas rapido: `--modelo base`; mas preciso: `--modelo medium`.
   - Genera, junto al archivo, la carpeta `NOMBRE_escucha/` con `reporte.md`, `transcripcion.txt`, `transcripcion.srt`, `espectro.png`, `audio16k.wav`.
4. Leer `reporte.md` y abrir `espectro.png` con Read para ver visualmente donde hay musica, efectos y silencios.

## Como interpretar y responder
- **Guion vs audio**: cada linea sale como OK o REVISAR con su tiempo. Para las REVISAR, decir que palabras del guion NO se oyen y cuales se oyen de mas. Proponer la correccion (cambiar el texto o regrabar).
- **Efectos**: los "picos de volumen" y el "sonido sin voz" son candidatos a efectos/musica. Cruzarlos con las acotaciones del guion ([SFX], [whoosh], etc.) e indicar si cada efecto cae en el momento previsto, si falta o si tapa la voz (pico fuerte justo sobre una frase hablada).
- **Ritmo**: usar los tiempos del SRT para señalar frases demasiado largas, pausas muertas (silencios > 0.4 s sin intencion) y el gancho de los primeros 3 segundos.
- **Volumen**: pico cercano a 0 dBFS = riesgo de saturacion; volumen medio muy bajo (< -30 dBFS) = audio flojo.
- La transcripcion es automatica: puede fallar con nombres propios, cifras y ruido de fondo. Dudar y avisar, no afirmar.
- La clasificacion de efectos (ruido/impacto vs tonal) es una heuristica: describe el sonido, no identifica con certeza que efecto es.

## Si algo falla
- "Falta faster-whisper" → instalar con pip.
- No se descarga el modelo → sin internet o bloqueado; pasar a `--modelo` una carpeta local con el modelo CTranslate2, o usar `--sin-transcribir` y avisar que no hubo transcripcion.
- Nunca inventar lo que dice el audio si la transcripcion no se pudo hacer.

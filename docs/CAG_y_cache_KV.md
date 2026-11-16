# CAG y caché K/V: ¿se precalculan los estados de atención?

**Respuesta corta:** sí, pero no lo hace el buscador sino el motor de inferencia (oMLX). El buscador se encarga
de que se pueda reutilizar.

## Quién hace qué

**El buscador (`server.py`) no calcula ni serializa K/V.** Lo que hace es mandar el contexto
**siempre igual y en el mismo orden**:

- **CAG todo:** todas las unidades de las colecciones/categorías elegidas, ordenadas por colección → categoría → nombre.
- **CAG top N:** las N mejores tras el reranker, pero ordenadas **por nombre** (no por puntuación). Si dos
  preguntas recuperan las mismas unidades, el inicio del prompt es idéntico byte a byte.
- **Chat:** los turnos anteriores se reenvían exactamente igual; las fuentes nuevas se añaden al final.

**oMLX guarda los estados K/V por bloques de prefijo**, con caché en SSD (configurable en `~/.omlx/settings.json`:
`cache.enabled`, `cache.ssd_cache_dir`, `cache.ssd_cache_max_size`, `cache.hot_cache_max_size`).
Cuando llega un prompt cuyo inicio ya ha visto, carga del SSD los K/V de ese prefijo y solo calcula
lo nuevo (la pregunta).

El «precálculo» ocurre la primera vez que se usa un contexto y queda guardado; no es un paso aparte.

## Diferencias con el CAG «de libro»

En el CAG original (*Don't Do RAG: When Cache-Augmented Generation is All You Need*), el KV de todo el
corpus se calcula **una vez, a propósito**, se guarda y se carga para cada pregunta. Aquí:

- La primera pregunta paga el prefill completo; las siguientes reutilizan.
- **Depende de que el prefijo sea idéntico**: cambiar una categoría, una unidad o el orden invalida la caché
  a partir de ese punto.
- Con un servidor sin caché de prefijos (p. ej. con APC desactivado) cada pregunta recalcula todo.

## Mejoras posibles

- **Calentamiento:** al indexar una colección, mandar una petición con el contexto CAG para que la primera
  pregunta real ya encuentre el KV en caché.
- **CAG estricto:** precalcular y guardar el KV con la caché de prompts de mlx-lm y cargarlo antes de cada
  pregunta (requiere hacer la inferencia desde el propio programa, no a través del servidor).
- Vigilar el tamaño de la carpeta de caché en SSD.

# Formato de píldora (versión 2)

Ejemplo completo: `PH_agua_gambas.md` (tu píldora del pH, revisada).

## Cabecera (entre las líneas `---`)

| campo | para qué | ejemplo |
|---|---|---|
| `id` | identificar la píldora | 123 |
| `titulo` | una frase corta y humana, no una lista de palabras | pH del agua para gambas de agua dulce |
| `especies` | a quién se aplica, separadas por `;` | Neocaridina davidi; Caridina cantonensis |
| `categoria` | UNA de: parametros, alimentacion, cria, hardscape, plantas, fauna, enfermedades, productos, mantenimiento | parametros |
| `etiquetas` | palabras para la búsqueda por palabras (BM25), sin repetir | pH, KH, catappa… |
| `confianza` | verificado / experiencia propia / bibliografia / revisar | revisar |
| `fuentes` | de dónde sale, concreto (libro, web, tu acuario) | Walstad, «Ecology of the Planted Aquarium» |
| `actualizado` | fecha | 2026-11-14 |

Las etiquetas van AQUÍ y no dentro del texto: así sirven para buscar sin «ensuciar» el significado del texto.

## Cuerpo

- Texto corto, por secciones (`## Riesgos`, `## Bajar el pH`…). Solo hechos, sin introducción.
- Cada número con su unidad y su especie. Nunca «para Caridina» a secas: ¿Cristal? ¿Sulawesi?
- Los rangos, además, en una tabla `| especie | parámetro | mín | máx | unidad | nota |`.
  Esa tabla es lo que luego entra en el grafo (KAG) y permite comparar números de verdad.
- Lo dudoso se marca con `[sin verificar]` en la misma línea.

## Lo que NO va en una píldora

- «Este sistema no cubre X» o «Si el usuario pregunta por X, responde Y». Eso son instrucciones
  para el modelo, no conocimiento. En el RAG, qué cubre cada colección lo dice el catálogo.
- Si de una especie tienes datos (aunque sean pocos), escríbelos como datos normales.
  Si no tienes nada, simplemente no hay píldora: el sistema ya sabrá que no la tiene.

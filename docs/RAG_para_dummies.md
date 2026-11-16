# RAG para dummies: qué es y para qué sirve

**El problema:** un modelo de IA solo sabe lo que aprendió al entrenarse. No conoce tus documentos, tu
empresa ni tus datos, y cuando no sabe algo a menudo se lo inventa.

**La solución (RAG):** antes de que el modelo responda, un buscador encuentra los trozos relevantes de *tus*
documentos y se los da junto con la pregunta. El modelo responde **leyendo eso**, como un examen a libro
abierto, y cita de dónde lo saca.

## Para qué sirve

1. **Buscar por significado, no por palabras.** Escribes «la gamba se queda blanca al mudar» y encuentra el
   documento aunque diga «fallo de muda». También con fotos y vídeos («un robot», «una kata de karate»).
   Local, gratis y rápido.
2. **Convertir cualquier modelo en experto sin entrenarlo.** Un modelo pequeño o grande que no sabe nada de tu
   tema responde como un experto porque lee tus documentos en el momento. Para una empresa: un asistente que
   conoce sus manuales, contratos o informes, sin entrenar nada, sin pagar API y sin sacar los datos de casa.
3. **Saber decir «no lo sé».** Si no hay nada en tus documentos, lo dice en vez de inventar.
4. **Crear datasets para entrenar.** Si sí quieres entrenar tu propio modelo (LoRA), usas lo indexado para
   generar pares de pregunta y respuesta.

## Las variantes

- **RAG:** busca los fragmentos más parecidos y se los pasa al modelo.
- **BM25 / híbrido:** añade la búsqueda por palabras exactas (nombres, códigos), donde el significado falla.
- **Reranker:** un segundo modelo relee los candidatos y los ordena mejor.
- **CAG:** en vez de buscar, mete *todo* el conocimiento en la memoria del modelo de una vez (y se reutiliza
  con caché). Ideal si cabe.
- **KAG (grafo):** guarda los datos estructurados (especie → pH → 6,5–8) y **el programa hace las cuentas**
  («tu pH 7,8 está fuera del ideal»). El modelo solo lo explica, así que no se equivoca con los números.

**En una frase:** RAG es darle a la IA una biblioteca y obligarla a consultarla antes de responder, en lugar de
fiarse de su memoria.

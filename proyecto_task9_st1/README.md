# SemEval 2027 Task 9, subtarea 1: detección de encuadres en texto (inglés)

Proyecto final de Procesamiento de Lenguaje Natural. El objetivo es asignar a cada párrafo de una noticia los marcos de encuadre (framings) que expresa, de entre 14 categorías definidas por los organizadores. Es una tarea de clasificación multietiqueta a nivel de párrafo, y la métrica oficial es el micro F1, en el que los párrafos sin marco cuentan como una clase llamada None.

## Resultados en la prueba (20 artículos del dev etiquetado, 224 párrafos)

| Modelo | Micro F1 | Macro F1 |
|---|---|---|
| TF-IDF + regresión logística | 0.326 | 0.265 |
| Modelo combinado (TF-IDF, vectores de palabras y posición) | 0.410 | 0.351 |
| **Modelo final** (+ suavizado por artículo y clasificador de None) | **0.427** | **0.351** |
| Referencia de los organizadores (reportada en el starter kit) | 0.458 | 0.435 |

La referencia se evaluó con 1,720 párrafos de los cuatro idiomas y no con esta prueba, así que la comparación es solo orientativa. El intervalo de confianza del 95% del modelo final, estimado con bootstrap por artículos, va de 0.370 a 0.480. Su mejora sobre TF-IDF con regresión logística (de 0.055 a 0.148) es positiva en todas las muestras, y su mejora sobre el modelo combinado (de −0.008 a 0.040) es positiva en el 90% de ellas.

El modelo final agrega dos ajustes al modelo combinado: mezcla la probabilidad de cada marco en el párrafo con el promedio de su artículo (los marcos se repiten mucho dentro de un artículo) y usa una regresión logística aparte que decide si el párrafo no tiene marco (clase None). Entrenar también con los datos en búlgaro, portugués y ruso se probó y no mejoró el inglés, porque no hay vectores de palabras alineados entre idiomas que conecten su vocabulario.

## Estructura

```
proyecto final pln - task 9a semeval/
├── notebooks/
│   ├── 01_exploracion_datos.ipynb          Exploración, preprocesamiento con spaCy y decisiones de diseño
│   ├── 02_modelos_del_curso.ipynb          Naive Bayes, regresión logística, TF-IDF, vectores de palabras, otros idiomas, contexto del artículo y clasificador de None
│   └── 03_evaluacion_final.ipynb           Evaluación en la prueba, incertidumbre, errores y evaluador oficial
├── src/
│   ├── carga_datos.py                      Lectura de anotaciones y documentos
│   ├── caracteristicas.py                  Lematización, entidades, vectores de palabras y posición
│   ├── modelos_clasicos.py                 Construcción de características y validación cruzada por artículo
│   └── evaluacion.py                       Métrica oficial, umbrales y archivo de predicciones
├── datos/
│   ├── entrenamiento/                      Lote 2 en inglés, búlgaro, portugués y ruso, y datos de SemEval 2023
│   ├── dev_etiquetado/                     20 artículos del dev con etiquetas (se usan como prueba)
│   ├── recursos/                           Lista de marcos, vectores de la práctica 4 y métricas de la referencia
│   └── procesados/                         Párrafos ya lematizados (los genera el notebook 01)
├── evaluador/scorer-subtask-1.py           Evaluador oficial de los organizadores
└── resultados/                             Probabilidades, configuraciones y predicciones en formato oficial
```

## Datos usados

- **Entrenamiento:** data/2_training-second-batch-oct-revised/EN/subtask-1-annotations-with-paragraphs.txt (96 artículos, 1,036 párrafos).
- **Datos extra:** los datos en inglés de SemEval 2023 que vienen en el primer lote, y los del lote 2 en búlgaro (100 artículos), portugués (105) y ruso (47, del lote de noviembre). Se probaron, pero no se usan en el modelo final porque no mejoraron la validación cruzada en inglés.
- **Prueba:** data/3_dev-set-nov-release/EN/subtask-1-annotations-for-subtask-2b-participant.txt y sus documentos en raw-documents. Son las etiquetas de texto de 20 artículos del dev que los organizadores publicaron como insumo de la subtarea 2b. No comparten artículos con el entrenamiento y no se usaron para ninguna decisión.

Los documentos originales usan saltos de línea de Windows y las posiciones de los párrafos cuentan esos caracteres, por eso se leen con newline="".

## Cómo ejecutar

1. Instalar las dependencias: pip install -r requirements.txt. Los dos modelos de spaCy se descargan desde GitHub.
2. Ejecutar los notebooks en orden desde la carpeta notebooks. El 01 genera datos/procesados, que usan los demás.

spaCy solo hace falta para el notebook 01. Como datos/procesados ya está incluido, los notebooks 02 y 03 se pueden ejecutar solo con numpy, pandas, scipy y scikit-learn.

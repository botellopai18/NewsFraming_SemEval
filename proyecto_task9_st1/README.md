# SemEval 2027 Task 9, subtarea 1: detección de encuadres en texto (inglés)

Proyecto final de Procesamiento de Lenguaje Natural. El objetivo es asignar a cada párrafo de una noticia los marcos de encuadre (framings) que expresa, de entre 14 categorías definidas por los organizadores. Es una tarea de clasificación multietiqueta a nivel de párrafo, y la métrica oficial es el micro F1, en el que los párrafos sin marco cuentan como una clase llamada None.

## Resultados en la prueba (20 artículos del dev etiquetado, 224 párrafos)

| Modelo | Micro F1 | Macro F1 |
|---|---|---|
| TF-IDF + regresión logística | 0.326 | 0.265 |
| Modelo clásico final (TF-IDF, vectores de palabras y posición) | 0.410 | 0.351 |
| RoBERTa ajustado | 0.389 | 0.316 |
| Combinación (0.75 clásico, 0.25 RoBERTa) | 0.430 | 0.369 |
| Referencia de los organizadores (reportada en el starter kit) | 0.458 | 0.435 |

La referencia se evaluó con 1,720 párrafos de los cuatro idiomas y no con esta prueba, así que la comparación es solo orientativa. El intervalo de confianza del 95% de la combinación, estimado con bootstrap por artículos, va de 0.379 a 0.482.

## Estructura

```
proyecto_task9_st1/
├── notebooks/
│   ├── 01_exploracion_datos.ipynb          Exploración, preprocesamiento con spaCy y decisiones de diseño
│   ├── 02_modelos_del_curso.ipynb          Naive Bayes, regresión logística, TF-IDF y vectores de palabras
│   ├── 03_transformer_y_combinacion.ipynb  Ajuste fino de RoBERTa y combinación con el modelo clásico
│   └── 04_evaluacion_final.ipynb           Evaluación en la prueba, incertidumbre, errores y evaluador oficial
├── src/
│   ├── carga_datos.py                      Lectura de anotaciones y documentos
│   ├── caracteristicas.py                  Lematización, entidades, vectores de palabras y posición
│   ├── modelos_clasicos.py                 Construcción de características y validación cruzada por artículo
│   ├── evaluacion.py                       Métrica oficial, umbrales y archivo de predicciones
│   └── ajuste_fino_transformer.py          Script de entrenamiento de RoBERTa
├── datos/
│   ├── entrenamiento/                      Lote 2 en inglés y datos de SemEval 2023
│   ├── dev_etiquetado/                     20 artículos del dev con etiquetas (se usan como prueba)
│   ├── recursos/                           Lista de marcos, vectores de la práctica 4 y métricas de la referencia
│   └── procesados/                         Párrafos ya lematizados (los genera el notebook 01)
├── evaluador/scorer-subtask-1.py           Evaluador oficial de los organizadores
└── resultados/                             Probabilidades, configuraciones y predicciones en formato oficial
```

## Datos usados

- **Entrenamiento:** data/2_training-second-batch-oct-revised/EN/subtask-1-annotations-with-paragraphs.txt (96 artículos, 1,036 párrafos).
- **Datos extra:** los datos en inglés de SemEval 2023 que vienen en el primer lote. Se probaron, pero no se usan en el modelo final porque empeoraron la validación cruzada.
- **Prueba:** data/3_dev-set-nov-release/EN/subtask-1-annotations-for-subtask-2b-participant.txt y sus documentos en raw-documents. Son las etiquetas de texto de 20 artículos del dev que los organizadores publicaron como insumo de la subtarea 2b. No comparten artículos con el entrenamiento y no se usaron para ninguna decisión.

Los documentos originales usan saltos de línea de Windows y las posiciones de los párrafos cuentan esos caracteres, por eso se leen con newline="".

## Cómo ejecutar

1. Instalar las dependencias: pip install -r requirements.txt. Los tres modelos de spaCy se descargan desde GitHub.
2. Ejecutar los notebooks en orden desde la carpeta notebooks. El 01 genera datos/procesados, que usan los demás.
3. El notebook 03 carga los resultados ya guardados del transformer. Para volver a entrenarlo, se cambia VOLVER_A_ENTRENAR a True o se ejecuta, desde la carpeta del proyecto, python src/ajuste_fino_transformer.py --semilla 42 --epocas 12. En CPU tarda unos 50 minutos; con GPU es mucho más rápido.

## Notas sobre el transformer

El entorno de desarrollo no tenía acceso a Hugging Face, así que los pesos de RoBERTa se tomaron del paquete en_core_web_trf de spaCy. Esos pesos parten de roberta-base, pero spaCy los reentrenó para etiquetado gramatical, dependencias y entidades nombradas. Con acceso a Hugging Face y a una GPU, el paso natural sería ajustar roberta-base o XLM-RoBERTa directamente.

"""
Construcción de características y entrenamiento de los modelos clásicos (TF-IDF, Naive Bayes y regresión logística).

Todas las representaciones se ajustan solo con los párrafos de entrenamiento de cada partición,
para que el vocabulario y los pesos IDF no se contaminen con información de validación o de prueba.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB

from caracteristicas import (
    calcular_vector_promedio,
    construir_caracteristicas_de_posicion,
    construir_texto_de_vecinos,
    normalizar_filas,
    unir_bloques,
)
from evaluacion import convertir_a_matriz_binaria

# Configuración de partida: solo TF-IDF de palabras lematizadas (unigramas y bigramas)
CONFIGURACION_BASE = {
    "columna_texto": "lemas",
    "rango_ngramas": (1, 2),
    "peso_caracteres": 0.0,
    "peso_vecinos": 0.0,
    "peso_vectores_curso": 0.0,
    "peso_vectores_spacy": 0.0,
    "peso_posicion": 0.0,
    "peso_entidades": 0.0,
}


def construir_caracteristicas(datos_entrenamiento, datos_evaluacion, configuracion, vectores_curso=None):
    """
    Construye la matriz de características de entrenamiento y de evaluación según la configuración.
    Cada bloque se multiplica por un peso para controlar cuánto influye frente al TF-IDF de palabras.
    """
    bloques_entrenamiento, bloques_evaluacion = [], []
    columna = configuracion["columna_texto"]

    # Bolsa de palabras con TF-IDF, sin palabras vacías del inglés
    vectorizador_palabras = TfidfVectorizer(
        ngram_range=tuple(configuracion["rango_ngramas"]), min_df=2, sublinear_tf=True, stop_words="english"
    )
    bloques_entrenamiento.append(vectorizador_palabras.fit_transform(datos_entrenamiento[columna]))
    bloques_evaluacion.append(vectorizador_palabras.transform(datos_evaluacion[columna]))

    # N-gramas de caracteres, útiles para variantes de una misma palabra
    if configuracion["peso_caracteres"] > 0:
        vectorizador_caracteres = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=30000
        )
        peso = configuracion["peso_caracteres"]
        bloques_entrenamiento.append(vectorizador_caracteres.fit_transform(datos_entrenamiento["texto"].str.lower()) * peso)
        bloques_evaluacion.append(vectorizador_caracteres.transform(datos_evaluacion["texto"].str.lower()) * peso)

    # Palabras de los párrafos vecinos dentro del mismo artículo
    if configuracion["peso_vecinos"] > 0:
        vectorizador_vecinos = TfidfVectorizer(min_df=2, sublinear_tf=True, stop_words="english")
        peso = configuracion["peso_vecinos"]
        bloques_entrenamiento.append(
            vectorizador_vecinos.fit_transform(construir_texto_de_vecinos(datos_entrenamiento, columna)) * peso
        )
        bloques_evaluacion.append(
            vectorizador_vecinos.transform(construir_texto_de_vecinos(datos_evaluacion, columna)) * peso
        )

    # Promedio de los vectores de palabras de la práctica 4
    if configuracion["peso_vectores_curso"] > 0:
        peso = configuracion["peso_vectores_curso"]
        matriz_entrenamiento, _ = calcular_vector_promedio(datos_entrenamiento["lemas"], vectores_curso)
        matriz_evaluacion, _ = calcular_vector_promedio(datos_evaluacion["lemas"], vectores_curso)
        bloques_entrenamiento.append(normalizar_filas(matriz_entrenamiento) * peso)
        bloques_evaluacion.append(normalizar_filas(matriz_evaluacion) * peso)

    # Promedio de los vectores de palabras de spaCy (columna precalculada)
    if configuracion["peso_vectores_spacy"] > 0:
        peso = configuracion["peso_vectores_spacy"]
        bloques_entrenamiento.append(normalizar_filas(np.vstack(datos_entrenamiento["vector_spacy"])) * peso)
        bloques_evaluacion.append(normalizar_filas(np.vstack(datos_evaluacion["vector_spacy"])) * peso)

    # Posición del párrafo dentro del artículo y longitud
    if configuracion["peso_posicion"] > 0:
        peso = configuracion["peso_posicion"]
        bloques_entrenamiento.append(construir_caracteristicas_de_posicion(datos_entrenamiento) * peso)
        bloques_evaluacion.append(construir_caracteristicas_de_posicion(datos_evaluacion) * peso)

    # Conteos de entidades nombradas (columna precalculada)
    if configuracion["peso_entidades"] > 0:
        peso = configuracion["peso_entidades"]
        bloques_entrenamiento.append(np.log1p(np.vstack(datos_entrenamiento["entidades"])) * peso)
        bloques_evaluacion.append(np.log1p(np.vstack(datos_evaluacion["entidades"])) * peso)

    return unir_bloques(*bloques_entrenamiento), unir_bloques(*bloques_evaluacion)


def crear_regresion_logistica(regularizacion_c=4.0):
    """Un clasificador de regresión logística por marco, con pesos de clase balanceados."""
    return OneVsRestClassifier(
        LogisticRegression(C=regularizacion_c, class_weight="balanced", max_iter=3000, solver="liblinear")
    )


def crear_naive_bayes(alfa=0.1):
    """Un clasificador Naive Bayes multinomial por marco."""
    return OneVsRestClassifier(MultinomialNB(alpha=alfa))


def validacion_cruzada(datos, configuracion, crear_modelo, vectores_curso=None, numero_particiones=5):
    """
    Validación cruzada agrupada por artículo. En cada partición se construyen las características
    solo con los párrafos de entrenamiento y se guardan las probabilidades de los párrafos de validación.
    """
    matriz_etiquetas = convertir_a_matriz_binaria(datos["marcos"])
    probabilidades = np.zeros(matriz_etiquetas.shape)
    particionador = GroupKFold(n_splits=numero_particiones)
    for indices_entrenamiento, indices_validacion in particionador.split(datos, matriz_etiquetas, datos["id_documento"]):
        datos_entrenamiento = datos.iloc[indices_entrenamiento].reset_index(drop=True)
        datos_validacion = datos.iloc[indices_validacion].reset_index(drop=True)
        x_entrenamiento, x_validacion = construir_caracteristicas(
            datos_entrenamiento, datos_validacion, configuracion, vectores_curso
        )
        modelo = crear_modelo()
        modelo.fit(x_entrenamiento, matriz_etiquetas[indices_entrenamiento])
        probabilidades[indices_validacion] = modelo.predict_proba(x_validacion)
    return probabilidades


def entrenar_y_predecir(datos_entrenamiento, datos_evaluacion, configuracion, crear_modelo, vectores_curso=None):
    """Entrena con todos los datos de entrenamiento y devuelve las probabilidades para los datos de evaluación."""
    x_entrenamiento, x_evaluacion = construir_caracteristicas(
        datos_entrenamiento, datos_evaluacion, configuracion, vectores_curso
    )
    modelo = crear_modelo()
    modelo.fit(x_entrenamiento, convertir_a_matriz_binaria(datos_entrenamiento["marcos"]))
    return modelo.predict_proba(x_evaluacion)


def etiqueta_sin_marco(datos):
    """1 si el párrafo no tiene ningún marco (clase None del evaluador) y 0 si tiene al menos uno."""
    return (datos["marcos"].apply(len) == 0).astype(int).to_numpy()


def crear_clasificador_sin_marco(regularizacion_c=1.0):
    """Regresión logística binaria que estima la probabilidad de que un párrafo no tenga marco."""
    return LogisticRegression(C=regularizacion_c, class_weight="balanced", max_iter=3000, solver="liblinear")


def validacion_cruzada_sin_marco(datos, configuracion, vectores_curso=None, regularizacion_c=1.0, numero_particiones=5):
    """
    Igual que validacion_cruzada, pero para el clasificador de None: devuelve, para cada párrafo,
    la probabilidad de no tener marco estimada por un modelo que no vio su artículo.
    Usa las mismas particiones por artículo que validacion_cruzada.
    """
    etiquetas = etiqueta_sin_marco(datos)
    matriz_etiquetas = convertir_a_matriz_binaria(datos["marcos"])
    probabilidades = np.zeros(len(datos))
    particionador = GroupKFold(n_splits=numero_particiones)
    for indices_entrenamiento, indices_validacion in particionador.split(datos, matriz_etiquetas, datos["id_documento"]):
        datos_entrenamiento = datos.iloc[indices_entrenamiento].reset_index(drop=True)
        datos_validacion = datos.iloc[indices_validacion].reset_index(drop=True)
        x_entrenamiento, x_validacion = construir_caracteristicas(
            datos_entrenamiento, datos_validacion, configuracion, vectores_curso
        )
        modelo = crear_clasificador_sin_marco(regularizacion_c)
        modelo.fit(x_entrenamiento, etiquetas[indices_entrenamiento])
        probabilidades[indices_validacion] = modelo.predict_proba(x_validacion)[:, 1]
    return probabilidades


def entrenar_y_predecir_sin_marco(datos_entrenamiento, datos_evaluacion, configuracion, vectores_curso=None,
                                  regularizacion_c=1.0):
    """Entrena el clasificador de None con todo el entrenamiento y devuelve sus probabilidades para la evaluación."""
    x_entrenamiento, x_evaluacion = construir_caracteristicas(
        datos_entrenamiento, datos_evaluacion, configuracion, vectores_curso
    )
    modelo = crear_clasificador_sin_marco(regularizacion_c)
    modelo.fit(x_entrenamiento, etiqueta_sin_marco(datos_entrenamiento))
    return modelo.predict_proba(x_evaluacion)[:, 1]

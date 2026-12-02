"""
Funciones para transformar los párrafos en características numéricas.

Se combinan técnicas vistas en el curso: lematización con spaCy, bolsa de palabras con TF-IDF,
vectores de palabras (los mismos de la práctica 4) y características simples de posición y contexto.
"""

import pickle
import re

import numpy as np
from scipy import sparse

# Secuencias de letras en cualquier alfabeto (latino o cirílico), sin dígitos ni guiones bajos
PATRON_PALABRA = re.compile(r"[^\W\d_]+")


def cargar_modelo_spacy():
    """Carga el modelo pequeño de spaCy para inglés sin el analizador sintáctico, que aquí no se usa."""
    # spaCy solo se necesita en el notebook 01; se importa aquí para que los demás notebooks no lo requieran
    import spacy
    return spacy.load("en_core_web_sm", disable=["parser"])


def tokenizar_con_expresion_regular(texto):
    """
    Tokenizador sencillo para los idiomas sin modelo de spaCy (búlgaro, portugués y ruso):
    pasa el texto a minúsculas y conserva solo las secuencias de letras, como en el tema de expresiones regulares.
    """
    return " ".join(PATRON_PALABRA.findall(texto.lower()))


def lematizar_textos(textos, modelo_spacy):
    """
    Devuelve cada texto como una cadena de lemas en minúsculas.
    Se descartan signos de puntuación, espacios y números, porque no aportan información sobre el encuadre.
    """
    textos_lematizados = []
    for documento in modelo_spacy.pipe(textos, batch_size=64):
        lemas = [
            token.lemma_.lower()
            for token in documento
            if not (token.is_punct or token.is_space or token.like_num)
        ]
        textos_lematizados.append(" ".join(lemas))
    return textos_lematizados


def contar_entidades_nombradas(textos, modelo_spacy):
    """
    Cuenta, para cada texto, cuántas entidades de cada tipo reconoce spaCy.
    Se usan los tipos más relacionados con los marcos: países y ciudades (GPE), organizaciones (ORG),
    personas (PERSON), grupos nacionales o políticos (NORP), dinero (MONEY), leyes (LAW) y porcentajes (PERCENT).
    """
    tipos = ["GPE", "ORG", "PERSON", "NORP", "MONEY", "LAW", "PERCENT"]
    conteos = np.zeros((len(textos), len(tipos)))
    for indice, documento in enumerate(modelo_spacy.pipe(textos, batch_size=64)):
        for entidad in documento.ents:
            if entidad.label_ in tipos:
                conteos[indice, tipos.index(entidad.label_)] += 1
    return conteos, tipos


def cargar_vectores_de_palabras(ruta_archivo):
    """Carga el diccionario palabra -> vector de 300 dimensiones usado en la práctica 4."""
    with open(ruta_archivo, "rb") as archivo:
        return pickle.load(archivo)


def calcular_vector_promedio(textos_lematizados, vectores_de_palabras):
    """
    Representa cada texto como el promedio de los vectores de sus palabras conocidas,
    igual que get_document_embedding de la práctica 4 pero promediando en lugar de sumar.
    También devuelve la proporción de palabras de cada texto que tienen vector.
    """
    dimension = len(next(iter(vectores_de_palabras.values())))
    matriz = np.zeros((len(textos_lematizados), dimension))
    cobertura = np.zeros(len(textos_lematizados))
    for indice, texto in enumerate(textos_lematizados):
        palabras = texto.split()
        vectores = [vectores_de_palabras[palabra] for palabra in palabras if palabra in vectores_de_palabras]
        if vectores:
            matriz[indice] = np.mean(vectores, axis=0)
        cobertura[indice] = len(vectores) / max(len(palabras), 1)
    return matriz, cobertura


def normalizar_filas(matriz):
    """Escala cada fila a norma 1 para que todas las representaciones queden en una escala parecida."""
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    normas[normas == 0] = 1
    return matriz / normas


def construir_texto_de_vecinos(datos, columna_texto):
    """
    Une, para cada párrafo, el texto del párrafo anterior y del siguiente dentro del mismo artículo.
    Sirve para darle al modelo algo del contexto en el que aparece cada párrafo.
    """
    anterior = datos.groupby("id_documento")[columna_texto].shift(1).fillna("")
    siguiente = datos.groupby("id_documento")[columna_texto].shift(-1).fillna("")
    return (anterior + " " + siguiente).str.strip()


def construir_caracteristicas_de_posicion(datos):
    """Indicadores de posición: si es el título, posición relativa y longitud del párrafo en palabras (escala logarítmica)."""
    longitud = datos["texto"].str.split().str.len().fillna(0)
    return np.column_stack([
        datos["es_titulo"].astype(float),
        datos["posicion_relativa"].astype(float),
        np.log1p(longitud) / 5,
    ])


def unir_bloques(*bloques):
    """Une horizontalmente bloques de características densos o dispersos en una sola matriz dispersa."""
    return sparse.hstack([sparse.csr_matrix(bloque) for bloque in bloques]).tocsr()

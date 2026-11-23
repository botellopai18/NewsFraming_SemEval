"""
Funciones para leer los datos de la subtarea 1 (framing en texto) de SemEval 2027 Task 9.

Cada fila de los DataFrames que se generan aquí representa un párrafo de un artículo de noticias,
con su texto, su posición dentro del artículo y la lista de marcos (framings) que tiene asignados.
"""

from pathlib import Path

import pandas as pd

# Las 14 categorías de encuadre definidas por los organizadores
MARCOS = [
    "Economic",
    "Capacity_and_resources",
    "Morality",
    "Fairness_and_equality",
    "Legality_Constitutionality_and_jurisprudence",
    "Policy_prescription_and_evaluation",
    "Crime_and_punishment",
    "Security_and_defense",
    "Health_and_safety",
    "Quality_of_life",
    "Cultural_identity",
    "Public_opinion",
    "Political",
    "External_regulation_and_reputation",
]

# Nombre de la clase que el evaluador oficial usa cuando un párrafo no tiene marcos
ETIQUETA_SIN_MARCO = "None"


def _separar_marcos(campos_de_marcos):
    """Convierte los campos de marcos de una línea en una lista limpia, ignorando vacíos y guiones."""
    marcos = []
    for campo in campos_de_marcos:
        campo = campo.strip()
        if campo and campo != "-":
            marcos.append(campo)
    return marcos


def _agregar_columnas_de_posicion(datos):
    """Agrega la posición de cada párrafo dentro de su artículo y algunas columnas derivadas."""
    datos = datos.sort_values(["id_documento", "inicio"]).reset_index(drop=True)
    datos["posicion"] = datos.groupby("id_documento").cumcount()
    datos["numero_parrafos_documento"] = datos.groupby("id_documento")["inicio"].transform("count")
    datos["posicion_relativa"] = datos["posicion"] / (datos["numero_parrafos_documento"] - 1).clip(lower=1)
    datos["es_titulo"] = datos["posicion"] == 0
    datos["numero_marcos"] = datos["marcos"].apply(len)
    return datos


def leer_archivo_con_parrafos(ruta_archivo, origen):
    """
    Lee un archivo subtask-1-annotations-with-paragraphs.

    Formato de cada línea (separado por tabuladores):
    documento, inicio, fin, marco_1, ..., marco_n, texto_del_parrafo
    Cuando un párrafo no tiene marcos aparece un guion en lugar de la lista.
    """
    filas = []
    with open(ruta_archivo, encoding="utf-8-sig") as archivo:
        for linea in archivo:
            # Los archivos tienen fin de línea de Windows, por eso se quitan ambos caracteres
            campos = linea.rstrip("\r\n").split("\t")
            if len(campos) < 4:
                continue
            filas.append({
                "id_documento": campos[0],
                "inicio": int(campos[1]),
                "fin": int(campos[2]),
                "marcos": _separar_marcos(campos[3:-1]),
                "texto": campos[-1].strip(),
                "origen": origen,
            })
    return _agregar_columnas_de_posicion(pd.DataFrame(filas))


def leer_anotaciones_y_documentos(ruta_anotaciones, carpeta_documentos, origen):
    """
    Lee un archivo subtask-1-annotations (sin texto) y recupera el texto de cada párrafo
    a partir de los documentos originales usando las posiciones de caracteres.

    Los documentos se abren con newline="" para conservar los saltos de línea de Windows,
    porque las posiciones de inicio y fin se calcularon contando esos caracteres.
    """
    carpeta_documentos = Path(carpeta_documentos)
    textos_de_documentos = {}
    filas = []
    with open(ruta_anotaciones, encoding="utf-8-sig") as archivo:
        for linea in archivo:
            campos = linea.rstrip("\r\n").split("\t")
            if len(campos) < 3:
                continue
            id_documento = campos[0]
            if id_documento not in textos_de_documentos:
                with open(carpeta_documentos / id_documento, encoding="utf-8", newline="") as documento:
                    textos_de_documentos[id_documento] = documento.read()
            inicio, fin = int(campos[1]), int(campos[2])
            filas.append({
                "id_documento": id_documento,
                "inicio": inicio,
                "fin": fin,
                "marcos": _separar_marcos(campos[3:]),
                "texto": textos_de_documentos[id_documento][inicio:fin].strip(),
                "origen": origen,
            })
    return _agregar_columnas_de_posicion(pd.DataFrame(filas))


def agregar_titulo_del_documento(datos):
    """Agrega a cada párrafo el título de su artículo (el párrafo en la posición 0)."""
    titulos = datos.loc[datos["es_titulo"], ["id_documento", "texto"]].rename(columns={"texto": "titulo"})
    return datos.merge(titulos, on="id_documento", how="left")

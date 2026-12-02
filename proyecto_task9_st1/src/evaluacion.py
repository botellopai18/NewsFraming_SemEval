"""
Funciones de evaluación que reproducen el cálculo del evaluador oficial (scorer-subtask-1.py).

El evaluador oficial trata la ausencia de marcos como una clase explícita llamada "None" y calcula
micro F1 (métrica principal) y macro F1 con sklearn, usando zero_division=1.
"""

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MultiLabelBinarizer

from carga_datos import ETIQUETA_SIN_MARCO, MARCOS

CLASES_EVALUACION = MARCOS + [ETIQUETA_SIN_MARCO]


def convertir_a_matriz_binaria(lista_de_marcos):
    """Convierte una lista de listas de marcos en una matriz binaria con una columna por marco."""
    binarizador = MultiLabelBinarizer(classes=MARCOS)
    return binarizador.fit_transform(lista_de_marcos)


def convertir_matriz_a_listas(matriz_binaria):
    """Convierte una matriz binaria de predicciones en listas de nombres de marcos."""
    return [[MARCOS[j] for j in np.flatnonzero(fila)] for fila in matriz_binaria]


def _agregar_clase_sin_marco(lista_de_marcos):
    """Sustituye las listas vacías por la clase None, igual que el evaluador oficial."""
    return [marcos if marcos else [ETIQUETA_SIN_MARCO] for marcos in lista_de_marcos]


def calcular_f1_oficial(marcos_reales, marcos_predichos):
    """Devuelve (micro_f1, macro_f1) calculados como en el evaluador oficial."""
    binarizador = MultiLabelBinarizer(classes=CLASES_EVALUACION)
    matriz_real = binarizador.fit_transform(_agregar_clase_sin_marco(marcos_reales))
    matriz_predicha = binarizador.transform(_agregar_clase_sin_marco(marcos_predichos))
    micro_f1 = f1_score(matriz_real, matriz_predicha, average="micro", zero_division=1)
    macro_f1 = f1_score(matriz_real, matriz_predicha, average="macro", zero_division=1)
    return micro_f1, macro_f1


def calcular_metricas_por_clase(marcos_reales, marcos_predichos):
    """Devuelve precisión, exhaustividad, F1 y soporte de cada clase, incluida None."""
    binarizador = MultiLabelBinarizer(classes=CLASES_EVALUACION)
    matriz_real = binarizador.fit_transform(_agregar_clase_sin_marco(marcos_reales))
    matriz_predicha = binarizador.transform(_agregar_clase_sin_marco(marcos_predichos))
    precision, exhaustividad, f1, soporte = precision_recall_fscore_support(
        matriz_real, matriz_predicha, average=None, zero_division=0
    )
    return {
        "clase": CLASES_EVALUACION,
        "soporte": soporte,
        "precision": precision,
        "exhaustividad": exhaustividad,
        "f1": f1,
    }


def aplicar_umbrales(probabilidades, umbrales):
    """Marca como presente cada marco cuya probabilidad supera su umbral (uno global o uno por marco)."""
    return (probabilidades >= np.asarray(umbrales)).astype(int)


def obtener_probabilidades_validacion_cruzada(crear_modelo, matriz_caracteristicas, matriz_etiquetas,
                                              grupos, numero_particiones=5):
    """
    Entrena el modelo en validación cruzada agrupada por documento y devuelve las probabilidades
    fuera de la partición (out of fold) para cada párrafo.

    Se agrupa por documento para que los párrafos de un mismo artículo nunca queden repartidos
    entre entrenamiento y validación, porque comparten tema, vocabulario y estilo.
    """
    probabilidades = np.zeros(matriz_etiquetas.shape, dtype=float)
    particionador = GroupKFold(n_splits=numero_particiones)
    for indices_entrenamiento, indices_validacion in particionador.split(matriz_caracteristicas, matriz_etiquetas, grupos):
        modelo = crear_modelo()
        modelo.fit(matriz_caracteristicas[indices_entrenamiento], matriz_etiquetas[indices_entrenamiento])
        probabilidades[indices_validacion] = modelo.predict_proba(matriz_caracteristicas[indices_validacion])
    return probabilidades


def buscar_umbral_global(probabilidades, marcos_reales, candidatos=None):
    """Busca el umbral único que maximiza el micro F1 oficial."""
    if candidatos is None:
        candidatos = np.round(np.arange(0.05, 0.80, 0.01), 2)
    mejor_umbral, mejor_micro_f1 = 0.5, -1.0
    for umbral in candidatos:
        predicciones = convertir_matriz_a_listas(aplicar_umbrales(probabilidades, umbral))
        micro_f1, _ = calcular_f1_oficial(marcos_reales, predicciones)
        if micro_f1 > mejor_micro_f1:
            mejor_umbral, mejor_micro_f1 = float(umbral), micro_f1
    return mejor_umbral, mejor_micro_f1


def buscar_umbrales_por_marco(probabilidades, marcos_reales, umbral_inicial, candidatos=None, rondas=2):
    """
    Ajusta un umbral distinto para cada marco, uno a la vez, partiendo del umbral global.
    En cada paso se conserva el valor que más mejora el micro F1 oficial del conjunto completo.
    """
    if candidatos is None:
        candidatos = np.round(np.arange(0.05, 0.80, 0.025), 3)
    umbrales = np.full(probabilidades.shape[1], umbral_inicial, dtype=float)
    for _ in range(rondas):
        for indice_marco in range(probabilidades.shape[1]):
            mejor_valor, mejor_micro_f1 = umbrales[indice_marco], -1.0
            for candidato in candidatos:
                umbrales[indice_marco] = candidato
                predicciones = convertir_matriz_a_listas(aplicar_umbrales(probabilidades, umbrales))
                micro_f1, _ = calcular_f1_oficial(marcos_reales, predicciones)
                if micro_f1 > mejor_micro_f1:
                    mejor_valor, mejor_micro_f1 = candidato, micro_f1
            umbrales[indice_marco] = mejor_valor
    return umbrales


def suavizar_por_articulo(probabilidades, documentos, peso):
    """
    Mezcla la probabilidad de cada marco en un párrafo con la probabilidad promedio de ese marco
    en todo su artículo: (1 - peso) * párrafo + peso * promedio del artículo.

    Aprovecha que los marcos se repiten mucho dentro de un mismo artículo. Solo usa las probabilidades
    predichas para los demás párrafos, nunca sus etiquetas, así que se puede aplicar a artículos nuevos.
    """
    if peso == 0:
        return probabilidades
    documentos = np.asarray(documentos)
    promedio = np.zeros_like(probabilidades)
    for documento in np.unique(documentos):
        filas = documentos == documento
        promedio[filas] = probabilidades[filas].mean(axis=0)
    return (1 - peso) * probabilidades + peso * promedio


def decidir_marcos(probabilidades, umbral, probabilidad_sin_marco=None, umbral_sin_marco=None):
    """
    Convierte probabilidades en marcos: se asigna cada marco que supera el umbral, salvo en los párrafos
    en los que el clasificador de None está seguro de que no hay marco (probabilidad >= umbral_sin_marco).
    """
    prediccion = aplicar_umbrales(probabilidades, umbral)
    if probabilidad_sin_marco is not None:
        prediccion[np.asarray(probabilidad_sin_marco) >= umbral_sin_marco] = 0
    return prediccion


def buscar_umbrales_con_sin_marco(probabilidades, probabilidad_sin_marco, marcos_reales,
                                  candidatos=None, candidatos_sin_marco=None):
    """Busca la pareja (umbral de marcos, umbral de None) que maximiza el micro F1 oficial."""
    if candidatos is None:
        candidatos = np.round(np.arange(0.25, 0.70, 0.02), 2)
    if candidatos_sin_marco is None:
        candidatos_sin_marco = np.round(np.arange(0.40, 0.95, 0.05), 2)
    mejor = (0.5, 1.0, -1.0)
    for umbral in candidatos:
        for umbral_sin_marco in candidatos_sin_marco:
            prediccion = decidir_marcos(probabilidades, umbral, probabilidad_sin_marco, umbral_sin_marco)
            micro_f1, _ = calcular_f1_oficial(marcos_reales, convertir_matriz_a_listas(prediccion))
            if micro_f1 > mejor[2]:
                mejor = (float(umbral), float(umbral_sin_marco), micro_f1)
    return mejor


def escribir_archivo_predicciones(datos, marcos_predichos, ruta_salida):
    """Escribe las predicciones en el formato oficial: documento, inicio, fin y marcos separados por tabuladores."""
    with open(ruta_salida, "w", encoding="utf-8") as archivo:
        for (_, fila), marcos in zip(datos.iterrows(), marcos_predichos):
            campos = [fila["id_documento"], str(fila["inicio"]), str(fila["fin"])] + list(marcos)
            archivo.write("\t".join(campos) + "\n")


def escribir_archivo_referencia(datos, ruta_salida):
    """Escribe las etiquetas reales en el mismo formato, para usarlas con el evaluador oficial."""
    escribir_archivo_predicciones(datos, datos["marcos"].tolist(), ruta_salida)

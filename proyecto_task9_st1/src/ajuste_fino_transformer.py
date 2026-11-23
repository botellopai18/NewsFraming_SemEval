"""
Ajuste fino (fine-tuning) de un transformer RoBERTa para la subtarea 1.

Este script va más allá de lo visto en el curso: en lugar de construir las características a mano,
se reentrena un modelo de lenguaje preentrenado para que aprenda directamente a asignar marcos a cada párrafo.

Los pesos de RoBERTa se toman del paquete en_core_web_trf de spaCy, porque es una forma de obtener
el modelo sin depender de Hugging Face. Esos pesos parten de roberta-base, pero spaCy los volvió a entrenar
para etiquetado gramatical, análisis de dependencias y entidades nombradas, así que no son idénticos al
roberta-base original.

Uso desde la carpeta del proyecto:
    python src/ajuste_fino_transformer.py --semilla 42 --epocas 12

Funciona en CPU (lento, cerca de una hora) y aprovecha la GPU si está disponible.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
import torch
from curated_transformers.models.attention import AttentionMask

RUTA_PROYECTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUTA_PROYECTO / "src"))

from carga_datos import MARCOS, leer_anotaciones_y_documentos, leer_archivo_con_parrafos  # noqa: E402
from evaluacion import (  # noqa: E402
    aplicar_umbrales,
    buscar_umbral_global,
    calcular_f1_oficial,
    convertir_a_matriz_binaria,
    convertir_matriz_a_listas,
)

# Identificadores especiales del vocabulario de RoBERTa
ID_INICIO, ID_RELLENO, ID_FIN = 0, 1, 2


def fijar_semillas(semilla):
    """Fija las semillas para que el resultado sea reproducible en la misma máquina."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def cargar_roberta_de_spacy():
    """Extrae el codificador de PyTorch y el tokenizador de bytes del paquete en_core_web_trf."""
    modelo_spacy = spacy.load("en_core_web_trf")
    modelo_thinc = modelo_spacy.get_pipe("transformer").model
    capa_pytorch = [capa for capa in modelo_thinc.walk() if capa.shims][0]
    codificador = capa_pytorch.shims[0]._model
    capa_tokenizador = [capa for capa in modelo_thinc.walk() if capa.name == "byte_bpe_encoder"][0]
    tokenizador = capa_tokenizador.attrs["byte_bpe_processor"]
    return codificador, tokenizador


class ClasificadorDeMarcos(torch.nn.Module):
    """Codificador RoBERTa seguido de una capa lineal con una salida por marco."""

    def __init__(self, codificador, numero_marcos, probabilidad_dropout=0.1):
        super().__init__()
        self.codificador = codificador
        self.dropout = torch.nn.Dropout(probabilidad_dropout)
        self.capa_salida = torch.nn.Linear(768, numero_marcos)

    def forward(self, identificadores, mascara):
        estados = self.codificador(identificadores, attention_mask=AttentionMask(mascara)).last_hidden_layer_states
        # Se usa el vector del token inicial <s>, que resume toda la secuencia
        vector_inicio = estados[:, 0]
        return self.capa_salida(self.dropout(vector_inicio))


def tokenizar(textos, tokenizador, longitud_maxima):
    """Convierte cada texto en identificadores de RoBERTa con <s> al inicio y </s> al final."""
    secuencias = []
    for texto in textos:
        identificadores = tokenizador.encode_as_ids(texto)[: longitud_maxima - 2]
        secuencias.append([ID_INICIO] + identificadores + [ID_FIN])
    return secuencias


def armar_lote(secuencias, indices):
    """Rellena las secuencias del lote hasta la longitud de la más larga y crea la máscara de atención."""
    longitud = max(len(secuencias[i]) for i in indices)
    identificadores = torch.full((len(indices), longitud), ID_RELLENO, dtype=torch.long)
    mascara = torch.zeros((len(indices), longitud), dtype=torch.bool)
    for fila, indice in enumerate(indices):
        secuencia = secuencias[indice]
        identificadores[fila, : len(secuencia)] = torch.tensor(secuencia)
        mascara[fila, : len(secuencia)] = True
    return identificadores, mascara


def crear_lotes_por_longitud(secuencias, tamano_lote, generador):
    """
    Agrupa párrafos de longitud parecida en el mismo lote para rellenar menos y entrenar más rápido.
    El orden de los lotes se mezcla en cada época.
    """
    orden = np.argsort([len(s) + generador.random() * 8 for s in secuencias])
    lotes = [orden[i: i + tamano_lote].tolist() for i in range(0, len(orden), tamano_lote)]
    generador.shuffle(lotes)
    return lotes


@torch.no_grad()
def predecir_probabilidades(modelo, secuencias, dispositivo, tamano_lote=32):
    """Devuelve la probabilidad de cada marco para cada párrafo."""
    modelo.eval()
    probabilidades = np.zeros((len(secuencias), len(MARCOS)))
    orden = np.argsort([len(s) for s in secuencias])
    for inicio in range(0, len(orden), tamano_lote):
        indices = orden[inicio: inicio + tamano_lote].tolist()
        identificadores, mascara = armar_lote(secuencias, indices)
        salida = modelo(identificadores.to(dispositivo), mascara.to(dispositivo))
        probabilidades[indices] = torch.sigmoid(salida).cpu().numpy()
    return probabilidades


def separar_documentos_validacion(datos, proporcion, semilla):
    """Elige al azar un porcentaje de artículos completos para validación."""
    documentos = sorted(datos["id_documento"].unique())
    generador = np.random.default_rng(semilla)
    numero_validacion = max(1, int(round(len(documentos) * proporcion)))
    documentos_validacion = set(generador.choice(documentos, numero_validacion, replace=False))
    es_validacion = datos["id_documento"].isin(documentos_validacion).to_numpy()
    return es_validacion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--epocas", type=int, default=6)
    parser.add_argument("--tasa_aprendizaje", type=float, default=3e-5)
    parser.add_argument("--tamano_lote", type=int, default=16)
    parser.add_argument("--longitud_maxima", type=int, default=192)
    parser.add_argument("--proporcion_validacion", type=float, default=0.15)
    argumentos = parser.parse_args()
    # Nombre con el que se guardan los archivos de esta corrida
    sufijo = f"epocas_{argumentos.epocas}_semilla_{argumentos.semilla}"

    fijar_semillas(argumentos.semilla)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    carpeta_resultados = RUTA_PROYECTO / "resultados" / "transformer"
    carpeta_resultados.mkdir(parents=True, exist_ok=True)

    # Leer los datos de entrenamiento (lote 2) y el conjunto de prueba (dev etiquetado)
    datos = leer_archivo_con_parrafos(
        RUTA_PROYECTO / "datos/entrenamiento/subtask-1-annotations-with-paragraphs_EN.txt", "lote_2"
    )
    datos_prueba = leer_anotaciones_y_documentos(
        RUTA_PROYECTO / "datos/dev_etiquetado/subtask-1-annotations-dev_EN.txt",
        RUTA_PROYECTO / "datos/dev_etiquetado/documentos",
        "dev",
    )

    # Reservar artículos completos para elegir la época y el umbral
    es_validacion = separar_documentos_validacion(datos, argumentos.proporcion_validacion, argumentos.semilla)
    datos_entrenamiento = datos[~es_validacion].reset_index(drop=True)
    datos_validacion = datos[es_validacion].reset_index(drop=True)
    print(f"Párrafos de entrenamiento: {len(datos_entrenamiento)}, validación: {len(datos_validacion)}, "
          f"prueba: {len(datos_prueba)}", flush=True)

    codificador, tokenizador = cargar_roberta_de_spacy()
    modelo = ClasificadorDeMarcos(codificador, len(MARCOS)).to(dispositivo)

    secuencias_entrenamiento = tokenizar(datos_entrenamiento["texto"], tokenizador, argumentos.longitud_maxima)
    secuencias_validacion = tokenizar(datos_validacion["texto"], tokenizador, argumentos.longitud_maxima)
    secuencias_prueba = tokenizar(datos_prueba["texto"], tokenizador, argumentos.longitud_maxima)
    etiquetas_entrenamiento = torch.tensor(convertir_a_matriz_binaria(datos_entrenamiento["marcos"]), dtype=torch.float)

    # Dar más peso a los ejemplos positivos de los marcos poco frecuentes, con un tope para no exagerar
    positivos = etiquetas_entrenamiento.sum(0)
    negativos = len(etiquetas_entrenamiento) - positivos
    peso_positivos = torch.clamp((negativos / positivos.clamp(min=1)) ** 0.5, max=4.0).to(dispositivo)
    funcion_perdida = torch.nn.BCEWithLogitsLoss(pos_weight=peso_positivos)

    generador = np.random.default_rng(argumentos.semilla)
    pasos_por_epoca = int(np.ceil(len(secuencias_entrenamiento) / argumentos.tamano_lote))
    pasos_totales = pasos_por_epoca * argumentos.epocas
    pasos_calentamiento = int(0.1 * pasos_totales)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=argumentos.tasa_aprendizaje, weight_decay=0.01)
    programador = torch.optim.lr_scheduler.LambdaLR(
        optimizador,
        lambda paso: min((paso + 1) / max(1, pasos_calentamiento), max(0.0, (pasos_totales - paso) / max(1, pasos_totales - pasos_calentamiento))),
    )

    historial = []
    mejor_micro_f1 = -1.0
    marcos_validacion = datos_validacion["marcos"].tolist()
    inicio_entrenamiento = time.time()
    for epoca in range(1, argumentos.epocas + 1):
        modelo.train()
        perdida_acumulada = 0.0
        for indices in crear_lotes_por_longitud(secuencias_entrenamiento, argumentos.tamano_lote, generador):
            identificadores, mascara = armar_lote(secuencias_entrenamiento, indices)
            salida = modelo(identificadores.to(dispositivo), mascara.to(dispositivo))
            perdida = funcion_perdida(salida, etiquetas_entrenamiento[indices].to(dispositivo))
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizador.step()
            programador.step()
            optimizador.zero_grad()
            perdida_acumulada += perdida.item() * len(indices)

        # Evaluar en validación con el umbral que mejor funciona en esta época
        probabilidades_validacion = predecir_probabilidades(modelo, secuencias_validacion, dispositivo)
        umbral, micro_f1_validacion = buscar_umbral_global(probabilidades_validacion, marcos_validacion)
        micro_f1_05, _ = calcular_f1_oficial(
            marcos_validacion, convertir_matriz_a_listas(aplicar_umbrales(probabilidades_validacion, 0.5))
        )
        registro = {
            "epoca": epoca,
            "perdida_entrenamiento": perdida_acumulada / len(secuencias_entrenamiento),
            "micro_f1_validacion_umbral_05": micro_f1_05,
            "micro_f1_validacion_mejor_umbral": micro_f1_validacion,
            "mejor_umbral": umbral,
            "minutos_transcurridos": (time.time() - inicio_entrenamiento) / 60,
        }
        historial.append(registro)
        print(json.dumps(registro), flush=True)

        # Guardar las predicciones de la mejor época según validación (nunca según la prueba)
        if micro_f1_validacion > mejor_micro_f1:
            mejor_micro_f1 = micro_f1_validacion
            probabilidades_prueba = predecir_probabilidades(modelo, secuencias_prueba, dispositivo)
            np.save(carpeta_resultados / f"probabilidades_validacion_{sufijo}.npy", probabilidades_validacion)
            np.save(carpeta_resultados / f"probabilidades_prueba_{sufijo}.npy", probabilidades_prueba)
            datos_validacion[["id_documento", "inicio", "fin"]].to_csv(
                carpeta_resultados / f"parrafos_validacion_{sufijo}.csv", index=False
            )
            with open(carpeta_resultados / f"configuracion_{sufijo}.json", "w") as archivo:
                json.dump({**vars(argumentos), "mejor_epoca": epoca, "mejor_umbral": umbral,
                           "micro_f1_validacion": micro_f1_validacion}, archivo, indent=2)

    pd.DataFrame(historial).to_csv(carpeta_resultados / f"historial_{sufijo}.csv", index=False)


if __name__ == "__main__":
    main()

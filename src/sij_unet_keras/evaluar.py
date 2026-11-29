
"""Evaluación U-Net Keras frente a MedSAM2 en pacientes TEST."""

import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from sij_medsam2.datos import (
    casos_seleccionados,
    leer_veredictos,
    stir_preprocesada,
)
from sij_medsam2.pistas import cortes_evaluacion, cortes_pista
from sij_medsam2.registro import mascara_experta
from sij_prep.io import repo_root
from sij_unet.particiones import TEST, verificar_particiones
from .datos import CLASES


def conteos(pred, real, clase):
    p = pred == clase
    r = real == clase

    tp = int(np.sum(p & r))
    fp = int(np.sum(p & ~r))
    fn = int(np.sum(~p & r))

    return tp, fp, fn


def puntajes(tp, fp, fn):
    den = 2 * tp + fp + fn

    dice = (
        2 * tp / den
        if den else np.nan
    )

    iou = (
        tp / (tp + fp + fn)
        if tp + fp + fn else np.nan
    )

    return dice, iou


def guardar_csv(ruta, filas):
    with ruta.open(
        "w", encoding="utf-8", newline=""
    ) as archivo:
        writer = csv.DictWriter(
            archivo,
            fieldnames=filas[0].keys(),
        )
        writer.writeheader()
        writer.writerows(filas)


def guardar_figura(img, real, medsam, unet, ruta, titulo):
    fig, axs = plt.subplots(
        1, 4, figsize=(15, 4)
    )

    mascaras = [
        None,
        real,
        medsam,
        unet,
    ]

    nombres = [
        "STIR",
        "Referencia experta",
        "MedSAM2",
        "U-Net Keras",
    ]

    for ax, mascara, nombre in zip(
        axs, mascaras, nombres
    ):
        ax.imshow(
            img,
            cmap="gray",
            vmin=0,
            vmax=255,
        )

        if mascara is not None:
            ax.imshow(
                np.ma.masked_where(
                    mascara == 0, mascara
                ),
                cmap="tab10",
                vmin=0,
                vmax=9,
                alpha=0.45,
            )

        ax.set_title(nombre)
        ax.axis("off")

    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def evaluar(modo):
    verificar_particiones()

    ruta_modelo = (
        repo_root()
        / f"resultados/unet/keras/{modo}/mejor_modelo.keras"
    )

    if not ruta_modelo.is_file():
        raise FileNotFoundError(
            f"Entrena primero: {ruta_modelo}"
        )

    model = tf.keras.models.load_model(
        ruta_modelo,
        compile=False,
    )

    if (
        model.input_shape[1:] != (400, 400, 1)
        or model.output_shape[-1] != 4
    ):
        raise ValueError(
            "La entrada o salida del modelo no coincide"
        )

    metadata = {
        c["n"]: c
        for c in casos_seleccionados(
            "kaggle", leer_veredictos()
        )
    }

    salida = (
        repo_root()
        / "resultados/unet/keras"
        / modo
        / "test"
    )
    salida.mkdir(parents=True, exist_ok=True)

    filas = []

    for n in TEST:
        img = stir_preprocesada(n, "kaggle")
        real = mascara_experta(n)

        ruta_medsam = (
            repo_root()
            / f"data/processed/medsam2/kaggle/STIR_{n}_k1.npz"
        )

        if not ruta_medsam.is_file():
            raise FileNotFoundError(
                f"Falta {ruta_medsam}"
            )

        with np.load(ruta_medsam) as archivo:
            medsam = archivo["pred"]

        if (
            img.shape != real.shape
            or img.shape != medsam.shape
        ):
            raise ValueError(
                f"STIR_{n}: dimensiones incompatibles"
            )

        nucleo = sorted(metadata[n]["nucleo"])
        pistas = cortes_pista(nucleo, "k1")

        # Nunca evaluar los cortes que MedSAM2 recibió
        indices = cortes_evaluacion(
            nucleo, pistas
        )

        x = (
            img[indices, ..., None].astype(np.float32)
            / 255.0
        )

        predicciones = model.predict(
            x,
            batch_size=1,
            verbose=0,
        )

        preds = np.argmax(
            predicciones, axis=-1
        ).astype(np.uint8)

        if preds.shape != real[indices].shape:
            raise ValueError(
                f"STIR_{n}: predicción desalineada"
            )

        modelos = (
            ("MedSAM2", medsam[indices]),
            ("U-Net Keras", preds),
        )

        # Métricas por paciente y estructura
        for nombre, pred_vol in modelos:
            for clase in (1, 2, 3):
                tp, fp, fn = conteos(
                    pred_vol,
                    real[indices],
                    clase,
                )

                dice, iou = puntajes(
                    tp, fp, fn
                )

                filas.append({
                    "caso": n,
                    "paciente": metadata[n]["paciente"],
                    "modelo": nombre,
                    "clase": CLASES[clase],
                    "dice": dice,
                    "iou": iou,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                })

        # Imagen comparativa del corte central evaluable
        i = len(indices) // 2

        guardar_figura(
            img[indices[i]],
            real[indices[i]],
            medsam[indices[i]],
            preds[i],
            salida / f"STIR_{n}_corte_{indices[i]}.png",
            f"STIR_{n} · corte {indices[i]}",
        )

    guardar_csv(
        salida / "por_caso.csv",
        filas,
    )

    # Promedio por clase entre los casos de TEST
    resumen = []

    for modelo in ("MedSAM2", "U-Net Keras"):
        for clase in (1, 2, 3):
            sub = [
                fila for fila in filas
                if fila["modelo"] == modelo
                and fila["clase"] == CLASES[clase]
            ]

            dices = [
                fila["dice"] for fila in sub
                if np.isfinite(fila["dice"])
            ]

            ious = [
                fila["iou"] for fila in sub
                if np.isfinite(fila["iou"])
            ]

            resumen.append({
                "modelo": modelo,
                "clase": CLASES[clase],
                "dice_medio_casos": (
                    float(np.mean(dices))
                    if dices else np.nan
                ),
                "iou_medio_casos": (
                    float(np.mean(ious))
                    if ious else np.nan
                ),
            })

    guardar_csv(
        salida / "resumen.csv",
        resumen,
    )

    print("\nResultados TEST por clase:")

    for fila in resumen:
        print(
            f"{fila['modelo']:12s} | "
            f"{fila['clase']:20s} | "
            f"Dice {fila['dice_medio_casos']:.3f} | "
            f"IoU {fila['iou_medio_casos']:.3f}"
        )

    print("\nResultados guardados en:", salida)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--modo",
        choices=("nucleo", "todos"),
        default="nucleo",
    )

    args = parser.parse_args()
    evaluar(args.modo)


if __name__ == "__main__":
    main()

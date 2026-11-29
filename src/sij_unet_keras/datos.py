
"""Pares STIR/MedSAM2. No usa ROI ni incluye cortes usados como pistas."""

import numpy as np

from sij_medsam2.datos import (
    casos_seleccionados,
    leer_veredictos,
    stir_preprocesada,
)
from sij_medsam2.pistas import cortes_evaluacion, cortes_pista
from sij_prep.io import repo_root


TAMANO = (400, 400)

CLASES = {
    0: "Fondo",
    1: "Ilíaco",
    2: "Sacro",
    3: "Ilíaco contralateral",
}


def cargar_pares(casos: list[int], modo: str):
    """
    Devuelve:
      X: (N,400,400,1), float32 en [0,1]
      Y: (N,400,400,1), etiquetas 0,1,2,3
      origen: lista de (caso, corte)
    """

    if modo not in ("nucleo", "todos"):
        raise ValueError("modo debe ser 'nucleo' o 'todos'")

    metadata = {
        c["n"]: c
        for c in casos_seleccionados(
            "kaggle", leer_veredictos()
        )
    }

    xs = []
    ys = []
    origen = []

    for n in casos:
        if n not in metadata:
            raise ValueError(
                f"STIR_{n} no está entre los casos seleccionados"
            )

        # Misma preparación de imágenes que MedSAM2
        img = stir_preprocesada(n, "kaggle")

        # Máscaras generadas por MedSAM2 usando one-shot
        ruta = (
            repo_root()
            / f"data/processed/medsam2/kaggle/STIR_{n}_k1.npz"
        )

        if not ruta.is_file():
            raise FileNotFoundError(
                f"Falta {ruta}. Primero ejecuta MedSAM2 k1."
            )

        with np.load(ruta) as archivo:
            mask = archivo["pred"]

        # Comprobar alineación y etiquetas
        if img.shape != mask.shape or img.shape[1:] != TAMANO:
            raise ValueError(
                f"STIR_{n}: imágenes {img.shape}, máscaras {mask.shape}"
            )

        if not np.isin(mask, list(CLASES)).all():
            raise ValueError(
                f"STIR_{n}: etiquetas distintas de 0,1,2,3"
            )

        nucleo = sorted(metadata[n]["nucleo"])
        pistas = set(cortes_pista(nucleo, "k1"))

        if modo == "nucleo":
            # Solo cortes del núcleo que MedSAM2 no recibió como pistas
            indices = cortes_evaluacion(
                nucleo, sorted(pistas)
            )
        else:
            # Todos los cortes, excepto las pistas
            indices = [
                i for i in range(img.shape[0])
                if i not in pistas
            ]

        if not indices or pistas.intersection(indices):
            raise ValueError(
                f"STIR_{n}: índices inválidos"
            )

        for k in indices:
            # Imagen completa, sin ROI
            imagen = (
                img[k, ..., None].astype(np.float32) / 255.0
            )

            etiqueta = (
                mask[k, ..., None].astype(np.uint8)
            )

            xs.append(imagen)
            ys.append(etiqueta)
            origen.append((n, k))

    return np.stack(xs), np.stack(ys), origen


def describir_etiquetas(y: np.ndarray, nombre: str):
    etiquetas, conteos = np.unique(y, return_counts=True)

    print(f"\n{nombre}: {len(y)} cortes")

    for clase in CLASES:
        cantidad = (
            int(conteos[etiquetas.tolist().index(clase)])
            if clase in etiquetas
            else 0
        )

        print(
            f"  {CLASES[clase]}: "
            f"{cantidad:,} píxeles "
            f"({cantidad / y.size:.2%})"
        )

    vacios = int(
        np.sum(
            np.all(y[..., 0] == 0, axis=(1, 2))
        )
    )

    print(
        f"  Cortes sin hueso etiquetado: "
        f"{vacios}/{len(y)}"
    )

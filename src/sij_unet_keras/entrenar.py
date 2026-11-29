
"""
Entrenamiento de U-Net con Keras.

Proyecto: Segmentación de estructuras óseas sacroilíacas.

- Arquitectura basada en el laboratorio 5.1.
- Entrenamiento con máscaras generadas por MedSAM2 (one-shot).
- Imágenes completas de 400x400, sin ROI fija.
- Separación de pacientes para TRAIN, VAL y TEST.
- Pérdida combinada: Cross-Entropy ponderada + Dice.
- Métricas de segmentación que excluyen el fondo.
"""

import argparse
import csv

import numpy as np
import tensorflow as tf

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)

from sij_prep.io import repo_root
from sij_unet.particiones import (
    TRAIN,
    VAL,
    verificar_particiones,
)

from .datos import (
    cargar_pares,
    describir_etiquetas,
)
from .modelo import build_unet


# ============================================================
# CONFIGURACIÓN
# ============================================================

N_CLASSES = 4

# 0: Fondo
# 1: Ilíaco
# 2: Sacro
# 3: Ilíaco contralateral


# ============================================================
# MÉTRICAS
# ============================================================

@tf.keras.utils.register_keras_serializable(package="SIJ")
class MeanIoUArgmax(tf.keras.metrics.MeanIoU):
    """
    Calcula IoU usando la clase más probable de cada píxel.
    Incluye las cuatro clases, también el fondo.
    """

    def update_state(
        self,
        y_true,
        y_pred,
        sample_weight=None,
    ):
        y_pred_labels = tf.argmax(
            y_pred,
            axis=-1,
        )

        y_true_labels = tf.cast(
            y_true[..., 0],
            tf.int32,
        )

        return super().update_state(
            y_true_labels,
            y_pred_labels,
            sample_weight=sample_weight,
        )


@tf.keras.utils.register_keras_serializable(package="SIJ")
def dice_sin_fondo(y_true, y_pred):
    """
    Dice de las clases óseas:
    ilíaco, sacro e ilíaco contralateral.

    Excluye el fondo para evitar métricas engañosas.
    """

    # Etiquetas reales en formato one-hot
    real = tf.one_hot(
        tf.cast(y_true[..., 0], tf.int32),
        depth=N_CLASSES,
        dtype=tf.float32,
    )[..., 1:]

    # Convertir probabilidades a clases
    pred_labels = tf.argmax(
        y_pred,
        axis=-1,
    )

    pred = tf.one_hot(
        pred_labels,
        depth=N_CLASSES,
        dtype=tf.float32,
    )[..., 1:]

    # Intersección por clase
    interseccion = tf.reduce_sum(
        real * pred,
        axis=(0, 1, 2),
    )

    # Suma de píxeles por clase
    denominador = tf.reduce_sum(
        real + pred,
        axis=(0, 1, 2),
    )

    dice = (
        2.0 * interseccion + 1e-6
    ) / (
        denominador + 1e-6
    )

    # Ignorar clases ausentes en ambos conjuntos
    presentes = denominador > 0

    dice_validos = tf.where(
        presentes,
        dice,
        0.0,
    )

    return tf.reduce_sum(
        dice_validos
    ) / tf.maximum(
        tf.reduce_sum(
            tf.cast(presentes, tf.float32)
        ),
        1.0,
    )


# ============================================================
# FUNCIÓN DE PÉRDIDA BALANCEADA
# ============================================================

@tf.keras.utils.register_keras_serializable(package="SIJ")
class LossBalanceada(tf.keras.losses.Loss):
    """
    Combina:

    1. Cross-Entropy ponderada por frecuencia de clase.
    2. Dice suave para favorecer el solapamiento.

    Los pesos se calculan utilizando únicamente TRAIN.
    """

    def __init__(
        self,
        pesos_clase,
        name="loss_balanceada",
        **kwargs,
    ):
        super().__init__(
            name=name,
            **kwargs,
        )

        self.pesos_clase = [
            float(p) for p in pesos_clase
        ]

    def call(self, y_true, y_pred):

        etiquetas = tf.cast(
            y_true[..., 0],
            tf.int32,
        )

        pesos = tf.constant(
            self.pesos_clase,
            dtype=tf.float32,
        )

        # ----------------------------------------
        # 1. Cross-Entropy ponderada
        # ----------------------------------------

        ce = tf.keras.losses.sparse_categorical_crossentropy(
            etiquetas,
            y_pred,
        )

        pesos_pixeles = tf.gather(
            pesos,
            etiquetas,
        )

        ce_ponderada = tf.reduce_sum(
            ce * pesos_pixeles
        ) / (
            tf.reduce_sum(pesos_pixeles) + 1e-7
        )

        # ----------------------------------------
        # 2. Dice suave sin fondo
        # ----------------------------------------

        real = tf.one_hot(
            etiquetas,
            depth=N_CLASSES,
            dtype=tf.float32,
        )[..., 1:]

        # Utilizar probabilidades, no argmax
        pred = tf.cast(
            y_pred[..., 1:],
            tf.float32,
        )

        interseccion = tf.reduce_sum(
            real * pred,
            axis=(0, 1, 2),
        )

        denominador = tf.reduce_sum(
            real + pred,
            axis=(0, 1, 2),
        )

        dice_por_clase = (
            2.0 * interseccion + 1e-6
        ) / (
            denominador + 1e-6
        )

        dice_medio = tf.reduce_mean(
            dice_por_clase
        )

        loss_dice = 1.0 - dice_medio

        # ----------------------------------------
        # 3. Pérdida combinada
        # ----------------------------------------

        return ce_ponderada + loss_dice

    def get_config(self):
        config = super().get_config()

        config.update({
            "pesos_clase": self.pesos_clase,
        })

        return config


# ============================================================
# CALCULAR PESOS DE CLASES
# ============================================================

def calcular_pesos(y_train):
    """
    Calcula pesos según las frecuencias en TRAIN.

    Las clases minoritarias reciben mayor peso.
    Se limita el peso máximo para evitar valores
    excesivos en clases poco frecuentes.
    """

    etiquetas = (
        y_train[..., 0]
        .ravel()
        .astype(np.int64)
    )

    conteos = np.bincount(
        etiquetas,
        minlength=N_CLASSES,
    )

    frecuencias = (
        conteos / conteos.sum()
    )

    # Comparar cada clase con la frecuencia del fondo
    pesos = np.sqrt(
        frecuencias[0]
        / np.maximum(frecuencias, 1e-6)
    )

    pesos = np.clip(
        pesos,
        1.0,
        12.0,
    ).astype(np.float32)

    print("\nDistribución de clases en TRAIN:")

    nombres = [
        "Fondo",
        "Ilíaco",
        "Sacro",
        "Ilíaco contralateral",
    ]

    for i, nombre in enumerate(nombres):
        print(
            f"  {nombre}: "
            f"{frecuencias[i]:.2%} "
            f"| Peso: {pesos[i]:.3f}"
        )

    if np.any(conteos[1:] == 0):
        print(
            "\nADVERTENCIA: alguna clase ósea no "
            "aparece en TRAIN. El modelo no podrá "
            "aprender esa clase correctamente."
        )

    return pesos


# ============================================================
# PREPARAR DATASETS
# ============================================================

def a_dataset(
    x,
    y,
    batch,
    entrenando=False,
):
    """
    Convierte los arreglos NumPy en datasets
    de TensorFlow.
    """

    ds = tf.data.Dataset.from_tensor_slices(
        (x, y)
    )

    if entrenando:
        ds = ds.shuffle(
            buffer_size=len(x),
            seed=42,
            reshuffle_each_iteration=True,
        )

    ds = ds.batch(batch)

    ds = ds.prefetch(
        tf.data.AUTOTUNE
    )

    return ds


# ============================================================
# ENTRENAMIENTO
# ============================================================

def entrenar(
    modo="nucleo",
    epocas=30,
    batch=1,
):

    # Reproducibilidad
    tf.keras.utils.set_random_seed(42)

    print("\n====================================")
    print("ENTRENAMIENTO U-NET KERAS")
    print("====================================")

    print(f"Modo: {modo}")
    print(f"Épocas máximas: {epocas}")
    print(f"Batch size: {batch}")

    # ----------------------------------------
    # 1. Verificar particiones
    # ----------------------------------------

    verificar_particiones()

    # ----------------------------------------
    # 2. Cargar imágenes y máscaras
    # ----------------------------------------

    print("\nCargando datos de entrenamiento...")

    x_tr, y_tr, _ = cargar_pares(
        TRAIN,
        modo,
    )

    print("Cargando datos de validación...")

    # Misma validación para ambos experimentos
    x_val, y_val, _ = cargar_pares(
        VAL,
        "nucleo",
    )

    print("\nDimensiones:")
    print("X train:", x_tr.shape)
    print("Y train:", y_tr.shape)
    print("X val:", x_val.shape)
    print("Y val:", y_val.shape)

    describir_etiquetas(
        y_tr,
        "TRAIN",
    )

    describir_etiquetas(
        y_val,
        "VAL",
    )

    # ----------------------------------------
    # 3. Calcular pesos de clases
    # ----------------------------------------

    pesos = calcular_pesos(y_tr)

    # ----------------------------------------
    # 4. Crear datasets
    # ----------------------------------------

    train_ds = a_dataset(
        x_tr,
        y_tr,
        batch,
        entrenando=True,
    )

    val_ds = a_dataset(
        x_val,
        y_val,
        batch,
        entrenando=False,
    )

    # ----------------------------------------
    # 5. Construir U-Net
    # ----------------------------------------

    print("\nConstruyendo arquitectura U-Net...")

    model = build_unet(
        input_shape=(400, 400, 1),
        n_classes=N_CLASSES,
        dropout_rate=0.0,
    )

    model.summary()

    # ----------------------------------------
    # 6. Compilar
    # ----------------------------------------

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss=LossBalanceada(pesos),
        metrics=[
            "accuracy",
            MeanIoUArgmax(
                num_classes=N_CLASSES,
                name="mean_iou",
            ),
            dice_sin_fondo,
        ],
    )

    # ----------------------------------------
    # 7. Crear carpeta de resultados
    # ----------------------------------------

    salida = (
        repo_root()
        / "resultados/unet/keras"
        / modo
    )

    salida.mkdir(
        parents=True,
        exist_ok=True,
    )

    ruta_modelo = (
        salida / "mejor_modelo.keras"
    )

    # ----------------------------------------
    # 8. Callbacks
    # ----------------------------------------

    callbacks = [
        ModelCheckpoint(
            filepath=str(ruta_modelo),
            monitor="val_dice_sin_fondo",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),

    tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1,
        ),
]

    # ----------------------------------------
    # 9. Entrenar
    # ----------------------------------------

    print("\nIniciando entrenamiento...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epocas,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )

    # ----------------------------------------
    # 10. Guardar historial
    # ----------------------------------------

    ruta_csv = (
        salida / "historial.csv"
    )

    with ruta_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as archivo:

        writer = csv.writer(archivo)

        keys = list(
            history.history.keys()
        )

        writer.writerow([
            "epoca",
            *keys,
        ])

        num_epocas = len(
            history.history[keys[0]]
        )

        for i in range(num_epocas):

            writer.writerow([
                i + 1,
                *[
                    history.history[k][i]
                    for k in keys
                ],
            ])

    # ----------------------------------------
    # 11. Resumen final
    # ----------------------------------------

    print("\n====================================")
    print("ENTRENAMIENTO FINALIZADO")
    print("====================================")

    print(
        "Épocas ejecutadas:",
        len(history.history["loss"]),
    )

    print(
        "Mejor val_loss:",
        min(history.history["val_loss"]),
    )

    print(
        "Mejor val_dice_sin_fondo:",
        max(
            history.history[
                "val_dice_sin_fondo"
            ]
        ),
    )

    print(
        "\nMejor modelo guardado en:",
        ruta_modelo,
    )

    print(
        "Historial guardado en:",
        ruta_csv,
    )


# ============================================================
# EJECUCIÓN DESDE TERMINAL
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--modo",
        choices=(
            "nucleo",
            "todos",
        ),
        default="nucleo",
    )

    parser.add_argument(
        "--epocas",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    if args.epocas < 1 or args.batch < 1:
        parser.error(
            "Las épocas y el batch deben ser "
            "mayores que cero."
        )

    entrenar(
        modo=args.modo,
        epocas=args.epocas,
        batch=args.batch,
    )


if __name__ == "__main__":
    main()

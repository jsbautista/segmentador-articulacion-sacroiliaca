
"""
U-Net basada en el laboratorio 5.1.

Adaptaciones:
- Entrada de resonancias STIR (1 canal).
- Segmentación de 4 clases.
- Imágenes completas de 400x400.
- Group Normalization para estabilizar el aprendizaje.
- Dropout configurable.
"""

from tensorflow.keras import Input, Model, layers


def doble_conv(x, filters):
    # Primera convolución
    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
    )(x)

    x = layers.GroupNormalization(
        groups=4,
        axis=-1,
    )(x)

    x = layers.Activation("relu")(x)

    # Segunda convolución
    x = layers.Conv2D(
        filters,
        3,
        padding="same",
        use_bias=False,
    )(x)

    x = layers.GroupNormalization(
        groups=4,
        axis=-1,
    )(x)

    x = layers.Activation("relu")(x)

    return x


def encoder_block(x, filters, dropout_rate):
    f = doble_conv(x, filters)

    p = layers.MaxPool2D(2)(f)

    p = layers.Dropout(
        dropout_rate
    )(p)

    return f, p


def up_block(x, skip, filters, dropout_rate):
    x = layers.Conv2DTranspose(
        filters,
        3,
        strides=2,
        padding="same",
    )(x)

    x = layers.concatenate([x, skip])

    x = layers.Dropout(
        dropout_rate
    )(x)

    return doble_conv(x, filters)


def build_unet(
    input_shape=(400, 400, 1),
    n_classes=4,
    dropout_rate=0.0,
):
    inputs = Input(input_shape)

    # Encoder
    f1, c1 = encoder_block(
        inputs, 16, dropout_rate
    )

    f2, c2 = encoder_block(
        c1, 32, dropout_rate
    )

    f3, c3 = encoder_block(
        c2, 64, dropout_rate
    )

    # Bottleneck
    b = doble_conv(c3, 128)

    # Decoder
    u1 = up_block(
        b, f3, 64, dropout_rate
    )

    u2 = up_block(
        u1, f2, 32, dropout_rate
    )

    u3 = up_block(
        u2, f1, 16, dropout_rate
    )

    # Salida: cuatro clases por pixel
    outputs = layers.Conv2D(
        n_classes,
        1,
        padding="same",
        activation="softmax",
    )(u3)

    return Model(inputs, outputs)

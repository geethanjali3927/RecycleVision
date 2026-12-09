"""Train TensorFlow/Keras EfficientNet-B0 for benchmark comparison."""

import argparse

import tensorflow as tf
from tensorflow import keras
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--config", default="configs/waste_config.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default="models/efficientnet_b0_tf")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as handle:
        classes = yaml.safe_load(handle)["classes"]

    train = keras.utils.image_dataset_from_directory(
        args.train_dir,
        image_size=(224, 224), batch_size=args.batch_size, class_names=classes,
        label_mode="categorical",
    )
    val = keras.utils.image_dataset_from_directory(
        args.val_dir, image_size=(224, 224), batch_size=args.batch_size,
        class_names=classes, label_mode="categorical",
    )
    augment = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.08),
    ])
    base = keras.applications.EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=(224, 224, 3),
    )
    base.trainable = False
    inputs = keras.Input(shape=(224, 224, 3))
    x = augment(inputs)
    x = keras.applications.efficientnet.preprocess_input(x)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    outputs = keras.layers.Dense(len(classes), activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=args.epochs)
    model.save(args.output)


if __name__ == "__main__":
    main()

import argparse
import os
import sys
from pathlib import Path

import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataloader import dataloader as dl
from src.model import model as md

testpath = str(PROJECT_ROOT / 'Dataset/chest_xray/test')
trainpath = str(PROJECT_ROOT / 'Dataset/chest_xray/train')
valpath = str(PROJECT_ROOT / 'Dataset/chest_xray/val')

MODEL_DIR = PROJECT_ROOT / 'model'
modelpath = str(MODEL_DIR / 'model.keras')


class TrainingProgressCallback(tf.keras.callbacks.Callback):
    def __init__(self, on_stage=None, on_epoch=None, should_stop=None):
        super().__init__()
        self.on_stage = on_stage
        self.on_epoch = on_epoch
        self.should_stop = should_stop

    def _stage(self, message, progress=None):
        if self.on_stage:
            self.on_stage(message, progress)

    def _check_stop(self):
        if self.should_stop and self.should_stop():
            self._stage("Training cancelled.", None)
            self.model.stop_training = True
            return True
        return False

    def on_train_begin(self, logs=None):
        self._stage("Starting training...", 40)

    def on_train_batch_begin(self, batch, logs=None):
        self._check_stop()

    def on_epoch_begin(self, epoch, logs=None):
        self._stage(f"Epoch {epoch + 1} in progress...", None)

        if self._check_stop():
            return

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if self.on_epoch:
            self.on_epoch(epoch, logs)
        self._stage(f"Epoch {epoch + 1} complete", None)


def train(epochs=5, on_stage=None, on_epoch=None, should_stop=None):
    if on_stage:
        on_stage("Loading datasets...", 5)
    traindata, valdata, testdata = dl(trainpath, valpath, testpath)

    if on_stage:
        on_stage("Creating model...", 15)
    model = md()

    if on_stage:
        on_stage("Compiling model...", 25)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    if on_stage:
        on_stage(f"Training for {epochs} epochs...", 35)
    history = model.fit(
        traindata,
        validation_data=valdata,
        epochs=epochs,
        callbacks=[
            TrainingProgressCallback(
                on_stage=on_stage,
                on_epoch=on_epoch,
                should_stop=should_stop,
            )
        ],
        verbose=0,
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    if on_stage:
        on_stage(f"Saving model to {modelpath}...", 95)
    model.save(modelpath)

    if on_stage:
        on_stage("Evaluating model...", 97)
    loss, accuracy = model.evaluate(testdata, verbose=0)
    if on_stage:
        on_stage("Training complete.", 100)

    return {
        "loss": loss,
        "accuracy": accuracy,
        "history": history,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train pneumonia detection model')
    parser.add_argument('--epochs', type=int, default=5)
    args = parser.parse_args()

    def cli_stage(message, progress=None):
        print(message, flush=True)

    result = train(args.epochs, on_stage=cli_stage)
    print("Test loss:", result["loss"], flush=True)
    print("Test accuracy:", result["accuracy"], flush=True)

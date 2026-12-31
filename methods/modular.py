"""Compatibility entry point for ModPipe inference with the original checkpoints."""

from pathlib import Path

from methods.modpipe.predict import *
from methods.modpipe.predict import main as predict_main


def main(argv=None):
    predict_main(argv,
                 room_weights=Path('output/yolo-rooms/by-verification/20261228-100044-403/train/weights/best.pt'),
                 item_weights=Path('output/yolo-items/by-verification/20261230-114024-601/train-full-attempt-1/weights/best.pt'))


if __name__ == '__main__':
    main()

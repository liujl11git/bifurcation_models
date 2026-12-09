"""Evaluate the standard-loss recurrent label baseline using the shared CLI."""

from evaluate import main


if __name__ == "__main__":
    main(default_checkpoint="checkpoints/recurrent_label_vanilla.pt")

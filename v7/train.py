"""Use the unchanged V6 optimizer, behavioral cloning objective, and replay."""
from v6.train import main
from .model import FormalPolicy, replay_batch


if __name__ == "__main__":
    main(FormalPolicy, replay_batch)

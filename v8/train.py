"""The original matched behavioral-cloning optimizer with reconstructed instructions."""
from v6.train import main
from .model import Motor, replay_batch


if __name__=="__main__": main(Motor,replay_batch)

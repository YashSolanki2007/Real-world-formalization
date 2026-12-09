"""Write the controlled H200 task manifests."""

import argparse


def row(model, seed=17, fraction=100, steps=1400, passes=0, width=128,
        message=16, cf=1, invariance=0, diagnostics=0):
    return model, seed, fraction, steps, passes, width, message, cf, invariance, diagnostics


def tasks(profile):
    seeds = (17, 29, 43)
    if profile == "pilot-friction":
        for model in "BFGH":
            yield row(model, steps=220)
        for message in (8, 32, 64):
            yield row("F", steps=220, message=message)
    elif profile == "pilot-multi":
        for model in "BFHIJK":
            yield row(model, steps=220, diagnostics=1)
    elif profile in {"friction", "composition", "multi"}:
        for seed in seeds:
            for model in "ABCDEFGHIJK":
                yield row(model, seed, diagnostics=int(profile == "multi"))
            if profile == "multi":
                yield row("H", seed, cf=0)
                yield row("H", seed, invariance=1)
    elif profile in {"sample", "passes"}:
        for seed in seeds:
            for model in "BH":
                for fraction in (1, 5, 10, 25, 50, 100):
                    if fraction == 100 and profile == "sample":
                        continue
                    yield row(model, seed, fraction=fraction, passes=8 if profile == "passes" else 0)
    elif profile == "capacity":
        for seed in seeds:
            for model in "BH":
                for width in (64, 96, 224, 320):
                    yield row(model, seed, width=width)
    elif profile == "compute":
        for seed in seeds:
            yield row("B", seed, steps=3000)
            yield row("H", seed, steps=650)
    elif profile == "convergence":
        for seed in seeds:
            for model in "BH":
                yield row(model, seed, steps=5000)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", choices=("pilot-friction", "pilot-multi", "friction", "composition",
                                         "multi", "sample", "passes", "capacity", "convergence", "compute"))
    args = cli.parse_args()
    for values in tasks(args.profile):
        print(*values, sep="\t")

"""Print reproducible H200 experiment manifests without a Cartesian sweep."""

import argparse


def row(model, seed, strategy="scratch", options="", steps=1800, fraction=100, width=96):
    return model, seed, steps, fraction, width, strategy, options


def tasks(name):
    seeds = (17, 29, 43)
    if name == "pilot":
        for model in "ABEFGHIJL":
            strategy = "joint" if model in "FHJL" else "scratch"
            opts = "--use-facts" if model in "FHJ" else ""
            if model in "EFGH":
                opts += " --diagnostics"
            yield row(model, 17, strategy, opts.strip(), 320)
    elif name == "main":
        for seed in seeds:
            for model in "ABCDEFGHIJKLM":
                strategy = "joint" if model in "FHJL" else "scratch"
                opts = "--use-facts" if model in "FHJ" else ""
                if model in "EFGHIJ" and seed == 17:
                    opts += " --diagnostics"
                yield row(model, seed, strategy, opts.strip())
    elif name == "transfer":
        for seed in seeds:
            controls = (
                ("strict", "--use-facts"),
                ("unrelated", "--use-facts"),
                ("reason", "--use-facts"),
                ("mlm", ""),
                ("joint", "--tag hidden-only"),
                ("pre", "--use-facts"),
                ("frozen", "--use-facts"),
                ("curriculum", "--use-facts"),
            )
            for strategy, opts in controls:
                if seed == 17:
                    opts += " --diagnostics"
                yield row("F", seed, strategy, opts.strip())
    elif name == "architecture":
        for model, strategy, options in (
            ("F", "joint", "--target middle --tag middle"),
            ("F", "joint", "--pooling learned --tag learned"),
            ("F", "joint", "--distill-loss relational --tag relational"),
            ("F", "joint", "--injection initial --tag initial"),
            ("F", "joint", "--no-cf --tag no-cf"),
            ("F", "joint", "--invariance --tag invariance"),
            ("H", "joint", "--experiences 2 --tag exp2"),
            ("H", "joint", "--experiences 4 --tag exp4"),
            ("H", "joint", "--experiences 8 --tag exp8"),
        ):
            yield row(model, 17, strategy, f"{options} --use-facts --diagnostics")
    elif name == "prob":
        for seed in seeds:
            for model in "ABEFN":
                strategy = "joint" if model == "F" else "scratch"
                options = "--probabilistic --tag gaussian"
                if model == "F":
                    options += " --use-facts"
                yield row(model, seed, strategy, options)
    elif name == "scale":
        for seed in seeds:
            for model in "EF":
                options = "--use-facts" if model == "F" else ""
                strategy = "joint" if model == "F" else "scratch"
                for fraction in (1, 5, 10, 25, 50):
                    yield row(model, seed, strategy, options, fraction=fraction)
                for width in (48, 64, 128):
                    yield row(model, seed, strategy, options, width=width)
    elif name == "passes":
        for seed in seeds:
            for model in "EF":
                options = "--passes 5 --tag passes"
                strategy = "joint" if model == "F" else "scratch"
                if model == "F":
                    options += " --use-facts"
                for fraction in (5, 25, 100):
                    yield row(model, seed, strategy, options, fraction=fraction)
    elif name == "long":
        for seed in seeds:
            for model, strategy, settings, steps in (
                ("B", "scratch", "", 5000),
                ("E", "scratch", "", 5000),
                ("F", "joint", "--use-facts", 5000),
                ("E", "scratch", "", 2350),
                ("F", "joint", "--use-facts", 1400),
            ):
                yield row(model, seed, strategy, settings, steps=steps)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("profile", choices=("pilot", "main", "transfer", "architecture", "prob", "scale", "passes", "long"))
    for rec in tasks(cli.parse_args().profile):
        print(*rec, sep="\t")

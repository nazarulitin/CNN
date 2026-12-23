"""Подбор гиперпараметров по Macro-F1 без финального обучения и теста."""
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, help="полное число испытаний, по умолчанию 70")
    parser.add_argument("--resume", help="каталог незавершённого эксперимента")
    parser.add_argument("--seed", type=int, help="сид обучения, одинаковый во всех испытаниях")
    args = parser.parse_args()
    from main_v23_optuna import main as run
    options = ["--search-only"]
    for name in ("trials", "resume", "seed"):
        value = getattr(args, name)
        if value is not None:
            options.extend(["--" + name, str(value)])
    run(options)


if __name__ == "__main__":
    main()

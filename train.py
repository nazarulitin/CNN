"""Полное обучение одной выбранной конфигурации с оценкой на валидации."""
import argparse
from config import BEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default=str(BEST), help="JSON с шестью гиперпараметрами")
    parser.add_argument("--epochs", type=int, help="лимит эпох итоговой сети")
    parser.add_argument("--seed", type=int, help="сид основного обучения")
    parser.add_argument("--extra-seeds", type=int, nargs="+", help="сиды дополнительных повторов")
    parser.add_argument("--benchmark", action="store_true", help="замеры по трём объёмам выборки")
    args = parser.parse_args()
    from main_v23_optuna import main as run
    options = ["--params", args.params, "--validation-only"]
    for key in ("seed", "epochs"):
        if getattr(args, key) is not None:
            options.extend(["--" + key, str(getattr(args, key))])
    if args.extra_seeds:
        options.extend(["--extra-seeds", *map(str, args.extra_seeds)])
    if args.benchmark:
        options.append("--benchmark")
    run(options)


if __name__ == "__main__":
    main()

from argparse import ArgumentParser
import logging

from fusionfoundry.commands.preprocess import cmd_preprocess


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = ArgumentParser(prog="ff", description="FusionFoundry CLI")
    subparsers = parser.add_subparsers(title="commands", dest="command")

    cmd_preprocess(subparsers)

    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()

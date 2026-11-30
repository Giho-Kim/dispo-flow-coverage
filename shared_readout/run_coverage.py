"""OGBench coverage entry point using the shared training implementation."""
import sys

from dispo_fm.run import main


if __name__ == "__main__":
    for option, value in (("--environment", "ogbench"), ("--method", "coverage")):
        if not any(arg == option or arg.startswith(option + "=") for arg in sys.argv[1:]):
            sys.argv.extend((option, value))
    main()

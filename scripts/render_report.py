import argparse
from histoscale.reporting import write_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_report(args.evaluations, args.output)

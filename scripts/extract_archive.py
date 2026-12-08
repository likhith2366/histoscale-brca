import argparse
from histoscale.archive import extract_zip

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-gib", type=float, default=50)
    args = parser.parse_args()
    if args.max_gib <= 0:
        raise ValueError("Expansion limit must be positive")
    paths = extract_zip(args.archive, args.output, int(args.max_gib*1024**3))
    print(f"Extracted {len(paths)} files; nested archives remain unexpanded")

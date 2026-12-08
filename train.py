import argparse
import yaml
from histoscale.engine import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a configured research baseline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    train(config, args.resume)

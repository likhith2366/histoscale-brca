"""Fail early on incompatible experiment settings."""
def validate_config(config):
    required = {"task", "manifest", "output_dir", "epochs", "model"}
    if required - config.keys():
        raise ValueError(f"Missing settings: {sorted(required-config.keys())}")
    task = config["task"]
    if task not in {"segmentation", "nuclei", "her2", "mil"}:
        raise ValueError("Unknown research task")
    for key in ("epochs", "batch_size", "size", "max_tiles"):
        if key in config and (not isinstance(config[key], int) or config[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if config.get("workers", 0) < 0 or config.get("lr", .0001) <= 0:
        raise ValueError("Invalid workers or learning rate")
    if config.get("amp", "none") not in {"none", "bf16"}:
        raise ValueError("amp must be none or bf16")
    if config.get("context_input", "same_field") not in {"same_field", "wider_field"}:
        raise ValueError("Unsupported context mode")
    if config.get("context_input") == "wider_field" and (task != "segmentation" or not config["model"].get("context", True)):
        raise ValueError("Wider context requires the segmentation context branch")
    if config.get("context_input") == "wider_field" and config.get("context_factor", 0) <= 1:
        raise ValueError("Set context_factor >1 and match it to the tiling configuration")
    if task == "mil" and config.get("batch_size", 8) != 1:
        raise ValueError("Variable-length bags need batch_size=1")
    if task == "her2" and config["model"].get("classes", 4) != 4:
        raise ValueError("HER2 score classification requires four classes")
    if task == "segmentation":
        if config.get("ignore_index", 0) != 0:
            raise ValueError("Original BCSS labels require ignore_index=0")
        weights = config.get("class_weights")
        if weights is not None and (len(weights) != config["model"]["classes"] or min(weights) < 0 or sum(weights) <= 0):
            raise ValueError("Invalid class weights")
    if config["model"].get("embedding_dim", 0) and task == "segmentation" and config.get("augment", True):
        raise ValueError("Disable augmentation when using cached tile embeddings")

import sys

import hydra
import rootutils
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.embeddings.base import ImageEmbeddingExtractor  # noqa: E402
from src.data.embeddings.preprocessing import preprocess_embedding_dataset  # noqa: E402
from src.utils import register_resolvers  # noqa: E402

register_resolvers()


@hydra.main(version_base="1.3", config_path="../configs", config_name="preprocess_embeddings.yaml")
def main(cfg: DictConfig) -> None:
    """Generate a derived DISFOR dataset containing precomputed embeddings."""
    extractor = hydra.utils.instantiate(cfg.extractor)
    if not isinstance(extractor, ImageEmbeddingExtractor):
        raise TypeError("extractor must instantiate ImageEmbeddingExtractor.")
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict):
        raise TypeError("Resolved embedding configuration must be a mapping.")
    manifest = preprocess_embedding_dataset(
        source_root=cfg.source_root,
        output_dir=cfg.output_dir,
        extractor=extractor,
        sensors=cfg.sensors,
        saved_patch_size=cfg.saved_patch_size,
        batch_size=cfg.batch_size,
        device=cfg.device,
        output_dtype=cfg.output_dtype,
        storage_format=cfg.storage_format,
        random_offset=cfg.random_offset,
        seed=cfg.seed,
        generation_config=resolved,
    )
    print(f"Wrote DISFOR embedding manifest to {manifest}")


if __name__ == "__main__":
    main()

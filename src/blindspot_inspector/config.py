from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_path: str = "artifacts/model.pt"
    model_backend: str = "patch_memory"
    manuals_dir: str = "manuals"
    feedback_path: str = "feedback.jsonl"
    review_band: float = 0.08
    max_image_bytes: int = 12_000_000
    model_config = SettingsConfigDict(env_prefix="BLINDSPOT_", env_file=".env")


settings = Settings()

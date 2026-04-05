from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    github_app_id: str = ""
    github_private_key_path: str = ""
    github_webhook_secret: str = ""

    sentry_auth_token: str = ""
    sentry_org: str = ""

    database_url: str = "sqlite+aiosqlite:///./ristretto.db"
    redis_url: str = "redis://localhost:6379"
    mlflow_tracking_uri: str = "./mlruns"
    models_dir: str = "./models"
    arq_redis_url: str = "redis://localhost:6379"

    log_level: str = "INFO"
    min_samples_for_ml: int = 50
    retrain_drift_threshold: float = 0.10
    sentry_cache_ttl_seconds: int = 300


settings = Settings()

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    google_maps_api_key: str = ""
    maptiler_api_key: str = ""
    toronto_open_data_base: str = "https://ckan0.cf.opendata.inter.prod-toronto.ca/api/3/action"
    model: str = "claude-sonnet-4-6"
    search_radius_meters: int = 1500

    class Config:
        env_file = ".env"


settings = Settings()

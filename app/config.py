class Config:
    """Base configuration for the Flask app."""

    SECRET_KEY = "dev"  # override via environment in production
    SQLALCHEMY_TRACK_MODIFICATIONS = False


class DevConfig(Config):
    DEBUG = True


class TestConfig(Config):
    TESTING = True



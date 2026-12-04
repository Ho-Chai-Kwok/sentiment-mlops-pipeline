import sentiment_pipeline


def test_package_exposes_version() -> None:
    assert sentiment_pipeline.__version__ == "0.1.0"

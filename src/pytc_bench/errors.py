class CardError(ValueError):
    """A card property failed validation."""

    def __init__(self, path: str, message: str):
        self.path = path
        super().__init__(f"{path}: {message}")


class IntegrityError(ValueError):
    """A source or prepared volume failed verification."""


class PolicyError(ValueError):
    """The dataset or split does not allow this operation."""

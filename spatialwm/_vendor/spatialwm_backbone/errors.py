"""Framework-specific exceptions with actionable failure boundaries."""


class SpatialWMError(RuntimeError):
    """Base class for expected framework failures."""


class ConfigurationError(SpatialWMError):
    """The resolved run configuration violates a public contract."""


class DataContractError(SpatialWMError):
    """An index, sample, camera, or tensor violates the data contract."""


class BackendContractError(SpatialWMError):
    """A model backend cannot satisfy the requested route."""


class CheckpointError(SpatialWMError):
    """A checkpoint transaction or compatibility gate is invalid."""

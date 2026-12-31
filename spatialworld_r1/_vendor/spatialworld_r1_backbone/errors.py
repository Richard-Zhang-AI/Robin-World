"""Framework-specific exceptions with actionable failure boundaries."""


class SpatialWorldR1Error(RuntimeError):
    """Base class for expected framework failures."""


class ConfigurationError(SpatialWorldR1Error):
    """The resolved run configuration violates a public contract."""


class DataContractError(SpatialWorldR1Error):
    """An index, sample, camera, or tensor violates the data contract."""


class BackendContractError(SpatialWorldR1Error):
    """A model backend cannot satisfy the requested route."""


class CheckpointError(SpatialWorldR1Error):
    """A checkpoint transaction or compatibility gate is invalid."""

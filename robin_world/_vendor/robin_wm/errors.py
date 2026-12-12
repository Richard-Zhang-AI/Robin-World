"""Framework-specific exceptions with actionable failure boundaries."""


class RobinWorldError(RuntimeError):
    """Base class for expected framework failures."""


class ConfigurationError(RobinWorldError):
    """The resolved run configuration violates a public contract."""


class DataContractError(RobinWorldError):
    """An index, sample, camera, or tensor violates the data contract."""


class BackendContractError(RobinWorldError):
    """A model backend cannot satisfy the requested route."""


class CheckpointError(RobinWorldError):
    """A checkpoint transaction or compatibility gate is invalid."""

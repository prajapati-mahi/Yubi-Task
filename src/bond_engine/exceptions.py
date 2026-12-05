"""Domain exceptions for the bond pricing engine."""


class BondEngineError(Exception):
    """Base exception for all bond pricing engine errors."""


class ValidationError(BondEngineError):
    """Raised when term-sheet fields, dates, or market inputs are invalid."""


class UndefinedYieldError(BondEngineError):
    """Raised when yield is mathematically undefined (e.g., zero day-count time to maturity)."""


class ConvergenceError(BondEngineError):
    """Raised when root-finding fails to bracket or converge within tolerance."""


class CurveError(BondEngineError):
    """Raised when zero-curve construction or discount factor interpolation fails."""

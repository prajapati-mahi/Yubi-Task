"""Core immutable domain types and enums for fixed-income modeling."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
import math

from bond_engine.exceptions import ValidationError


class DayCountConvention(str, Enum):
    """Supported market day-count conventions."""

    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


class BusinessDayConvention(str, Enum):
    """Business-day roll conventions for payment dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class Frequency(int, Enum):
    """Coupon payment frequencies per year."""

    ANNUAL = 1
    SEMIANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class BondType(str, Enum):
    """Supported bond instrument structures."""

    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    AMORTISING = "AMORTISING"
    CALLABLE = "CALLABLE"


@dataclass(frozen=True, slots=True)
class CallScheduleEntry:
    """Single call exercise date and redemption price per 100 face."""

    call_date: date
    call_price: float = 100.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.call_price) or self.call_price <= 0.0:
            raise ValidationError(
                f"Call price must be finite and positive, got {self.call_price}"
            )


@dataclass(frozen=True, slots=True)
class AmortizationEntry:
    """Principal repayment event on a specific date as percentage of original face or amount."""

    payment_date: date
    principal_amount: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.principal_amount) or self.principal_amount < 0.0:
            raise ValidationError(
                f"Principal amortization amount must be finite and >= 0, got {self.principal_amount}"
            )


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single scheduled coupon and/or principal cash flow."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    coupon_amount: float
    principal_amount: float
    notional_start: float
    is_stub: bool = False

    @property
    def total_amount(self) -> float:
        return self.coupon_amount + self.principal_amount


@dataclass(frozen=True, slots=True)
class BondSpec:
    """Validated bond term-sheet specification."""

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    face_value: float = 100.0
    redemption: float = 100.0
    frequency: Frequency = Frequency.SEMIANNUAL
    day_count: DayCountConvention = DayCountConvention.THIRTY_360
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    eom: bool = False
    bond_type: BondType = BondType.FIXED
    holidays: frozenset[date] = field(default_factory=frozenset)
    first_coupon_date: date | None = None
    amortization_schedule: tuple[AmortizationEntry, ...] = ()
    call_schedule: tuple[CallScheduleEntry, ...] = ()
    accrual_adjusted: bool = False

    def __post_init__(self) -> None:
        if not self.bond_id or not str(self.bond_id).strip():
            raise ValidationError("bond_id must be a non-empty string.")
        if self.issue_date >= self.maturity_date:
            raise ValidationError(
                f"issue_date ({self.issue_date}) must precede maturity_date ({self.maturity_date})."
            )
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0.0:
            raise ValidationError(
                f"coupon_rate must be finite and >= 0, got {self.coupon_rate}"
            )
        if not math.isfinite(self.face_value) or self.face_value <= 0.0:
            raise ValidationError(
                f"face_value must be finite and > 0, got {self.face_value}"
            )
        if not math.isfinite(self.redemption) or self.redemption <= 0.0:
            raise ValidationError(
                f"redemption must be finite and > 0, got {self.redemption}"
            )
        if self.bond_type == BondType.ZERO_COUPON and self.coupon_rate != 0.0:
            raise ValidationError(
                f"ZERO_COUPON bond must have coupon_rate == 0.0, got {self.coupon_rate}"
            )
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValidationError(
                    "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date."
                )
        if self.call_schedule and self.bond_type != BondType.CALLABLE:
            object.__setattr__(self, "bond_type", BondType.CALLABLE)
        for call in self.call_schedule:
            if not (self.issue_date < call.call_date <= self.maturity_date):
                raise ValidationError(
                    f"Call date {call.call_date} must lie in (issue_date, maturity_date]."
                )
        if self.amortization_schedule:
            total_amort = sum(entry.principal_amount for entry in self.amortization_schedule)
            if total_amort > self.redemption + 1e-9:
                raise ValidationError(
                    f"Sum of scheduled principal repayments ({total_amort}) exceeds redemption ({self.redemption})."
                )
            for entry in self.amortization_schedule:
                if not (self.issue_date < entry.payment_date <= self.maturity_date):
                    raise ValidationError(
                        f"Amortization date {entry.payment_date} must lie in (issue_date, maturity_date]."
                    )


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Comprehensive valuation and risk output for a single bond."""

    bond_id: str
    settlement_date: date
    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float | None
    ytw: float | None
    worst_date: date | None
    macaulay_duration: float | None
    modified_duration: float | None
    convexity: float | None
    dv01: float | None
    z_spread: float | None = None


@dataclass(frozen=True, slots=True)
class ElasticityResult:
    """Output of log-log price elasticity of demand estimation."""

    elasticity: float
    intercept: float
    control_coefficients: tuple[float, ...]
    ci_95_low: float
    ci_95_high: float
    bootstrap_std_error: float
    train_r2: float
    holdout_r2: float
    holdout_rmse_log: float
    holdout_mae_log: float
    holdout_mape_qty: float
    n_train: int
    n_holdout: int
    bootstrap_samples: int
    seed: int
    is_causal: bool = False
    disclaimer: str = (
        "NON-CAUSAL ESTIMATE: Reduced-form log-log OLS correlation with controls; "
        "not causal due to potential price-demand simultaneity and unobserved confounders."
    )

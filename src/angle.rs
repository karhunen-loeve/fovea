//! Angles that carry their period as a type.
//!
//! A period says after which turn an angle is the same again. A direction
//! repeats after a full turn, an axis after half a turn, the pose of a
//! square part after a quarter turn, and an amount of turn never. All of
//! them are an [`Angle`], and the type parameter says which:
//!
//! | Type | Same again after | Canonical range |
//! |---|---|---|
//! | `Angle` (which is `Angle<Unwrapped>`) | never | any finite value |
//! | `Angle<Fold<1>>`, a direction | 360° | `(−180°, 180°]` |
//! | `Angle<Fold<2>>`, an axis | 180° | `(−90°, 90°]` |
//! | `Angle<Fold<4>>`, a square | 90° | `(−45°, 45°]` |
//! | `Angle<DynFold>` | 360° / n, n known at run time | `(−180°/n, 180°/n]` |
//! | `Angle<Isotropic>`, a disk | every turn | carries no number |

use core::cmp::Ordering;
use core::f64::consts::{PI, TAU};
use core::fmt;
use core::num::NonZeroUsize;

use crate::error::{ParameterError, Requirement, Value};

mod sealed {
    pub trait Sealed {}
}

/// After which turn an [`Angle`] is the same again.
///
/// Implemented by [`Unwrapped`], [`Fold`], [`DynFold`] and [`Isotropic`].
/// The trait is sealed: the set of periods is closed, so that code written
/// against it can rely on what each one means.
pub trait Period: sealed::Sealed + Copy + fmt::Debug + PartialEq {
    /// What an angle of this period stores: a number, or nothing.
    #[doc(hidden)]
    type Value: Copy + fmt::Debug + PartialEq;
}

/// A [`Period`] under which an angle wraps: it repeats after a fixed turn
/// and has a number to read.
///
/// [`Fold`] and [`DynFold`] wrap. [`Unwrapped`] does not, because it never
/// repeats, and [`Isotropic`] does not, because it has no number.
pub trait Wraps: Period<Value = f64> {
    /// The turn after which the angle is the same again, in radians.
    fn period_radians(self) -> f64;
}

/// The period of an amount of turn: it never repeats.
///
/// Three quarter turns and minus one quarter turn are different amounts,
/// so the value is kept as given and angles of this period have an order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Unwrapped;

/// The period of something that looks the same `N` times per full turn.
///
/// `Fold<1>` is a direction, `Fold<2>` an undirected axis, `Fold<4>` a
/// square, `Fold<6>` a hexagon. `N` must be at least 1; `Fold<0>` does not
/// build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Fold<const N: usize>;

impl<const N: usize> Fold<N> {
    /// The period in radians. Evaluating it is what rejects `Fold<0>`.
    const PERIOD: f64 = {
        assert!(N >= 1, "Fold<N> needs N of at least 1");
        TAU / N as f64
    };
}

/// The period of something that looks the same `n` times per full turn,
/// with `n` known only at run time.
///
/// The run-time sibling of [`Fold`], for a symmetry that is found rather
/// than stated, such as that of a part taught at the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DynFold(NonZeroUsize);

impl DynFold {
    /// The period of `folds` repetitions per full turn.
    #[must_use]
    pub const fn new(folds: NonZeroUsize) -> Self {
        Self(folds)
    }

    /// How often the angle repeats per full turn.
    #[must_use]
    pub const fn folds(self) -> NonZeroUsize {
        self.0
    }
}

/// The period of something that looks the same after every turn, such as a
/// disk.
///
/// An angle of this period carries no number, so there is nothing to read
/// and nothing to subtract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Isotropic;

impl sealed::Sealed for Unwrapped {}
impl<const N: usize> sealed::Sealed for Fold<N> {}
impl sealed::Sealed for DynFold {}
impl sealed::Sealed for Isotropic {}

impl Period for Unwrapped {
    type Value = f64;
}
impl<const N: usize> Period for Fold<N> {
    type Value = f64;
}
impl Period for DynFold {
    type Value = f64;
}
impl Period for Isotropic {
    type Value = ();
}

impl<const N: usize> Wraps for Fold<N> {
    #[inline]
    fn period_radians(self) -> f64 {
        Self::PERIOD
    }
}

impl Wraps for DynFold {
    #[inline]
    fn period_radians(self) -> f64 {
        TAU / self.0.get() as f64
    }
}

/// Canonicalizes `radians` into `(−period/2, period/2]`.
#[inline]
fn wrap(radians: f64, period: f64) -> f64 {
    let wrapped = radians.rem_euclid(period); // [0, period)
    if wrapped > period / 2.0 {
        wrapped - period
    } else {
        wrapped
    }
}

fn finite(radians: f64) -> Result<f64, ParameterError> {
    if radians.is_finite() {
        Ok(radians)
    } else {
        Err(ParameterError::new(
            "angle",
            Requirement::Finite,
            Value::F64(radians),
        ))
    }
}

/// An angle in the plane, in `f64` radians, with its period in the type.
///
/// Plain `Angle` is `Angle<Unwrapped>`, an **amount of turn**: the rotation
/// of a calibration, the sweep of an arc, the angle between two lines. It
/// keeps the value as given and orders like a number.
///
/// An angle with a wrapping period says **which way something points**, up
/// to its symmetry: `Angle<Fold<1>>` is a direction, `Angle<Fold<2>>` an
/// undirected axis, `Angle<Fold<4>>` the pose of a square. Such an angle is
/// canonicalized at construction into a range centred on zero, so that `==`
/// means "the same direction" and not "the same float", and the range has
/// its jump where the thing is as skew as it can be, not where it lies
/// straight.
///
/// Angles of different periods are different types. A direction cannot be
/// subtracted from an axis, and the conversion runs one way only, towards
/// more symmetry ([`to_fold`](Angle::to_fold)).
///
/// Positive turns `+x` towards `+y`, as every angle in the crate. In an
/// image, where `y` points down, that is clockwise on the screen.
///
/// # Comparing
///
/// Wrapping rounds, so two equal angles built by different routes can
/// differ in the last bit. Compare wrapping angles with
/// `a.signed_difference(b).abs() < tolerance`, not `==`. Only the unwrapped
/// angle has an order: on a circle there is no least angle.
///
/// # Example
///
/// ```
/// use fovea::{Angle, Fold};
///
/// // An amount of turn is not wrapped.
/// let sweep = Angle::from_degrees(270.0)?;
/// assert!((sweep.degrees() - 270.0).abs() < 1e-12);
///
/// // A direction is: 179° and −179° are 2° apart, not 358°.
/// let east = Angle::<Fold<1>>::wrap_degrees(179.0)?;
/// let west = Angle::<Fold<1>>::wrap_degrees(-179.0)?;
/// let apart = east.signed_difference(west).abs().degrees();
/// assert!((apart - 2.0).abs() < 1e-9, "got {apart}");
///
/// // An axis has no head and no tail: 80° and −100° are the same axis.
/// let a = Angle::<Fold<2>>::wrap_degrees(80.0)?;
/// let b = Angle::<Fold<2>>::wrap_degrees(-100.0)?;
/// assert!(a.signed_difference(b).abs().radians() < 1e-12);
/// # Ok::<(), fovea::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Angle<P: Period = Unwrapped> {
    value: P::Value,
    period: P,
}

impl Angle<Unwrapped> {
    /// The angle of `radians`.
    ///
    /// # Errors
    ///
    /// [`ParameterError`](crate::error::ParameterError) if `radians` is NaN or infinite.
    pub fn from_radians(radians: f64) -> Result<Self, ParameterError> {
        finite(radians).map(Self::from_finite_radians)
    }

    /// The angle of `degrees`, converted to radians.
    ///
    /// # Errors
    ///
    /// [`ParameterError`](crate::error::ParameterError) if `degrees` is NaN or infinite.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::Angle;
    ///
    /// assert!(Angle::from_degrees(f64::NAN).is_err());
    /// assert!((Angle::from_degrees(-180.0)?.radians() + core::f64::consts::PI).abs() < 1e-15);
    /// # Ok::<(), fovea::Error>(())
    /// ```
    pub fn from_degrees(degrees: f64) -> Result<Self, ParameterError> {
        finite(degrees).map(|d| Self::from_finite_radians(d.to_radians()))
    }

    /// Wraps a value the crate computed and knows to be finite.
    #[inline]
    pub(crate) fn from_finite_radians(radians: f64) -> Self {
        debug_assert!(radians.is_finite());
        Self {
            value: radians,
            period: Unwrapped,
        }
    }

    /// The angle's magnitude: the same amount of turn, without its sense.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::Angle;
    ///
    /// let back = Angle::from_degrees(-90.0)?;
    /// assert_eq!(back.abs(), Angle::from_degrees(90.0)?);
    /// # Ok::<(), fovea::Error>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn abs(self) -> Self {
        Self::from_finite_radians(self.value.abs())
    }

    /// Reads the amount of turn as an angle that repeats `N` times per
    /// full turn, wrapping it into the canonical range.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::Angle;
    ///
    /// // 100° read as the pose of a square is 10°.
    /// let square = Angle::from_degrees(100.0)?.to_fold::<4>();
    /// assert!((square.degrees() - 10.0).abs() < 1e-12);
    /// # Ok::<(), fovea::Error>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn to_fold<const N: usize>(self) -> Angle<Fold<N>> {
        Angle::<Fold<N>>::from_finite_wrapped(self.value)
    }
}

impl PartialOrd for Angle<Unwrapped> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<P: Period<Value = f64>> Angle<P> {
    /// Returns the angle in radians, inside the canonical range of its
    /// period.
    #[must_use]
    #[inline]
    pub const fn radians(self) -> f64 {
        self.value
    }

    /// Returns the angle in degrees, inside the canonical range of its
    /// period.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::{Angle, Fold};
    ///
    /// let axis = Angle::<Fold<2>>::wrap_degrees(170.0)?;
    /// assert!((axis.degrees() + 10.0).abs() < 1e-12);
    /// # Ok::<(), fovea::Error>(())
    /// ```
    ///
    /// The angle of a disk has no number, so reading it does not build:
    ///
    /// ```compile_fail
    /// use fovea::Angle;
    ///
    /// let disk = Angle::isotropic();
    /// let _ = disk.degrees();
    /// ```
    #[must_use]
    #[inline]
    pub fn degrees(self) -> f64 {
        self.value.to_degrees()
    }
}

impl<P: Period> Angle<P> {
    /// The period of this angle.
    #[must_use]
    #[inline]
    pub const fn period(self) -> P {
        self.period
    }

    /// Forgets the angle altogether, as for a part that turned out to be
    /// round.
    #[must_use]
    #[inline]
    pub const fn to_isotropic(self) -> Angle<Isotropic> {
        Angle::isotropic()
    }
}

impl<P: Wraps> Angle<P> {
    /// The canonical representative as an amount of turn.
    ///
    /// For an `Angle<Fold<4>>` this is the turn between −45° and 45° that
    /// brings a square into the pose; any quarter turn more would do as
    /// well, and this method picks the smallest.
    #[must_use]
    #[inline]
    pub fn to_unwrapped(self) -> Angle {
        Angle::from_finite_radians(self.value)
    }
}

impl<const N: usize> Angle<Fold<N>> {
    /// Creates the angle from radians, wrapping into the canonical range
    /// `(−π/N, π/N]`.
    ///
    /// The constructor **normalizes** rather than rejects: 7 radians is
    /// not an invalid direction, it is 0.717 radians. Only a value that
    /// cannot be canonicalized at all is an error.
    ///
    /// # Errors
    ///
    /// [`ParameterError`](crate::error::ParameterError) if `radians` is NaN or infinite.
    pub fn wrap_radians(radians: f64) -> Result<Self, ParameterError> {
        finite(radians).map(Self::from_finite_wrapped)
    }

    /// Creates the angle from degrees, wrapping into the canonical range
    /// `(−180°/N, 180°/N]`.
    ///
    /// # Errors
    ///
    /// [`ParameterError`](crate::error::ParameterError) if `degrees` is NaN or infinite.
    pub fn wrap_degrees(degrees: f64) -> Result<Self, ParameterError> {
        finite(degrees).map(|d| Self::from_finite_wrapped(d.to_radians()))
    }

    /// Wraps a value the crate computed and knows to be finite.
    #[inline]
    pub(crate) fn from_finite_wrapped(radians: f64) -> Self {
        debug_assert!(radians.is_finite());
        Self {
            value: wrap(radians, Fold::<N>::PERIOD),
            period: Fold,
        }
    }

    /// Returns the signed [`Angle`] **from `other` to `self`**, the
    /// shorter way round.
    ///
    /// Wraps across the seam of the period, so the magnitude never exceeds
    /// half a period: π for a direction, π/2 for an axis. The difference
    /// is an amount of turn, so it comes back unwrapped.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::{Angle, Fold};
    ///
    /// let a = Angle::<Fold<2>>::wrap_degrees(80.0)?;
    /// let b = Angle::<Fold<2>>::wrap_degrees(-80.0)?;
    /// // 20° apart, not 160°.
    /// let apart = a.signed_difference(b).abs().degrees();
    /// assert!((apart - 20.0).abs() < 1e-9, "got {apart}");
    /// # Ok::<(), fovea::Error>(())
    /// ```
    #[must_use]
    #[inline]
    pub fn signed_difference(self, other: Self) -> Angle {
        Angle::from_finite_radians(wrap(self.value - other.value, Fold::<N>::PERIOD))
    }

    /// Reads the angle with more symmetry: `M` repetitions per full turn,
    /// where `M` is a multiple of `N`.
    ///
    /// The conversion forgets and never invents. A direction becomes an
    /// axis by forgetting which end is the head; an axis cannot become a
    /// direction, because it corresponds to two of them.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::{Angle, Fold};
    ///
    /// let north = Angle::<Fold<1>>::wrap_degrees(90.0)?;
    /// let south = Angle::<Fold<1>>::wrap_degrees(-90.0)?;
    /// // Opposite directions, one axis.
    /// let apart = north.to_fold::<2>().signed_difference(south.to_fold::<2>());
    /// assert!(apart.abs().radians() < 1e-12);
    /// # Ok::<(), fovea::Error>(())
    /// ```
    ///
    /// The other way does not build. The check runs when the code is
    /// generated, so `cargo build` and `cargo test` report it and
    /// `cargo check` does not:
    ///
    /// ```compile_fail
    /// use fovea::{Angle, Fold};
    ///
    /// let axis = Angle::<Fold<2>>::wrap_degrees(30.0).unwrap();
    /// let _ = axis.to_fold::<1>();
    /// ```
    #[must_use]
    #[inline]
    pub fn to_fold<const M: usize>(self) -> Angle<Fold<M>> {
        const {
            assert!(
                N >= 1 && M >= 1 && M % N == 0,
                "to_fold::<M>() needs M to be a multiple of the angle's fold"
            );
        }
        Angle::<Fold<M>>::from_finite_wrapped(self.value)
    }

    /// The same angle with its fold count as a run-time value.
    #[must_use]
    #[inline]
    pub fn to_dyn_fold(self) -> Angle<DynFold> {
        // `PERIOD` has rejected N = 0 before this line can run.
        let _ = Fold::<N>::PERIOD;
        let folds = NonZeroUsize::new(N).unwrap_or(NonZeroUsize::MIN);
        Angle {
            value: self.value,
            period: DynFold(folds),
        }
    }
}

impl Angle<Fold<1>> {
    /// Creates a direction from a vector, as `atan2(y, x)`.
    ///
    /// **Total**: nothing can fail. `atan2` returns `[−π, π]`, one value
    /// wider than the canonical range at the bottom (a negative-zero `y`
    /// beside a negative `x` yields exactly `−π`), so that single boundary
    /// value is folded to `+π`. `atan2(0, 0)` is `0`, an arbitrary but
    /// defined direction for a zero-length vector.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::Angle;
    ///
    /// // A gradient pointing along +x.
    /// assert_eq!(Angle::from_atan2(0.0, 1.0).radians(), 0.0);
    /// ```
    #[must_use]
    #[inline]
    pub fn from_atan2(y: f64, x: f64) -> Self {
        let angle = y.atan2(x);
        Self {
            value: if angle == -PI { PI } else { angle },
            period: Fold,
        }
    }
}

impl Angle<Fold<2>> {
    /// Creates an axis as `½·atan2(y, x)`.
    ///
    /// The half-angle form that the axis of second moments produces.
    /// **Total**: nothing can fail. The one boundary value `−π/2` is folded
    /// to `+π/2`, the same axis inside the canonical range.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::Angle;
    ///
    /// // A horizontal major axis.
    /// assert_eq!(Angle::from_half_atan2(0.0, 1.0).radians(), 0.0);
    /// ```
    #[must_use]
    #[inline]
    pub fn from_half_atan2(y: f64, x: f64) -> Self {
        let axis = 0.5 * y.atan2(x);
        Self {
            value: if axis == -core::f64::consts::FRAC_PI_2 {
                core::f64::consts::FRAC_PI_2
            } else {
                axis
            },
            period: Fold,
        }
    }
}

impl Angle<DynFold> {
    /// Creates the angle from radians, wrapping into the canonical range
    /// of `folds` repetitions per full turn.
    ///
    /// # Errors
    ///
    /// [`ParameterError`](crate::error::ParameterError) if `radians` is NaN or infinite.
    pub fn wrap_radians(radians: f64, folds: NonZeroUsize) -> Result<Self, ParameterError> {
        let period = DynFold(folds);
        finite(radians).map(|r| Self {
            value: wrap(r, period.period_radians()),
            period,
        })
    }

    /// How often the angle repeats per full turn.
    #[must_use]
    #[inline]
    pub const fn folds(self) -> NonZeroUsize {
        self.period.0
    }

    /// Returns the signed [`Angle`] **from `other` to `self`**, the
    /// shorter way round.
    ///
    /// # Errors
    ///
    /// [`ParameterError`](crate::error::ParameterError) if the two angles repeat a different
    /// number of times per turn: they wrap at different seams, and their
    /// difference means nothing.
    pub fn signed_difference(self, other: Self) -> Result<Angle, ParameterError> {
        let folds = self.folds().get();
        if other.folds().get() == folds {
            let period = self.period.period_radians();
            Ok(Angle::from_finite_radians(wrap(
                self.value - other.value,
                period,
            )))
        } else {
            Err(ParameterError::new(
                "folds",
                Requirement::InRange {
                    min: folds,
                    max: folds,
                },
                Value::Usize(other.folds().get()),
            ))
        }
    }

    /// Reads the angle with a fold count known at compile time, `N`
    /// repetitions per full turn, where `N` is a multiple of the angle's
    /// own count.
    ///
    /// # Errors
    ///
    /// [`ParameterError`](crate::error::ParameterError) if `N` is not such a multiple, since the
    /// conversion would have to invent information.
    pub fn try_to_fold<const N: usize>(self) -> Result<Angle<Fold<N>>, ParameterError> {
        let folds = self.folds().get();
        if N % folds == 0 {
            Ok(Angle::<Fold<N>>::from_finite_wrapped(self.value))
        } else {
            Err(ParameterError::new(
                "folds",
                Requirement::MultipleOf(folds),
                Value::Usize(N),
            ))
        }
    }
}

impl Angle<Isotropic> {
    /// The angle of something that looks the same after every turn.
    ///
    /// It carries no number. The value exists so that a round part can be
    /// reported through the same result type as every other part.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::Angle;
    ///
    /// assert_eq!(core::mem::size_of_val(&Angle::isotropic()), 0);
    /// ```
    #[must_use]
    #[inline]
    pub const fn isotropic() -> Self {
        Self {
            value: (),
            period: Isotropic,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direction(radians: f64) -> Angle<Fold<1>> {
        Angle::<Fold<1>>::wrap_radians(radians).unwrap()
    }

    fn axis(radians: f64) -> Angle<Fold<2>> {
        Angle::<Fold<2>>::wrap_radians(radians).unwrap()
    }

    #[test]
    fn unwrapped_keeps_the_value() {
        let a = Angle::from_radians(5.0).unwrap();
        assert_eq!(a.radians(), 5.0);
        assert_eq!(Angle::from_radians(-5.0).unwrap().radians(), -5.0);
        let d = Angle::from_degrees(270.0).unwrap();
        assert_eq!(d.radians(), 270_f64.to_radians());
        assert!((d.degrees() - 270.0).abs() < 1e-12);
    }

    #[test]
    fn every_constructor_rejects_non_finite_values() {
        let two = NonZeroUsize::new(2).unwrap();
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let results = [
                Angle::from_radians(v).map(|_| ()),
                Angle::from_degrees(v).map(|_| ()),
                Angle::<Fold<1>>::wrap_radians(v).map(|_| ()),
                Angle::<Fold<2>>::wrap_degrees(v).map(|_| ()),
                Angle::<DynFold>::wrap_radians(v, two).map(|_| ()),
            ];
            for e in results {
                let Err(p) = e else { panic!("accepted {v}") };
                assert_eq!(p.requirement(), Requirement::Finite);
                assert_eq!(p.value(), Value::F64(v));
            }
        }
    }

    #[test]
    fn only_the_unwrapped_angle_orders() {
        let small = Angle::from_degrees(-10.0).unwrap();
        let large = Angle::from_degrees(370.0).unwrap();
        assert!(small < large);
        assert_eq!(large.abs(), large);
        assert_eq!(small.abs(), Angle::from_degrees(10.0).unwrap());
    }

    #[test]
    fn direction_canonicalizes_into_half_open_range() {
        // The upper bound is inclusive, the lower exclusive: −π folds to +π.
        assert_eq!(direction(PI).radians(), PI);
        assert_eq!(direction(-PI).radians(), PI);
        assert_eq!(direction(0.0).radians(), 0.0);
        for turns in [-3.0, -1.5, -0.25, 0.0, 0.75, 2.0, 5.5] {
            let a = direction(turns * PI);
            assert!(
                a.radians() > -PI && a.radians() <= PI,
                "{turns} turns → {}",
                a.radians()
            );
        }
    }

    #[test]
    fn direction_wraps_full_turns_to_the_same_direction() {
        assert_eq!(direction(0.0), direction(TAU));
        let apart = direction(3.0 * PI).signed_difference(direction(PI));
        assert!(apart.abs().radians() < 1e-12);
    }

    #[test]
    fn from_atan2_is_total_and_canonical() {
        assert_eq!(Angle::from_atan2(0.0, 1.0).radians(), 0.0);
        assert_eq!(Angle::from_atan2(1.0, 0.0).radians(), PI / 2.0);
        assert_eq!(Angle::from_atan2(0.0, -1.0).radians(), PI);
        // A zero-length vector is defined, not NaN.
        assert_eq!(Angle::from_atan2(0.0, 0.0).radians(), 0.0);
        // The one input that yields exactly −π folds to +π.
        assert_eq!(Angle::from_atan2(-0.0, -1.0).radians(), PI);
        assert!(Angle::from_atan2(-0.0, 1.0).radians() == 0.0);
    }

    #[test]
    fn from_half_atan2_is_total_and_canonical() {
        assert_eq!(Angle::from_half_atan2(0.0, 1.0).radians(), 0.0);
        assert_eq!(Angle::from_half_atan2(0.0, -1.0).radians(), PI / 2.0);
        assert_eq!(Angle::from_half_atan2(-0.0, -1.0).radians(), PI / 2.0);
        assert_eq!(Angle::from_half_atan2(0.0, 0.0).radians(), 0.0);
    }

    #[test]
    fn direction_difference_crosses_the_seam_and_is_signed() {
        let east = Angle::<Fold<1>>::wrap_degrees(179.0).unwrap();
        let west = Angle::<Fold<1>>::wrap_degrees(-179.0).unwrap();
        let delta = east.signed_difference(west).degrees();
        assert!((delta.abs() - 2.0).abs() < 1e-9, "got {delta}");

        let a = direction(0.5);
        let b = direction(0.2);
        assert!((a.signed_difference(b).radians() - 0.3).abs() < 1e-12);
        assert!((b.signed_difference(a).radians() + 0.3).abs() < 1e-12);
        assert_eq!(a.signed_difference(a).radians(), 0.0);
    }

    #[test]
    fn difference_never_exceeds_half_a_period() {
        for degrees in [0.0_f64, 45.0, 90.0, 179.0, 181.0, 270.0, 359.0] {
            let r = degrees.to_radians();
            assert!(
                direction(r)
                    .signed_difference(direction(0.0))
                    .abs()
                    .radians()
                    <= PI
            );
            assert!(axis(r).signed_difference(axis(0.0)).abs().radians() <= PI / 2.0);
            let square = Angle::<Fold<4>>::wrap_radians(r).unwrap();
            let zero = Angle::<Fold<4>>::wrap_radians(0.0).unwrap();
            assert!(square.signed_difference(zero).abs().radians() <= PI / 4.0);
        }
    }

    #[test]
    fn axis_canonicalizes_into_quarter_turn_range() {
        let half_pi = PI / 2.0;
        assert_eq!(axis(half_pi).radians(), half_pi);
        // −π/2 is the same axis as +π/2 and folds onto it.
        assert_eq!(axis(-half_pi).radians(), half_pi);
        for turns in [-2.0, -0.75, 0.0, 0.3, 1.0, 3.5] {
            let a = axis(turns * PI);
            assert!(
                a.radians() > -half_pi && a.radians() <= half_pi,
                "{turns}·π → {}",
                a.radians()
            );
        }
    }

    #[test]
    fn axis_treats_opposite_angles_as_one_axis() {
        assert!(axis(0.4).signed_difference(axis(0.4 + PI)).abs().radians() < 1e-12);
        let c = Angle::<Fold<2>>::wrap_degrees(80.0).unwrap();
        let d = Angle::<Fold<2>>::wrap_degrees(-100.0).unwrap();
        assert!(c.signed_difference(d).abs().radians() < 1e-12);
        // 80° and −80° are 20° apart, not 160°.
        let e = Angle::<Fold<2>>::wrap_degrees(-80.0).unwrap();
        assert!((c.signed_difference(e).abs().degrees() - 20.0).abs() < 1e-9);
    }

    #[test]
    fn square_lies_straight_in_the_middle_of_its_range() {
        // One degree either side of straight reads as ∓1, not as 89 and 1.
        let left = Angle::<Fold<4>>::wrap_degrees(-1.0).unwrap();
        let right = Angle::<Fold<4>>::wrap_degrees(91.0).unwrap();
        assert!((left.degrees() + 1.0).abs() < 1e-12);
        assert!((right.degrees() - 1.0).abs() < 1e-12);
        // The jump sits at ±45°, and the upper end is the inclusive one.
        assert!((Angle::<Fold<4>>::wrap_degrees(45.0).unwrap().degrees() - 45.0).abs() < 1e-12);
        assert!((Angle::<Fold<4>>::wrap_degrees(-45.0).unwrap().degrees() - 45.0).abs() < 1e-12);
        assert!((Fold::<4>.period_radians() - PI / 2.0).abs() < 1e-15);
    }

    #[test]
    fn to_fold_forgets_towards_more_symmetry() {
        let north = direction(PI / 2.0);
        let south = direction(-PI / 2.0);
        let east = direction(0.0);
        let west = direction(PI);
        let apart = |a: Angle<Fold<1>>, b: Angle<Fold<1>>| {
            a.to_fold::<2>()
                .signed_difference(b.to_fold::<2>())
                .abs()
                .radians()
        };
        assert!(apart(north, south) < 1e-12);
        assert!(apart(east, west) < 1e-12);
        assert!((apart(north, east) - PI / 2.0).abs() < 1e-12);
        // An axis read as a square, and an amount of turn read as a hexagon.
        assert!((axis(PI / 2.0).to_fold::<4>().radians()).abs() < 1e-12);
        let hexagon = Angle::from_degrees(70.0).unwrap().to_fold::<6>();
        assert!((hexagon.degrees() - 10.0).abs() < 1e-12);
    }

    #[test]
    fn to_unwrapped_is_the_canonical_representative() {
        let square = Angle::<Fold<4>>::wrap_degrees(100.0).unwrap();
        assert!((square.to_unwrapped().degrees() - 10.0).abs() < 1e-12);
    }

    #[test]
    fn dyn_fold_matches_the_static_fold() {
        let six = NonZeroUsize::new(6).unwrap();
        let four = NonZeroUsize::new(4).unwrap();
        for degrees in [-200.0_f64, -31.0, 0.0, 29.0, 30.0, 61.0, 400.0] {
            let fixed = Angle::<Fold<6>>::wrap_degrees(degrees).unwrap();
            let dynamic = Angle::<DynFold>::wrap_radians(degrees.to_radians(), six).unwrap();
            assert_eq!(fixed.radians(), dynamic.radians());
            assert_eq!(fixed.to_dyn_fold(), dynamic);
            assert_eq!(dynamic.try_to_fold::<6>().unwrap(), fixed);
        }
        let a = Angle::<DynFold>::wrap_radians(0.3, six).unwrap();
        let b = Angle::<DynFold>::wrap_radians(0.1, six).unwrap();
        assert!((a.signed_difference(b).unwrap().radians() - 0.2).abs() < 1e-12);
        assert_eq!(a.folds(), six);
        assert_eq!(a.period(), DynFold::new(six));

        // Different fold counts wrap at different seams.
        let c = Angle::<DynFold>::wrap_radians(0.1, four).unwrap();
        let Err(p) = a.signed_difference(c) else {
            panic!("mixed fold counts must be rejected")
        };
        assert_eq!(p.value(), Value::Usize(4));
        // Six folds read as twelve forget; read as four they would invent.
        assert!(a.try_to_fold::<12>().is_ok());
        let Err(p) = a.try_to_fold::<4>() else {
            panic!("a non-multiple must be rejected")
        };
        assert_eq!(p.requirement(), Requirement::MultipleOf(6));
    }

    #[test]
    fn isotropic_carries_nothing() {
        let disk = Angle::isotropic();
        assert_eq!(core::mem::size_of_val(&disk), 0);
        assert_eq!(disk, direction(1.0).to_isotropic());
        assert_eq!(disk.period(), Isotropic);
    }

    #[test]
    fn angles_are_copy_and_debug() {
        let a = direction(1.0);
        let b = a; // Copy
        assert_eq!(a, b);
        assert!(format!("{a:?}").contains("Angle"));
        assert_eq!(
            core::mem::size_of::<Angle<Fold<3>>>(),
            core::mem::size_of::<f64>()
        );
    }
}

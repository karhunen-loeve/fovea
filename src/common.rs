use crate::error::{ParameterError, Requirement, Value};

/// The `Size` struct represents the dimensions of an image.
///
/// # Example
/// ```
/// # use fovea::Size;
/// let size = Size::new(640, 480);
/// assert_eq!(size.area(), 640 * 480);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
}
impl Size {
    /// Creates a `Size` with the given `width` and `height`.
    #[inline]
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height }
    }
    /// Computes the area as `width * height`.
    ///
    /// # Panics
    /// Panics if the multiplication overflows `usize`. For untrusted or
    /// large dimensions prefer [`Self::checked_area`].
    #[inline]
    pub fn area(&self) -> usize {
        self.width
            .checked_mul(self.height)
            .expect("Size::area: width * height overflows usize")
    }

    /// Computes `width * height`, returning `None` on overflow.
    ///
    /// Used by storage constructors that must validate buffer sizes
    /// without panicking on hostile input.
    #[inline]
    pub fn checked_area(&self) -> Option<usize> {
        self.width.checked_mul(self.height)
    }
}

impl From<(usize, usize)> for Size {
    #[inline]
    fn from(value: (usize, usize)) -> Self {
        Self::new(value.0, value.1)
    }
}

/// The `Coordinate` struct represents a coordinate in 2D space with x and y coordinates.
///
/// # Example
/// ```
/// # use fovea::Coordinate;
/// let coordinate = Coordinate::new(10, 20);
/// assert_eq!(coordinate.x, 10);
/// assert_eq!(coordinate.y, 20);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coordinate {
    /// Horizontal position.
    pub x: usize,
    /// Vertical position.
    pub y: usize,
}
impl Coordinate {
    /// Creates a `Coordinate` at the given `(x, y)` position.
    #[inline]
    pub fn new(x: usize, y: usize) -> Self {
        Self { x, y }
    }

    /// Applies an [`Offset`], returning `None` if the result would leave
    /// the non-negative quadrant.
    ///
    /// This is the lower half of a neighbourhood bounds check, and it is
    /// the only one the crate open-codes. The upper half needs no new
    /// concept: [`ImageView::get`](crate::image::ImageView::get) already
    /// returns `Option`, so the whole check composes from two operations
    /// that each say what they mean.
    ///
    /// # Example
    /// ```
    /// # use fovea::{Coordinate, Offset};
    /// let c = Coordinate::new(0, 4);
    /// assert_eq!(c.checked_add(Offset::new(2, -1)), Some(Coordinate::new(2, 3)));
    /// assert_eq!(c.checked_add(Offset::new(-1, 0)), None); // off the left edge
    /// ```
    #[inline]
    #[must_use]
    pub const fn checked_add(self, offset: Offset) -> Option<Self> {
        match (
            self.x.checked_add_signed(offset.dx as isize),
            self.y.checked_add_signed(offset.dy as isize),
        ) {
            (Some(x), Some(y)) => Some(Self { x, y }),
            _ => None,
        }
    }

    /// The [`SignedCoordinate`] one [`Offset`] away, which may lie outside
    /// the image.
    ///
    /// The total sibling of [`checked_add`](Self::checked_add): where that
    /// answers "is there a pixel there", this keeps the position so a
    /// [`BorderPolicy`](crate::border::BorderPolicy) or a tracer can decide
    /// what an outside position means. A component past `isize::MAX`, which
    /// no pixel of any image has, saturates rather than wrapping.
    ///
    /// # Example
    /// ```
    /// # use fovea::{Coordinate, Offset, SignedCoordinate};
    /// let c = Coordinate::new(0, 4);
    /// assert_eq!(c.step(Offset::new(-1, 1)), SignedCoordinate::new(-1, 5));
    /// ```
    #[inline]
    #[must_use]
    pub const fn step(self, by: Offset) -> SignedCoordinate {
        let x = if self.x > isize::MAX as usize {
            isize::MAX
        } else {
            self.x as isize
        };
        let y = if self.y > isize::MAX as usize {
            isize::MAX
        } else {
            self.y as isize
        };
        SignedCoordinate::new(x, y).step(by)
    }

    /// The [`Offset`] that carries `self` to `other`.
    ///
    /// The inverse of [`checked_add`](Self::checked_add) for any pair
    /// whose separation fits an `i32`, which is every pair of positions in
    /// an image this crate can hold in memory. Components beyond that
    /// range **saturate** rather than wrapping, so a nonsensical input
    /// stays ordered instead of changing sign.
    ///
    /// # Example
    /// ```
    /// # use fovea::{Coordinate, Offset};
    /// let a = Coordinate::new(4, 4);
    /// let b = Coordinate::new(5, 3);
    /// assert_eq!(a.offset_to(b), Offset::new(1, -1));
    /// assert_eq!(a.checked_add(a.offset_to(b)), Some(b));
    /// ```
    #[inline]
    #[must_use]
    pub fn offset_to(self, other: Self) -> Offset {
        #[inline]
        fn delta(from: usize, to: usize) -> i32 {
            if to >= from {
                i32::try_from(to - from).unwrap_or(i32::MAX)
            } else {
                i32::try_from(from - to).map_or(i32::MIN, |d| -d)
            }
        }
        Offset::new(delta(self.x, other.x), delta(self.y, other.y))
    }
}

impl From<(usize, usize)> for Coordinate {
    #[inline]
    fn from(value: (usize, usize)) -> Self {
        Self::new(value.0, value.1)
    }
}

/// A **signed** pixel position: a point on the pixel grid that may
/// legitimately lie outside the frame on any side.
///
/// The third member of the coordinate family. [`Coordinate`] addresses
/// pixels that can exist, so it is unsigned; [`Point`](crate::Point)
/// carries sub-pixel positions, in the space of the image they lie in; `SignedCoordinate` names whole-pixel positions
/// anywhere on the grid. Three places need one: a neighbourhood that
/// reaches past the image edge (what a
/// [`BorderPolicy`](crate::border::BorderPolicy) resolves), a shape that
/// extends past the frame (what the [`draw`](crate::draw) primitives clip
/// against), and a contour tracer whose backtrack position sits left of
/// column 0.
///
/// The width is `isize` because no image can hold more than `isize::MAX`
/// bytes, so every pixel of every image has a `SignedCoordinate`, and
/// [`Coordinate::step`] never fails.
///
/// A signed position becomes a pixel again only relative to an image size,
/// through [`within`](Self::within), which is the whole bounds check in one
/// place. Tuples convert with `.into()`, so call sites stay terse; the typed
/// fields are what make a `(y, x)` transposition visible when shapes are
/// stored or built from data.
///
/// # Example
/// ```
/// # use fovea::{Coordinate, Offset, SignedCoordinate, Size};
/// let p = Coordinate::new(0, 4).step(Offset::new(-1, 0));
/// assert_eq!(p, SignedCoordinate::new(-1, 4)); // left of the frame
/// assert_eq!(p.within(Size::new(8, 8)), None);
///
/// let q = p.step(Offset::new(2, 0));
/// assert_eq!(q.within(Size::new(8, 8)), Some(Coordinate::new(1, 4)));
///
/// let r: SignedCoordinate = (4, 5).into();
/// assert_eq!(r, SignedCoordinate::new(4, 5));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SignedCoordinate {
    /// Horizontal position; negative is left of the frame.
    pub x: isize,
    /// Vertical position; negative is above the frame.
    pub y: isize,
}

impl SignedCoordinate {
    /// Creates a `SignedCoordinate` at the given `(x, y)` position.
    #[inline]
    #[must_use]
    pub const fn new(x: isize, y: isize) -> Self {
        Self { x, y }
    }

    /// The position one [`Offset`] away.
    ///
    /// Saturates at `isize::MIN` and `isize::MAX` instead of wrapping, so a
    /// position that far out stays on its side of the grid; no image
    /// reaches either end, so [`within`](Self::within) reports it outside
    /// either way.
    ///
    /// # Example
    /// ```
    /// # use fovea::{Offset, SignedCoordinate};
    /// let p = SignedCoordinate::new(-1, 3).step(Offset::new(2, -4));
    /// assert_eq!(p, SignedCoordinate::new(1, -1));
    /// ```
    #[inline]
    #[must_use]
    pub const fn step(self, by: Offset) -> Self {
        Self {
            x: self.x.saturating_add(by.dx as isize),
            y: self.y.saturating_add(by.dy as isize),
        }
    }

    /// The pixel at this position in an image of `size`, or `None` if the
    /// position lies outside it on any side.
    ///
    /// # Example
    /// ```
    /// # use fovea::{Coordinate, SignedCoordinate, Size};
    /// let size = Size::new(4, 3);
    /// assert_eq!(SignedCoordinate::new(3, 2).within(size), Some(Coordinate::new(3, 2)));
    /// assert_eq!(SignedCoordinate::new(4, 2).within(size), None); // right of the frame
    /// assert_eq!(SignedCoordinate::new(0, -1).within(size), None); // above it
    /// ```
    #[inline]
    #[must_use]
    pub const fn within(self, size: Size) -> Option<Coordinate> {
        if self.x < 0 || self.y < 0 {
            return None;
        }
        let (x, y) = (self.x as usize, self.y as usize);
        if x < size.width && y < size.height {
            Some(Coordinate { x, y })
        } else {
            None
        }
    }
}

impl From<(isize, isize)> for SignedCoordinate {
    #[inline]
    fn from(value: (isize, isize)) -> Self {
        Self::new(value.0, value.1)
    }
}

impl From<&(isize, isize)> for SignedCoordinate {
    #[inline]
    fn from(value: &(isize, isize)) -> Self {
        Self::new(value.0, value.1)
    }
}

impl From<&SignedCoordinate> for SignedCoordinate {
    #[inline]
    fn from(value: &SignedCoordinate) -> Self {
        *value
    }
}

impl TryFrom<Coordinate> for SignedCoordinate {
    type Error = core::num::TryFromIntError;

    /// Fails only for a position past `isize::MAX` along either axis, which
    /// no pixel of any image can have. [`Coordinate::step`] is the total
    /// alternative for positions that come from an image.
    fn try_from(value: Coordinate) -> Result<Self, Self::Error> {
        Ok(Self {
            x: isize::try_from(value.x)?,
            y: isize::try_from(value.y)?,
        })
    }
}

/// A signed step on the pixel grid: the displacement from one
/// [`Coordinate`] to another.
///
/// `Offset` is the crate's vocabulary for "a neighbour is this way" —
/// a connectivity neighbourhood, a detector's sampling ring, a chain-code
/// direction, a filter tap. All of those are the same concept, and before
/// this type existed they were spelled as bare tuples in four widths.
///
/// It is **not** an invariant-carrying parameter type like [`Sigma`]:
/// every `(dx, dy)` pair is a meaningful step, so there is nothing to
/// validate and no `try_new`. What it buys is the field names. A
/// positional pair lets `from_offset(dy, dx)` compile and quietly answer
/// the wrong question, and a transposed filter tap is a different kernel
/// that still type-checks; neither survives named `dx` and `dy`.
///
/// Deliberately not an arithmetic type. There is no `Add`, no `Neg` and no
/// `From<(i32, i32)>` — the last of those would hand the positional
/// hazard straight back. The one operation is
/// [`Coordinate::checked_add`], where the widening and the
/// non-negative check happen together.
///
/// `i32` because ring and kernel radii are single digits, and because it
/// was already the majority spelling of the four.
///
/// # Example
/// ```
/// # use fovea::{Coordinate, Offset};
/// const NORTH: Offset = Offset::new(0, -1); // y grows downward
/// assert_eq!(NORTH.dy, -1);
///
/// // Applying one is checked, so the image edge is not a special case.
/// assert_eq!(Coordinate::new(3, 3).checked_add(NORTH), Some(Coordinate::new(3, 2)));
/// assert_eq!(Coordinate::new(3, 0).checked_add(NORTH), None);
/// ```
///
/// # What will not compile
///
/// There is no conversion from a pair, and that is the point: the pair is
/// the shape a transposed step slips through.
///
/// ```compile_fail
/// use fovea::{Coordinate, Offset};
///
/// // ERROR: the trait bound `Offset: From<(i32, i32)>` is not satisfied.
/// let step: Offset = (0, -1).into();
/// let _ = Coordinate::new(3, 3).checked_add(step);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Offset {
    /// Horizontal step, positive to the right.
    pub dx: i32,
    /// Vertical step, positive **downward** — image coordinates.
    pub dy: i32,
}

impl Offset {
    /// The zero step: the site itself.
    pub const ZERO: Self = Self::new(0, 0);

    /// Creates an `Offset` of `dx` columns and `dy` rows.
    #[inline]
    #[must_use]
    pub const fn new(dx: i32, dy: i32) -> Self {
        Self { dx, dy }
    }
}

/// The `Rectangle` struct represents a rectangle defined by an offset coordinate and size.
///
/// # Example
/// ```
/// # use fovea::{Coordinate, Size, Rectangle};
/// let rect = Rectangle::new(Coordinate::new(10, 20), Size::new(100, 50));
/// assert_eq!(rect.offset.x, 10);
/// assert_eq!(rect.offset.y, 20);
/// assert_eq!(rect.size.width, 100);
/// assert_eq!(rect.size.height, 50);
/// assert_eq!(rect.area(), 100 * 50);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rectangle {
    /// Top-left corner of the rectangle.
    pub offset: Coordinate,
    /// Width and height of the rectangle.
    pub size: Size,
}

impl Rectangle {
    /// Creates a `Rectangle` with the given top-left `offset` and `size`.
    #[inline]
    pub fn new(offset: impl Into<Coordinate>, size: impl Into<Size>) -> Self {
        Self {
            offset: offset.into(),
            size: size.into(),
        }
    }
    /// Returns the area as `size.width * size.height`.
    #[inline]
    pub fn area(&self) -> usize {
        self.size.area()
    }
    /// Returns the x-coordinate of the left edge (`offset.x`).
    #[inline]
    pub fn left(&self) -> usize {
        self.offset.x
    }
    /// Returns the exclusive right edge `offset.x + size.width`.
    ///
    /// # Panics
    /// Panics on `usize` overflow. For untrusted geometry, use
    /// [`Self::checked_right`].
    #[inline]
    pub fn right(&self) -> usize {
        self.offset
            .x
            .checked_add(self.size.width)
            .expect("Rectangle::right: offset.x + size.width overflows usize")
    }
    /// Returns the y-coordinate of the top edge (`offset.y`).
    #[inline]
    pub fn top(&self) -> usize {
        self.offset.y
    }
    /// Returns the exclusive bottom edge `offset.y + size.height`.
    ///
    /// # Panics
    /// Panics on `usize` overflow. For untrusted geometry, use
    /// [`Self::checked_bottom`].
    #[inline]
    pub fn bottom(&self) -> usize {
        self.offset
            .y
            .checked_add(self.size.height)
            .expect("Rectangle::bottom: offset.y + size.height overflows usize")
    }

    /// Returns `Some(offset.x + size.width)`, or `None` on overflow.
    #[inline]
    pub fn checked_right(&self) -> Option<usize> {
        self.offset.x.checked_add(self.size.width)
    }

    /// Returns `Some(offset.y + size.height)`, or `None` on overflow.
    #[inline]
    pub fn checked_bottom(&self) -> Option<usize> {
        self.offset.y.checked_add(self.size.height)
    }
}

/// A step size for sliding window iteration, wrapping a [`Size`].
///
/// `Stride` is a newtype around `Size` that represents how far a sliding
/// window advances between successive positions (horizontal and vertical
/// step). It exists to prevent accidental argument swapping between window
/// size and stride — both are `Size`-shaped, but mean different things.
///
/// # Example
///
/// ```
/// # use fovea::{Stride, Size};
/// // Explicit construction
/// let stride = Stride::new(2, 2);
/// assert_eq!(stride.horizontal(), 2);
/// assert_eq!(stride.vertical(), 2);
///
/// // From a Size
/// let stride = Stride::from(Size::new(3, 1));
/// assert_eq!(stride.horizontal(), 3);
/// assert_eq!(stride.vertical(), 1);
///
/// // From a tuple
/// let stride = Stride::from((4, 4));
/// assert_eq!(stride.horizontal(), 4);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stride(Size);

impl Stride {
    /// Creates a new `Stride` with the given horizontal and vertical step.
    #[inline]
    pub fn new(horizontal: usize, vertical: usize) -> Self {
        Self(Size::new(horizontal, vertical))
    }

    /// Unit stride — advances by one pixel in each direction.
    #[inline]
    pub fn one() -> Self {
        Self(Size::new(1, 1))
    }

    /// The horizontal step (number of pixels to advance in x).
    #[inline]
    pub fn horizontal(&self) -> usize {
        self.0.width
    }

    /// The vertical step (number of pixels to advance in y).
    #[inline]
    pub fn vertical(&self) -> usize {
        self.0.height
    }

    /// Returns the inner `Size`.
    #[inline]
    pub fn as_size(&self) -> Size {
        self.0
    }
}

impl From<Size> for Stride {
    #[inline]
    fn from(size: Size) -> Self {
        Self(size)
    }
}

impl From<(usize, usize)> for Stride {
    #[inline]
    fn from(value: (usize, usize)) -> Self {
        Self(Size::new(value.0, value.1))
    }
}

/// A validated Gaussian σ: finite and strictly positive.
///
/// `Sigma` is an invariant-carrying parameter type: the validation
/// happens once, where the value is born, and every function taking a
/// `Sigma` is total in it, the same idea as `std::num::NonZeroUsize`.
///
/// - Literals use the [`sigma!`](crate::sigma) macro. It is an inline
///   `const` block, so an invalid literal is a **compile error** and a
///   runtime value does not type-check at all.
/// - Values computed from data (an estimator, a scale-space formula, an
///   image statistic) use [`Sigma::try_new`] and handle the error where
///   the computation produced the bad value.
/// - [`Sigma::new`] is the checked `const fn` underneath the macro. It
///   returns [`Option`], so reaching for it by name cannot abort.
///
/// # Example
///
/// ```
/// use fovea::{Sigma, sigma};
///
/// const BLUR: Sigma = sigma!(1.4); // checked at compile time
///
/// let estimated = 0.8_f32 * 2.0;
/// let sigma = Sigma::try_new(estimated)?; // checked where it is computed
/// assert_eq!(sigma.get(), 1.6);
/// # Ok::<(), fovea::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct Sigma(f32);

impl Sigma {
    /// Creates a `Sigma`, returning `None` if the value is not finite and
    /// strictly positive.
    ///
    /// This is the `const fn` the [`sigma!`](crate::sigma) macro wraps.
    /// Prefer the macro for literals, since it moves the check to compile
    /// time, and [`Self::try_new`] for values computed from data, since it
    /// reports a reason.
    #[must_use]
    pub const fn new(value: f32) -> Option<Self> {
        if value.is_finite() && value > 0.0 {
            Some(Self(value))
        } else {
            None
        }
    }

    /// Creates a `Sigma` from a computed value, validating it.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterError`](crate::error::ParameterError) if `value` is zero, negative,
    /// NaN, or infinite.
    pub fn try_new(value: f32) -> Result<Self, ParameterError> {
        if value.is_finite() && value > 0.0 {
            Ok(Self(value))
        } else {
            Err(ParameterError::new(
                "sigma",
                Requirement::FinitePositive,
                Value::F32(value),
            ))
        }
    }

    /// Returns the raw value.
    #[must_use]
    #[inline]
    pub const fn get(self) -> f32 {
        self.0
    }
}

/// A [`Sigma`] literal, checked at compile time.
///
/// Expands to an inline `const` block, which has two consequences worth
/// knowing before reaching for it:
///
/// - An invalid literal is a **compile error**, not a runtime abort. This
///   is the reason the macro exists: a `const fn` would be checked at
///   compile time only when the compiler happens to evaluate it there.
/// - A value that is not a constant expression does not compile
///   (`error[E0435]`). For those, use [`Sigma::try_new`], which reports a
///   reason the caller can act on.
///
/// # Example
///
/// ```
/// use fovea::{Sigma, sigma};
/// use fovea::transform::gaussian_blur;
/// # use fovea::border::Clamp;
/// # use fovea::image::Image;
/// # use fovea::pixel::MonoF32;
///
/// // In argument position, where the macro is shortest.
/// # let img: Image<MonoF32> = Image::fill(8, 8, MonoF32::new(0.5));
/// let blurred: Image<MonoF32> = gaussian_blur(&img, sigma!(1.4), &Clamp);
///
/// // And in a `const` item.
/// const BLUR: Sigma = sigma!(1.4);
/// assert_eq!(BLUR.get(), 1.4);
/// ```
///
/// A σ of zero is not a blur, so it does not build:
///
/// ```compile_fail
/// use fovea::sigma;
/// // ERROR: evaluation panicked: must be finite and strictly positive
/// let _ = sigma!(0.0);
/// ```
#[macro_export]
macro_rules! sigma {
    ($value:expr) => {
        const { $crate::Sigma::new($value).expect($crate::error::Requirement::FinitePositive.text()) }
    };
}

/// A validated sampling distance in base-image pixels: finite and
/// strictly positive.
///
/// Carries the [`Decimated`](crate::image::Decimated) grid spacing:
/// `2.0` for octave 1 of a 2× pyramid, `0.5` for an upsampled
/// octave −1. Same construction discipline as [`Sigma`]: the
/// [`pixel_distance!`](crate::pixel_distance) macro for literals,
/// [`PixelDistance::try_new`] for values derived from a decimation chain,
/// and [`PixelDistance::new`] as the checked `const fn` under the macro.
///
/// # Example
///
/// ```
/// use fovea::{PixelDistance, pixel_distance};
///
/// const OCTAVE_1: PixelDistance = pixel_distance!(2.0);
/// assert_eq!(OCTAVE_1.get(), 2.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct PixelDistance(f64);

impl PixelDistance {
    /// Creates a `PixelDistance`, returning `None` if the value is not
    /// finite and strictly positive.
    ///
    /// This is the `const fn` the
    /// [`pixel_distance!`](crate::pixel_distance) macro wraps. Prefer the
    /// macro for literals and [`Self::try_new`] for values computed from
    /// data.
    #[must_use]
    pub const fn new(value: f64) -> Option<Self> {
        if value.is_finite() && value > 0.0 {
            Some(Self(value))
        } else {
            None
        }
    }

    /// Creates a `PixelDistance` from a computed value, validating it.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterError`](crate::error::ParameterError) if `value` is zero, negative,
    /// NaN, or infinite.
    pub fn try_new(value: f64) -> Result<Self, ParameterError> {
        if value.is_finite() && value > 0.0 {
            Ok(Self(value))
        } else {
            Err(ParameterError::new(
                "pixel distance",
                Requirement::FinitePositive,
                Value::F64(value),
            ))
        }
    }

    /// Returns the raw value.
    #[must_use]
    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// A [`PixelDistance`] literal, checked at compile time.
///
/// The [`sigma!`](crate::sigma) macro's counterpart for grid spacings; see
/// it for why this is a macro and not a `const fn`. A value that is not a
/// constant expression does not compile (`error[E0435]`); use
/// [`PixelDistance::try_new`] there.
///
/// # Example
///
/// ```
/// use fovea::{PixelDistance, pixel_distance};
///
/// const OCTAVE_1: PixelDistance = pixel_distance!(2.0);
/// assert_eq!(OCTAVE_1.get(), 2.0);
/// assert_eq!(pixel_distance!(0.5).get(), 0.5); // an upsampled octave
/// ```
///
/// A spacing of zero would collapse the grid, so it does not build:
///
/// ```compile_fail
/// use fovea::pixel_distance;
/// // ERROR: evaluation panicked: must be finite and strictly positive
/// let _ = pixel_distance!(0.0);
/// ```
#[macro_export]
macro_rules! pixel_distance {
    ($value:expr) => {
        const {
            $crate::PixelDistance::new($value)
                .expect($crate::error::Requirement::FinitePositive.text())
        }
    };
}

/// A validated geometric tolerance in pixels: finite and non-negative.
///
/// The maximum deviation a caller is willing to accept, e.g. the ε of
/// [`approximate_polygon`](crate::analyze::contours::approximate_polygon).
/// Unlike [`Sigma`] and [`PixelDistance`], **zero is a valid value**: a
/// tolerance of `0.0` accepts no deviation at all (for polygon
/// approximation, only exactly collinear vertices are removed). Same
/// construction discipline as the other parameter types: the
/// [`tolerance!`](crate::tolerance) macro for literals,
/// [`Tolerance::try_new`] for computed values, and [`Tolerance::new`] as
/// the checked `const fn` under the macro.
///
/// # Example
///
/// ```
/// use fovea::{Tolerance, tolerance};
///
/// const HALF_PIXEL: Tolerance = tolerance!(0.5);
/// assert_eq!(HALF_PIXEL.get(), 0.5);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct Tolerance(f64);

impl Tolerance {
    /// Creates a `Tolerance`, returning `None` if the value is NaN,
    /// infinite, or negative.
    ///
    /// This is the `const fn` the [`tolerance!`](crate::tolerance) macro
    /// wraps. Prefer the macro for literals and [`Self::try_new`] for
    /// values computed from data.
    #[must_use]
    pub const fn new(value: f64) -> Option<Self> {
        if value.is_finite() && value >= 0.0 {
            Some(Self(value))
        } else {
            None
        }
    }

    /// Creates a `Tolerance` from a computed value, validating it.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterError`](crate::error::ParameterError) if `value` is NaN, infinite,
    /// or negative.
    pub fn try_new(value: f64) -> Result<Self, ParameterError> {
        if value.is_finite() && value >= 0.0 {
            Ok(Self(value))
        } else {
            Err(ParameterError::new(
                "tolerance",
                Requirement::FiniteNonNegative,
                Value::F64(value),
            ))
        }
    }

    /// Returns the raw value.
    #[must_use]
    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// A [`Tolerance`] literal, checked at compile time.
///
/// The [`sigma!`](crate::sigma) macro's counterpart for geometric
/// tolerances; see it for why this is a macro and not a `const fn`. A
/// value that is not a constant expression does not compile
/// (`error[E0435]`); use [`Tolerance::try_new`] there.
///
/// # Example
///
/// ```
/// use fovea::{Tolerance, tolerance};
///
/// const HALF_PIXEL: Tolerance = tolerance!(0.5);
/// assert_eq!(HALF_PIXEL.get(), 0.5);
/// assert_eq!(tolerance!(0.0).get(), 0.0); // zero accepts no deviation
/// ```
///
/// A negative tolerance accepts nothing at all, so it does not build:
///
/// ```compile_fail
/// use fovea::tolerance;
/// // ERROR: evaluation panicked: must be finite and non-negative
/// let _ = tolerance!(-0.5);
/// ```
#[macro_export]
macro_rules! tolerance {
    ($value:expr) => {
        const {
            $crate::Tolerance::new($value)
                .expect($crate::error::Requirement::FiniteNonNegative.text())
        }
    };
}

/// A validated square-window side length: odd and non-zero.
///
/// The side of a neighbourhood centred on the pixel being processed, in
/// pixels: the `window` of
/// [`adaptive_threshold`](crate::analyze::threshold::adaptive_threshold).
/// An even side has no centre pixel and a zero side has no pixels at all,
/// so both are rejected; `1` is valid and degenerate (the window is the
/// pixel itself).
///
/// This is **one axis**, not a window. Whether a consumer applies it to
/// both axes is the consumer's choice: `adaptive_threshold` does, and
/// documents its neighbourhood as `window × window`. A window with
/// independent width and height is a [`Size`], which is what
/// [`SlidingWindow`](crate::image::SlidingWindow) takes.
///
/// Unlike [`Sigma`] and [`Tolerance`], whose invariants are inequalities
/// on a float, this one is a *parity* property, which is why the name
/// states it, the same choice `NonZeroUsize` makes. Same construction
/// discipline as the other parameter types: the
/// [`window!`](crate::window) macro for literals,
/// [`OddWindowSide::try_new`] for values computed from data, and
/// [`OddWindowSide::new`] as the checked `const fn` under the macro.
///
/// The side length rather than the radius is the wrapped quantity,
/// matching OpenCV's `blockSize` and scikit-image's `block_size`, so a
/// number read off a reference implementation transfers unchanged. Use
/// [`radius`](Self::radius) where the half-width is what the loop needs;
/// for an odd side it is exact.
///
/// # Example
///
/// ```
/// use fovea::{OddWindowSide, window};
///
/// const LOCAL: OddWindowSide = window!(15);
/// assert_eq!(LOCAL.get(), 15);
/// assert_eq!(LOCAL.radius(), 7);
///
/// // An even side is rejected where it is computed, not where it is used.
/// let from_data = 2 * 8;
/// assert!(OddWindowSide::try_new(from_data).is_err());
/// ```
///
/// An invalid literal does not compile at all, which is the point of the
/// macro:
///
/// ```compile_fail
/// use fovea::window;
/// // ERROR: evaluation panicked: must be odd
/// let _ = window!(16);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct OddWindowSide(usize);

impl OddWindowSide {
    /// Creates an `OddWindowSide`, returning `None` if `side` is zero or
    /// even.
    ///
    /// This is the `const fn` the [`window!`](crate::window) macro wraps.
    /// Prefer the macro for literals and [`Self::try_new`] for values
    /// computed from data.
    #[must_use]
    pub const fn new(side: usize) -> Option<Self> {
        if side != 0 && side % 2 == 1 {
            Some(Self(side))
        } else {
            None
        }
    }

    /// Creates an `OddWindowSide` from a computed value, validating it.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterError`](crate::error::ParameterError) if `side` is zero or even.
    pub fn try_new(side: usize) -> Result<Self, ParameterError> {
        if side != 0 && side % 2 == 1 {
            Ok(Self(side))
        } else {
            Err(ParameterError::new(
                "window side",
                Requirement::Odd,
                Value::Usize(side),
            ))
        }
    }

    /// Returns the side length.
    #[must_use]
    #[inline]
    pub const fn get(self) -> usize {
        self.0
    }

    /// Returns the half-width: `(side − 1) / 2`, exact because the side is
    /// odd.
    ///
    /// A window of side `s` centred on `(x, y)` spans
    /// `x − radius ..= x + radius` before any clipping.
    #[must_use]
    pub const fn radius(self) -> usize {
        self.0 / 2
    }
}

/// An [`OddWindowSide`] literal, checked at compile time.
///
/// Named for the call site rather than the type: what a caller writes is a
/// window size, and `window!(31)` beside a `bias` argument reads as one.
/// The type keeps the longer name because it is *one axis*, which is the
/// thing a reader of the signature has to know.
///
/// The [`sigma!`](crate::sigma) macro's counterpart for window sides; see
/// it for why this is a macro and not a `const fn`. A value that is not a
/// constant expression does not compile (`error[E0435]`); use
/// [`OddWindowSide::try_new`] there.
///
/// # Example
///
/// ```
/// use fovea::{OddWindowSide, window};
///
/// const LOCAL: OddWindowSide = window!(31);
/// assert_eq!(LOCAL.radius(), 15);
/// assert_eq!(window!(1).get(), 1); // valid and degenerate
/// ```
///
/// An even side has no centre pixel, so it does not build:
///
/// ```compile_fail
/// use fovea::window;
/// // ERROR: evaluation panicked: must be odd
/// let _ = window!(16);
/// ```
#[macro_export]
macro_rules! window {
    ($side:expr) => {
        const { $crate::OddWindowSide::new($side).expect($crate::error::Requirement::Odd.text()) }
    };
}

/// Which kind of stationary point the samples are expected to describe.
///
/// The fit itself is polarity-free arithmetic; this is what turns it into a
/// checked operation. A score map that is *minimized* at the best position
/// ([`SSD`](crate::transform::SSD), [`SAD`](crate::transform::SAD)) and one
/// that is maximized ([`NCC`](crate::transform::NCC), any corner response)
/// go through the same code, and naming which is expected is what lets the
/// fit refuse a surface that curves the other way instead of returning the
/// wrong stationary point with no indication.
///
/// For a template-match score map, do not name it by hand: the method
/// carries its own polarity as
/// [`ScorePolarity::EXTREMUM`](crate::transform::ScorePolarity), so
/// `SSD::EXTREMUM` cannot disagree with the map `SSD` produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extremum {
    /// The centre sample is expected to be the largest, and the fitted
    /// surface to curve downward away from its vertex.
    Maximum,
    /// The centre sample is expected to be the smallest, and the fitted
    /// surface to curve upward away from its vertex.
    Minimum,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_valid_values_round_trip() {
        assert_eq!(sigma!(1.4).get(), 1.4);
        assert_eq!(Sigma::try_new(0.5).unwrap().get(), 0.5);
        // Const construction: an invalid literal here would not compile.
        const S: Sigma = sigma!(2.0);
        assert_eq!(S.get(), 2.0);
    }

    #[test]
    fn sigma_try_new_rejects_invalid_values() {
        // Zero, negative, NaN, infinite: each can flow out of a
        // computation over data, so each is an error value.
        for value in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let Err(e) = Sigma::try_new(value) else {
                panic!("sigma {value} must be rejected as a parameter");
            };
            assert_eq!(e.requirement(), Requirement::FinitePositive);
            assert_eq!(e.value(), Value::F32(value));
        }
    }

    #[test]
    fn sigma_new_rejects_an_invalid_value() {
        // `new` is checked and total, so no call site can abort. The
        // `sigma!` macro turns the same rejection into a compile error,
        // which a `compile_fail` doctest on the macro covers.
        assert!(Sigma::new(-1.5).is_none());
        assert!(Sigma::new(0.0).is_none());
        assert!(Sigma::new(f32::NAN).is_none());
        assert!(Sigma::new(f32::INFINITY).is_none());
    }

    #[test]
    fn pixel_distance_valid_values_round_trip() {
        assert_eq!(pixel_distance!(2.0).get(), 2.0);
        assert_eq!(PixelDistance::try_new(0.5).unwrap().get(), 0.5);
        const D: PixelDistance = pixel_distance!(0.5);
        assert_eq!(D.get(), 0.5);
    }

    #[test]
    fn pixel_distance_try_new_rejects_invalid_values() {
        for value in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            let Err(e) = PixelDistance::try_new(value) else {
                panic!("pixel distance {value} must be rejected as a parameter");
            };
            assert_eq!(e.requirement(), Requirement::FinitePositive);
            assert_eq!(e.value(), Value::F64(value));
        }
    }

    #[test]
    fn pixel_distance_new_rejects_an_invalid_value() {
        assert!(PixelDistance::new(0.0).is_none());
        assert!(PixelDistance::new(-2.0).is_none());
        assert!(PixelDistance::new(f64::NAN).is_none());
    }

    #[test]
    fn odd_window_side_valid_values_round_trip() {
        assert_eq!(window!(31).get(), 31);
        assert_eq!(OddWindowSide::try_new(3).unwrap().get(), 3);
        // Const construction: an even literal here would not compile.
        const W: OddWindowSide = window!(15);
        assert_eq!(W.get(), 15);
        // A side of 1 is degenerate but valid: the window is the pixel.
        assert_eq!(window!(1).radius(), 0);
    }

    #[test]
    fn odd_window_side_try_new_rejects_even_and_zero() {
        // A window side can be computed (from a physical feature size and a
        // pixel pitch, say) and land on an even number or zero, so each is
        // an error value rather than a crash.
        for side in [0, 2, 4, 100] {
            let Err(e) = OddWindowSide::try_new(side) else {
                panic!("window side {side} must be rejected as a parameter");
            };
            assert_eq!(e.requirement(), Requirement::Odd);
            assert_eq!(e.value(), Value::Usize(side));
        }
    }

    #[test]
    fn odd_window_side_new_rejects_an_invalid_side() {
        assert!(OddWindowSide::new(8).is_none());
        assert!(OddWindowSide::new(0).is_none());
    }

    #[test]
    fn odd_window_side_radius_is_the_exact_half_width() {
        // The reason the side is the wrapped quantity and the radius is
        // derived: for an odd side the two determine each other exactly, so
        // a consumer can take either without a rounding decision.
        for side in [1, 3, 5, 31, 101] {
            let w = OddWindowSide::new(side).unwrap();
            assert_eq!(w.radius(), side / 2);
            assert_eq!(2 * w.radius() + 1, side);
        }
    }

    #[test]
    fn test_size_new() {
        let size = Size::new(640, 480);
        assert_eq!(size.width, 640);
        assert_eq!(size.height, 480);
    }

    #[test]
    fn test_size_area() {
        let size = Size::new(10, 20);
        assert_eq!(size.area(), 200);
    }

    #[test]
    fn test_size_from_tuple() {
        let size = Size::from((100, 200));
        assert_eq!(size.width, 100);
        assert_eq!(size.height, 200);
    }

    #[test]
    fn test_size_clone() {
        let size1 = Size::new(50, 60);
        let size2 = size1;
        assert_eq!(size1, size2);
    }

    #[test]
    fn test_size_copy() {
        let size1 = Size::new(50, 60);
        let size2 = size1; // Copy, not move
        assert_eq!(size1, size2); // size1 is still valid
        assert_eq!(size1.width, 50);
        assert_eq!(size1.height, 60);
    }

    #[test]
    fn test_coordinate_new() {
        let coord = Coordinate::new(10, 20);
        assert_eq!(coord.x, 10);
        assert_eq!(coord.y, 20);
    }

    #[test]
    fn test_coordinate_from_tuple() {
        let coord = Coordinate::from((15, 25));
        assert_eq!(coord.x, 15);
        assert_eq!(coord.y, 25);
    }

    #[test]
    fn test_coordinate_copy() {
        let coord1 = Coordinate::new(5, 10);
        let coord2 = coord1;
        assert_eq!(coord1, coord2);
    }

    #[test]
    fn test_rectangle_new() {
        let rect = Rectangle::new((10, 20), (100, 50));
        assert_eq!(rect.offset.x, 10);
        assert_eq!(rect.offset.y, 20);
        assert_eq!(rect.size.width, 100);
        assert_eq!(rect.size.height, 50);
    }

    #[test]
    fn test_rectangle_new_with_coordinate_and_size() {
        let rect = Rectangle::new(Coordinate::new(5, 15), Size::new(200, 100));
        assert_eq!(rect.offset.x, 5);
        assert_eq!(rect.offset.y, 15);
        assert_eq!(rect.size.width, 200);
        assert_eq!(rect.size.height, 100);
    }

    #[test]
    fn test_rectangle_area() {
        let rect = Rectangle::new((0, 0), (10, 20));
        assert_eq!(rect.area(), 200);
    }

    #[test]
    fn test_rectangle_left() {
        let rect = Rectangle::new((10, 20), (100, 50));
        assert_eq!(rect.left(), 10);
    }

    #[test]
    fn test_rectangle_right() {
        let rect = Rectangle::new((10, 20), (100, 50));
        assert_eq!(rect.right(), 110);
    }

    #[test]
    fn test_rectangle_top() {
        let rect = Rectangle::new((10, 20), (100, 50));
        assert_eq!(rect.top(), 20);
    }

    #[test]
    fn test_rectangle_bottom() {
        let rect = Rectangle::new((10, 20), (100, 50));
        assert_eq!(rect.bottom(), 70);
    }

    #[test]
    fn test_rectangle_clone() {
        let rect1 = Rectangle::new((5, 10), (50, 60));
        let rect2 = rect1;
        assert_eq!(rect1, rect2);
    }

    #[test]
    fn test_rectangle_copy() {
        let rect1 = Rectangle::new((5, 10), (50, 60));
        let rect2 = rect1; // Copy, not move
        assert_eq!(rect1, rect2); // rect1 is still valid
        assert_eq!(rect1.offset.x, 5);
        assert_eq!(rect1.size.width, 50);
    }

    #[test]
    fn test_rectangle_zero_area() {
        let rect = Rectangle::new((0, 0), (0, 0));
        assert_eq!(rect.area(), 0);
    }

    // ───────────────────────────────────────────────────────────────────
    // Stride tests
    // ───────────────────────────────────────────────────────────────────

    #[test]
    fn test_stride_new() {
        let s = Stride::new(3, 5);
        assert_eq!(s.horizontal(), 3);
        assert_eq!(s.vertical(), 5);
    }

    #[test]
    fn test_stride_one() {
        let s = Stride::one();
        assert_eq!(s.horizontal(), 1);
        assert_eq!(s.vertical(), 1);
    }

    #[test]
    fn test_stride_as_size() {
        let s = Stride::new(4, 7);
        let sz = s.as_size();
        assert_eq!(sz.width, 4);
        assert_eq!(sz.height, 7);
    }

    #[test]
    fn test_stride_from_size() {
        let sz = Size::new(2, 3);
        let s = Stride::from(sz);
        assert_eq!(s.horizontal(), 2);
        assert_eq!(s.vertical(), 3);
    }

    #[test]
    fn test_stride_from_tuple() {
        let s = Stride::from((10, 20));
        assert_eq!(s.horizontal(), 10);
        assert_eq!(s.vertical(), 20);
    }

    #[test]
    fn test_stride_copy() {
        let s1 = Stride::new(5, 6);
        let s2 = s1; // Copy
        assert_eq!(s1, s2);
        assert_eq!(s1.horizontal(), 5);
    }

    #[test]
    fn test_stride_clone() {
        let s1 = Stride::new(8, 9);
        let s2 = s1;
        assert_eq!(s1, s2);
    }

    #[test]
    fn test_stride_debug() {
        let s = Stride::new(1, 2);
        let dbg = format!("{:?}", s);
        assert!(dbg.contains("Stride"));
    }

    #[test]
    fn test_stride_eq() {
        assert_eq!(Stride::new(3, 3), Stride::new(3, 3));
        assert_ne!(Stride::new(3, 3), Stride::new(3, 4));
        assert_ne!(Stride::new(3, 3), Stride::new(4, 3));
    }

    // ── B2: checked arithmetic for sizes and rectangles ──

    #[test]
    fn size_checked_area_returns_some_for_normal_values() {
        assert_eq!(Size::new(10, 20).checked_area(), Some(200));
        assert_eq!(Size::new(0, usize::MAX).checked_area(), Some(0));
    }

    #[test]
    fn size_checked_area_returns_none_on_overflow() {
        let huge = Size::new(usize::MAX, 2);
        assert!(huge.checked_area().is_none());
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn size_area_panics_on_overflow() {
        let huge = Size::new(usize::MAX, 2);
        let _ = huge.area();
    }

    #[test]
    fn rectangle_checked_right_and_bottom() {
        let r = Rectangle::new((10, 20), (100, 50));
        assert_eq!(r.checked_right(), Some(110));
        assert_eq!(r.checked_bottom(), Some(70));

        let r2 = Rectangle::new((usize::MAX - 1, 0), (10, 1));
        assert!(r2.checked_right().is_none());

        let r3 = Rectangle::new((0, usize::MAX - 1), (1, 10));
        assert!(r3.checked_bottom().is_none());
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn rectangle_right_panics_on_overflow() {
        let r = Rectangle::new((usize::MAX - 1, 0), (10, 1));
        let _ = r.right();
    }

    #[test]
    #[should_panic(expected = "overflow")]
    fn rectangle_bottom_panics_on_overflow() {
        let r = Rectangle::new((0, usize::MAX - 1), (1, 10));
        let _ = r.bottom();
    }

    // ── Offset ──────────────────────────────────────────────────────────

    #[test]
    fn checked_add_rejects_only_the_negative_half() {
        let c = Coordinate::new(0, 0);
        assert_eq!(c.checked_add(Offset::ZERO), Some(c));
        assert_eq!(c.checked_add(Offset::new(-1, 0)), None);
        assert_eq!(c.checked_add(Offset::new(0, -1)), None);
        assert_eq!(
            c.checked_add(Offset::new(3, 4)),
            Some(Coordinate::new(3, 4))
        );
        // The far edge is not this operation's business: a position past
        // the image is still a coordinate, and `ImageView::get` is what
        // rejects it.
        assert_eq!(
            Coordinate::new(usize::MAX - 1, 0).checked_add(Offset::new(1, 0)),
            Some(Coordinate::new(usize::MAX, 0))
        );
        assert_eq!(
            Coordinate::new(usize::MAX, 0).checked_add(Offset::new(1, 0)),
            None
        );
    }

    #[test]
    fn offset_to_inverts_checked_add() {
        let corners = [
            Coordinate::new(0, 0),
            Coordinate::new(7, 0),
            Coordinate::new(0, 5),
            Coordinate::new(7, 5),
        ];
        for &a in &corners {
            for &b in &corners {
                assert_eq!(a.checked_add(a.offset_to(b)), Some(b), "{a:?} -> {b:?}");
            }
        }
    }

    #[test]
    fn offset_to_saturates_rather_than_wrapping() {
        // Out of `i32` range, so the components clamp. The point is the
        // sign: a wrapping cast would turn a step right into a step left.
        let far = Coordinate::new(usize::MAX, 0).offset_to(Coordinate::new(0, usize::MAX));
        assert_eq!(far, Offset::new(i32::MIN, i32::MAX));
    }

    #[test]
    fn an_offset_is_transposition_sensitive() {
        // The whole reason the type exists: the two field orders are
        // distinguishable values, where a positional pair would have made
        // the swap invisible.
        assert_ne!(Offset::new(1, -1), Offset::new(-1, 1));
    }

    #[test]
    fn step_and_within_agree_with_checked_add() {
        // `checked_add` answers the lower half of the bounds check and
        // `within` both halves; wherever the step lands inside the image
        // the two must name the same pixel, and `within` must refuse
        // exactly the positions past either edge.
        let size = Size::new(5, 4);
        for x in 0..size.width {
            for y in 0..size.height {
                let c = Coordinate::new(x, y);
                for dx in -6..=6 {
                    for dy in -6..=6 {
                        let off = Offset::new(dx, dy);
                        let signed = c.step(off);
                        assert_eq!(
                            signed,
                            SignedCoordinate::new(
                                x as isize + dx as isize,
                                y as isize + dy as isize
                            )
                        );
                        let expected = c
                            .checked_add(off)
                            .filter(|p| p.x < size.width && p.y < size.height);
                        assert_eq!(signed.within(size), expected, "{c:?} + {off:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn signed_steps_saturate_rather_than_wrapping() {
        // No image reaches either end of isize, so a saturated position is
        // still correctly "outside"; a wrapping add would flip it to the
        // opposite side of the grid.
        let right = SignedCoordinate::new(isize::MAX, 0).step(Offset::new(1, 0));
        assert_eq!(right, SignedCoordinate::new(isize::MAX, 0));
        let up = SignedCoordinate::new(0, isize::MIN).step(Offset::new(0, -1));
        assert_eq!(up, SignedCoordinate::new(0, isize::MIN));
        // A Coordinate past isize::MAX, which no pixel has, saturates too.
        let far = Coordinate::new(usize::MAX, 0).step(Offset::ZERO);
        assert_eq!(far, SignedCoordinate::new(isize::MAX, 0));
        assert!(SignedCoordinate::try_from(Coordinate::new(usize::MAX, 0)).is_err());
        assert_eq!(
            SignedCoordinate::try_from(Coordinate::new(3, 7)).ok(),
            Some(SignedCoordinate::new(3, 7))
        );
    }

    #[test]
    fn within_rejects_every_outside_side_and_an_empty_size() {
        let size = Size::new(3, 2);
        for p in [(-1, 0), (0, -1), (3, 0), (0, 2), (isize::MIN, isize::MAX)] {
            assert_eq!(SignedCoordinate::from(p).within(size), None, "{p:?}");
        }
        assert_eq!(SignedCoordinate::new(0, 0).within(Size::new(0, 5)), None);
        assert_eq!(
            SignedCoordinate::new(2, 1).within(size),
            Some(Coordinate::new(2, 1))
        );
    }
}

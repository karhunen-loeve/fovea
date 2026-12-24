//! Multi-resolution image pyramids.
//!
//! [`Pyramid`] is the trait a chain of levels at decreasing resolution
//! implements, and [`LevelChain<L>`] is its ordinary container: generic over
//! the level type `L` rather than over the construction method, so the
//! structural truth ("what does a level contain?") lives in the type, while
//! the construction strategy
//! ([`PyramidMethod`](crate::transform::PyramidMethod)) is consumed at build
//! time and not stored — the same pattern as
//! [`ResizeMethod`](crate::transform::ResizeMethod) and
//! [`ConvertPixel`](crate::transform::ConvertPixel).
//!
//! [`Dyadic<C>`] wraps any container whose neighbouring levels halve and is
//! what turns the lift back up into
//! [`expand`](crate::image::Dyadic::expand), which needs no target size
//! because the container already holds one.
//!
//! [`Image<P>`] implements [`PyramidLevel`] directly, so a level can be a
//! plain image with no wrapper cost. Levels that answer for their own
//! geometry opt in via the [`Decimated`] / [`ScaleLevel`] capability traits:
//! [`PlacedImage<P>`] knows where its samples sit, [`ScaledImage<P>`] knows
//! that and its absolute σ. The two aliases [`PlacedPyramid<P>`] and
//! [`ScaledPyramid<P>`] name the chains the two Gaussian builders return.

use crate::error::{Error, ParameterError, Requirement, Value};
use crate::geometry::{PixelSpace, Pixels, Point};
use crate::image::{Image, ImageView, RasterImage};
use crate::{PixelDistance, Sigma, Size};

/// Why a pyramid could not be built from the levels or the target given.
///
/// Returned by [`LevelChain::try_from_levels`], [`Dyadic::try_new`] and
/// [`pyr_up`](crate::transform::pyr_up). The sizes are data, so each of
/// these is an error and not a panic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyramidError {
    /// The level list is empty. A pyramid has at least one level.
    Empty,

    /// The levels are not ordered finest to coarsest: a level is larger
    /// than its predecessor along an axis. Equal sizes are allowed. Levels
    /// are never reordered for the caller; a wrong order is reported.
    LevelOrder {
        /// Index of the first level that violates the ordering.
        index: usize,
        /// The dimensions of the preceding level.
        previous: Size,
        /// The dimensions of the offending level.
        current: Size,
    },

    /// The levels do not halve from one to the next: a level's size is not
    /// its predecessor's ceiling-halved size along both axes, which is the
    /// relation [`pyr_down`](crate::transform::pyr_down) produces.
    NotDyadic {
        /// Index of the first level that does not halve its predecessor.
        index: usize,
        /// The dimensions of the preceding level.
        parent: Size,
        /// The dimensions of the offending level.
        child: Size,
    },

    /// The target of [`pyr_up`](crate::transform::pyr_up) is not a size
    /// whose `pyr_down` result is the source image's size. For a `w`×`h`
    /// source the valid targets are `2·w − 1` or `2·w` wide and `2·h − 1`
    /// or `2·h` high.
    InvalidPyrUpTarget {
        /// The dimensions of the source image being upsampled.
        source: Size,
        /// The rejected target dimensions.
        target: Size,
    },
}

impl From<PyramidError> for Error {
    fn from(e: PyramidError) -> Self {
        match e {
            PyramidError::Empty => Error::EmptyPyramid,
            PyramidError::LevelOrder {
                index,
                previous,
                current,
            } => Error::PyramidLevelOrder {
                index,
                previous,
                current,
            },
            PyramidError::NotDyadic {
                index,
                parent,
                child,
            } => Error::NotDyadic {
                index,
                parent,
                child,
            },
            PyramidError::InvalidPyrUpTarget { source, target } => {
                Error::InvalidPyrUpTarget { source, target }
            }
        }
    }
}

impl core::fmt::Display for PyramidError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // One wording per failure: that of the crate-wide error.
        Error::from(*self).fmt(f)
    }
}

impl std::error::Error for PyramidError {}

// ─── PyramidLevel ────────────────────────────────────────────────────────────

/// Base trait for all pyramid level types.
///
/// Every level is a [`RasterImage`] and can additionally hand out the owned
/// image behind it. That supertrait is the whole reason a pyramid level can
/// be passed to code that never heard of pyramids: `level.size()`,
/// `level.pixel_at(x, y)` and `pyr_down(level)` all work directly, because
/// the level really is an image with extra facts attached.
///
/// Capability traits ([`Decimated`], [`ScaleLevel`]) extend this base with
/// additional per-level guarantees; a function that needs any pyramid binds
/// on `PyramidLevel`, a function that needs scale metadata binds on the
/// capability it actually uses.
///
/// [`Image<P>`] implements `PyramidLevel` trivially (`as_image` returns
/// `&self`), so plain images are levels with no wrapper type.
///
/// The supertrait **adds no requirement**: `as_image` already forces an
/// owned, contiguous, host-memory `Image<P>`, so every level that can exist
/// is a `RasterImage` already. It writes an existing constraint down rather
/// than imposing a new one, and in exchange there is exactly one `Pixel`
/// associated type instead of two that generic callers had to prove equal
/// by hand.
///
/// # Example
///
/// ```
/// use fovea::Size;
/// use fovea::image::{Image, ImageView, PyramidLevel};
/// use fovea::pixel::Mono8;
///
/// let img: Image<Mono8> = Image::zero(8, 6);
/// // An `Image` is its own pyramid level, and answers as an image.
/// assert_eq!(img.size(), Size::new(8, 6));
/// assert_eq!(img.as_image().size(), Size::new(8, 6));
/// ```
pub trait PyramidLevel: RasterImage {
    /// Returns this level as an image reference.
    ///
    /// Use this where the owned `Image<P>` itself is needed. For the
    /// level's size and pixels, the [`ImageView`] methods inherited through
    /// [`RasterImage`] answer directly.
    fn as_image(&self) -> &Image<Self::Pixel, Self::Space>;
}

impl<P: Copy, S: PixelSpace> PyramidLevel for Image<P, S> {
    #[inline]
    fn as_image(&self) -> &Image<P, S> {
        self
    }
}

// ─── Pyramid ────────────────────────────────────────────────────────────────

/// A multi-resolution image pyramid: a chain of levels from finest to
/// coarsest, where **index 0 is the finest (largest) level**.
///
/// `Pyramid` is a trait, not a container: [`LevelChain<L>`] is the ordinary
/// `Vec`-backed implementation, [`Dyadic<C>`] wraps any implementor and adds
/// the halving guarantee, and a backend that pages levels in from disk or
/// decides lazily which levels exist implements the same two methods without
/// inheriting either representation. It is the same split as [`ImageView`]
/// and [`Image<P>`] one level down.
///
/// Implementors owe [`depth`](Self::depth) and [`get`](Self::get); the four
/// accessors below are provided in terms of them and may be overridden where
/// a container has a faster path.
///
/// # Contract
///
/// Implementors must uphold all of the following. These are logical
/// requirements, not memory-safety ones: breaking them makes the provided
/// methods panic or return misleading values, and the panic messages name
/// the clause that was broken.
///
/// 1. **Non-empty.** `depth() >= 1`. A pyramid always has at least its base
///    level, which is what makes [`finest`](Self::finest) and
///    [`coarsest`](Self::coarsest) total.
/// 2. **Agreement.** `get(index).is_some()` if and only if `index < depth()`.
/// 3. **Order.** Index `0` is the finest level, and neither dimension grows
///    as the index increases. Equal sizes are legal and deliberate: scale
///    stacks and sub-band decompositions need them.
/// 4. **Stability.** Repeated `get` calls with the same index observe the
///    same level. A container that computes levels on demand must cache
///    them; the signature already forces this, since a reference cannot
///    outlive a temporary.
///
/// The constructors this crate provides ([`LevelChain::try_from_levels`],
/// [`Dyadic::try_new`]) uphold every clause, so the panics are the backstop
/// for a violated invariant, not an expected path.
///
/// Note that `iter` returns `impl Iterator`, so `Pyramid` is deliberately
/// **not** object-safe: there is no `dyn Pyramid`.
///
/// # Example
///
/// ```
/// use fovea::Size;
/// use fovea::image::{Image, ImageView, Pyramid};
/// use fovea::pixel::MonoF32;
/// use fovea::transform::{Gaussian, PyramidMethod};
///
/// let img = Image::fill(16, 16, MonoF32::new(0.5));
/// let pyramid = Gaussian.build(&img, 3);
///
/// assert_eq!(pyramid.depth(), 3);
/// assert_eq!(pyramid.finest().size(), Size::new(16, 16));
/// assert_eq!(pyramid.coarsest().size(), Size::new(4, 4));
/// ```
pub trait Pyramid {
    /// The level type this pyramid hands out.
    type Level: PyramidLevel;

    /// Returns the number of levels in the pyramid.
    ///
    /// At least 1, per contract clause 1.
    fn depth(&self) -> usize;

    /// Returns a reference to the level at the given index, or `None` if
    /// the index is out of bounds.
    ///
    /// `Some` exactly for `index < depth()`, per contract clause 2.
    fn get(&self, index: usize) -> Option<&Self::Level>;

    /// Returns a reference to the level at the given index.
    ///
    /// # Panics
    ///
    /// Panics if `index >= self.depth()` (programmer bug). Use
    /// [`get`](Self::get) for a non-panicking lookup. A panic for an index
    /// below `depth` means the implementor broke contract clause 2.
    fn level(&self, index: usize) -> &Self::Level {
        let depth = self.depth();
        self.get(index).unwrap_or_else(|| {
            panic!("no pyramid level {index} at depth {depth} (contract clause 2: agreement)")
        })
    }

    /// Returns a reference to the finest (largest) level.
    ///
    /// # Panics
    ///
    /// Panics if the pyramid is empty, which contract clause 1 forbids.
    fn finest(&self) -> &Self::Level {
        self.get(0)
            .expect("pyramid is empty (contract clause 1: non-empty)")
    }

    /// Returns a reference to the coarsest (smallest) level.
    ///
    /// # Panics
    ///
    /// Panics if the pyramid is empty, which contract clause 1 forbids.
    fn coarsest(&self) -> &Self::Level {
        let last = self
            .depth()
            .checked_sub(1)
            .expect("pyramid is empty (contract clause 1: non-empty)");
        self.get(last)
            .expect("coarsest index is below depth (contract clause 2: agreement)")
    }

    /// Returns an iterator over levels from finest to coarsest.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::image::{Image, ImageView, Pyramid};
    /// use fovea::pixel::MonoF32;
    /// use fovea::transform::{Gaussian, PyramidMethod};
    ///
    /// let img = Image::fill(8, 8, MonoF32::new(1.0));
    /// let pyramid = Gaussian.build(&img, 3);
    ///
    /// let widths: Vec<usize> = pyramid.iter().map(|l| l.size().width).collect();
    /// assert_eq!(widths, [8, 4, 2]);
    /// ```
    fn iter(&self) -> impl Iterator<Item = &Self::Level> {
        (0..self.depth()).map(move |index| self.level(index))
    }
}

// ─── LevelChain ─────────────────────────────────────────────────────────────

/// The ordinary pyramid container: a `Vec` of levels, finest first.
///
/// `LevelChain<L>` is generic over the level type, not the construction
/// method, so a Gaussian-built chain and a custom-built chain with the same
/// level type are interchangeable downstream. It is the [`Pyramid`]
/// implementation that owns its levels contiguously; the accessors come from
/// that trait, so callers import it.
///
/// A `LevelChain` is **never empty** and never grows from one level to the
/// next: its only constructor validates both, which is what makes contract
/// clauses 1 and 3 hold for it by construction.
#[derive(Clone, Debug)]
pub struct LevelChain<L: PyramidLevel> {
    levels: Vec<L>,
}

impl<L: PyramidLevel> LevelChain<L> {
    /// Creates a level chain from pre-built levels, finest (index 0) to
    /// coarsest.
    ///
    /// This is the constructor custom
    /// [`PyramidMethod`](crate::transform::PyramidMethod) implementations
    /// use to assemble their result.
    ///
    /// The levels are validated, never reordered: they must already be
    /// sorted finest to coarsest, meaning each level's width and height are
    /// less than or equal to its predecessor's. Equal sizes are allowed —
    /// same-size levels occur in scale stacks and sub-band decompositions —
    /// so an automatic sort would be ambiguous; a wrong order is reported
    /// as an error instead. What the ordering *means* (which decomposition
    /// produced the levels) remains the builder's responsibility.
    ///
    /// The chain is deliberately **not** checked for halving: that is a
    /// stricter relation, and the type that carries it is [`Dyadic`].
    ///
    /// # Errors
    ///
    /// - [`PyramidError::Empty`] if `levels` is empty — a pyramid always
    ///   contains at least one level.
    /// - [`PyramidError::LevelOrder`] if a level is larger than its
    ///   predecessor along either axis; the error names the first
    ///   offending index and both sizes.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::image::{Image, LevelChain, Pyramid};
    /// use fovea::pixel::Mono8;
    ///
    /// let levels = vec![Image::<Mono8>::zero(8, 8), Image::<Mono8>::zero(4, 4)];
    /// let pyramid = LevelChain::try_from_levels(levels)?;
    /// assert_eq!(pyramid.depth(), 2);
    /// # Ok::<(), fovea::Error>(())
    /// ```
    pub fn try_from_levels(levels: Vec<L>) -> Result<Self, PyramidError> {
        if levels.is_empty() {
            return Err(PyramidError::Empty);
        }
        for (index, pair) in levels.windows(2).enumerate() {
            let previous = pair[0].as_image().size();
            let current = pair[1].as_image().size();
            if current.width > previous.width || current.height > previous.height {
                return Err(PyramidError::LevelOrder {
                    index: index + 1,
                    previous,
                    current,
                });
            }
        }
        Ok(Self { levels })
    }

    /// Hands out the levels and consumes the chain.
    ///
    /// O(1): the `Vec` moves out, no pixels are copied. This is the named
    /// exit for taking a level out and keeping it, in the register of
    /// [`ScaledImage::into_image`]. Its concrete use is moving levels into
    /// another structure without a `clone` of every pixel; the accessors on
    /// [`Pyramid`] all yield references, which is right for reading and
    /// wrong for taking.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::image::{Image, LevelChain};
    /// use fovea::pixel::Mono8;
    ///
    /// let chain = LevelChain::try_from_levels(vec![
    ///     Image::<Mono8>::zero(8, 8),
    ///     Image::<Mono8>::zero(4, 4),
    /// ])?;
    ///
    /// let levels: Vec<Image<Mono8>> = chain.into_levels();
    /// assert_eq!(levels.len(), 2);
    /// # Ok::<(), fovea::Error>(())
    /// ```
    pub fn into_levels(self) -> Vec<L> {
        self.levels
    }
}

impl<L: PyramidLevel> IntoIterator for LevelChain<L> {
    type Item = L;
    type IntoIter = std::vec::IntoIter<L>;

    /// Consumes the chain, yielding owned levels from finest to coarsest.
    ///
    /// The `for level in chain` a Rust reader reaches for.
    /// [`Pyramid::iter`] is the borrowing counterpart and stays the right
    /// call for reading.
    fn into_iter(self) -> Self::IntoIter {
        self.levels.into_iter()
    }
}

impl<L: PyramidLevel> Pyramid for LevelChain<L> {
    type Level = L;

    fn depth(&self) -> usize {
        self.levels.len()
    }

    fn get(&self, index: usize) -> Option<&L> {
        self.levels.get(index)
    }

    // Overridden: the levels are contiguous, so the slice iterator beats
    // indexing through `get` once per level.
    fn iter(&self) -> impl Iterator<Item = &L> {
        self.levels.iter()
    }
}

// ─── Dyadic ─────────────────────────────────────────────────────────────────

/// A pyramid whose neighbouring levels halve: every level's size is its
/// predecessor's ceiling-halved size, the relation
/// [`pyr_down`](crate::transform::pyr_down) produces.
///
/// `Dyadic<C>` is an adapter over any [`Pyramid`], not a container of its
/// own, so a memory-mapped or lazily paged container gains the guarantee by
/// being wrapped rather than by being reimplemented. It is itself a
/// [`Pyramid`], one with an extra guarantee, so it passes everywhere a
/// `C: Pyramid` bound does.
///
/// That guarantee is what makes [`expand`](Self::expand) total: the parent's
/// size is already in the container, so the lift back up cannot be handed a
/// size this level is not the reduction of. There is no way to hold a `Dyadic`
/// without the relation having been established, because
/// [`try_new`](Self::try_new) is the only public constructor and it checks.
///
/// "Dyadic" is the standard term for the factor of two (dyadic pyramid,
/// dyadic wavelet transform); it names the relation between levels rather
/// than an operation performed on them, which is why an upsampled level
/// chain can still be dyadic.
///
/// # Example
///
/// ```
/// use fovea::image::{Dyadic, Image, ImageView, LevelChain, Pyramid};
/// use fovea::pixel::MonoF32;
///
/// let levels = vec![
///     Image::fill(9, 7, MonoF32::new(0.25)),
///     Image::fill(5, 4, MonoF32::new(0.25)),
/// ];
/// let pyramid = Dyadic::try_new(LevelChain::try_from_levels(levels)?)?;
///
/// // The odd parent size is recovered without the caller naming it.
/// let raised: Image<MonoF32> = pyramid.expand(1).expect("level 1 has a parent");
/// assert_eq!(raised.size(), pyramid.level(0).size());
/// # Ok::<(), fovea::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Dyadic<C: Pyramid>(C);

impl<C: Pyramid> Dyadic<C> {
    /// Wraps a pyramid of unknown provenance, checking the halving relation.
    ///
    /// Every neighbouring pair must satisfy `child = ceil(parent / 2)` along
    /// both axes. That is the relation `pyr_down` produces, under which an
    /// odd and an even parent dimension map onto the same child. A
    /// single-level pyramid has no pair to violate and is always dyadic.
    ///
    /// # Errors
    ///
    /// [`PyramidError::NotDyadic`] if two neighbours do not halve; the error names
    /// the first offending index and both sizes.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::image::{Dyadic, Image, LevelChain};
    /// use fovea::pixel::Mono8;
    ///
    /// // Non-growing, so the chain is legal, but 30 is not half of 100.
    /// let levels = vec![Image::<Mono8>::zero(100, 68), Image::<Mono8>::zero(30, 34)];
    /// let chain = LevelChain::try_from_levels(levels)?;
    /// assert!(Dyadic::try_new(chain).is_err());
    /// # Ok::<(), fovea::Error>(())
    /// ```
    pub fn try_new(inner: C) -> Result<Self, PyramidError> {
        for index in 1..inner.depth() {
            let parent = inner.level(index - 1).as_image().size();
            let child = inner.level(index).as_image().size();
            if child.width != halved(parent.width) || child.height != halved(parent.height) {
                return Err(PyramidError::NotDyadic {
                    index,
                    parent,
                    child,
                });
            }
        }
        Ok(Self(inner))
    }

    /// Wraps a pyramid whose halving the caller has already established.
    ///
    /// Crate-internal on purpose. An unchecked constructor is warranted only
    /// where the caller has already established the invariant: the builders
    /// that compose `pyr_down` produce the halving relation by construction,
    /// so re-deriving it from the sizes afterwards would check the arithmetic
    /// of the very function that produced them. Callers outside the crate
    /// have no such proof and go through [`try_new`](Self::try_new).
    pub(crate) fn new_unchecked(inner: C) -> Self {
        Self(inner)
    }

    /// Returns the wrapped pyramid, dropping the halving guarantee.
    pub fn into_inner(self) -> C {
        self.0
    }
}

impl<C: Pyramid> Pyramid for Dyadic<C> {
    type Level = C::Level;

    fn depth(&self) -> usize {
        self.0.depth()
    }

    fn get(&self, index: usize) -> Option<&C::Level> {
        self.0.get(index)
    }

    fn iter(&self) -> impl Iterator<Item = &C::Level> {
        self.0.iter()
    }
}

impl<C: Pyramid + IntoIterator> IntoIterator for Dyadic<C> {
    type Item = C::Item;
    type IntoIter = C::IntoIter;

    /// Consumes the adapter and the container inside it, yielding whatever
    /// the container yields.
    ///
    /// Conditional on the wrapped container having an `IntoIterator`, which
    /// is why it is not on the [`Pyramid`] trait: a memory-mapped or paging
    /// container would have to materialise a `Vec` for a consumer that may
    /// never ask. Without this impl `for level in chain` would compile and
    /// `for level in pyramid` would not, while a `Dyadic` passes as a
    /// pyramid everywhere else.
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

/// The dyadic relation between neighbouring level sizes.
///
/// `pyr_down` maps a dimension onto `ceil(dim / 2)`, so an odd and an even
/// parent dimension land on the same child. That is why the way back up
/// needs a target, and why a container that already holds one does not.
fn halved(dim: usize) -> usize {
    dim / 2 + dim % 2
}

/// A dyadic pyramid of levels that know their sampling grid.
///
/// What [`Gaussian`](crate::transform::Gaussian) builds. The name states a
/// capability rather than a construction method, which is why it is also
/// the right name for an imported GPU mipmap: both know where their samples
/// sit, and neither claims a blur.
pub type PlacedPyramid<P, S = Pixels> = Dyadic<LevelChain<PlacedImage<P, S>>>;

/// A dyadic pyramid of levels that know their sampling grid **and** their
/// absolute σ.
///
/// What [`ScaledGaussian`](crate::transform::ScaledGaussian) builds, reached
/// through
/// [`Gaussian::assuming_input_sigma`](crate::transform::Gaussian::assuming_input_sigma).
/// The extra capability is [`ScaleLevel`], so a function that binds it
/// accepts this and not [`PlacedPyramid`].
pub type ScaledPyramid<P, S = Pixels> = Dyadic<LevelChain<ScaledImage<P, S>>>;

// ─── Scale capability traits ────────────────────────────────────────────────

/// A level sampled on a different grid than the base (finest) image.
///
/// Resolution and scale are orthogonal axes, so this trait carries only the
/// **sampling geometry**: how far apart this level's samples sit in the base
/// image, and where its grid origin lies. Together they form the affine
/// level↔base coordinate map — [`to_base`](Self::to_base) out of the level,
/// [`to_local`](Self::to_local) back into it — the single place the
/// conversion is defined, so callers never hand-roll `x * 2^level` lifting
/// (which silently drops the grid-alignment offset).
///
/// All coordinates use the **pixel-center convention**: coordinate
/// `(0.0, 0.0)` is the *center* of pixel `(0, 0)`.
///
/// A chain of plain [`Image<P>`] levels implements neither this trait nor
/// [`ScaleLevel`]. That is a statement about what is **known**, not about
/// what is cheap: nobody told such a level where its samples sit, so it
/// must not answer as though they had. Level types that were told opt in,
/// [`PlacedImage`] for the sampling grid and [`ScaledImage`] for the grid
/// and the absolute σ.
///
/// # Example
///
/// ```
/// use fovea::{Pixels, Point};
/// use fovea::image::{Decimated, Image, OriginOffset, PlacedImage};
/// use fovea::pixel::MonoF32;
/// use fovea::pixel_distance;
///
/// // Level 1 of a 2× pyramid built by even-sample decimation:
/// // adjacent samples are 2 base pixels apart, grid origin unshifted.
/// // `PlacedImage` is the level that carries exactly this and no σ.
/// let level = PlacedImage::new(
///     Image::<MonoF32>::zero(4, 4),
///     pixel_distance!(2.0),
///     OriginOffset::ZERO,
/// );
///
/// let base = level.to_base(Point::new(1.5, 3.0));
/// assert_eq!(base, Point::new(3.0, 6.0));
/// ```
pub trait Decimated: PyramidLevel {
    /// Distance between two adjacent samples of this level, measured in
    /// base-image pixels. `2.0` for octave 1 of a 2× pyramid, `0.5` for an
    /// upsampled octave −1.
    ///
    /// Returned as the invariant-carrying [`PixelDistance`], so the value
    /// can flow into further constructors without re-validation; use
    /// [`PixelDistance::get`] for arithmetic.
    fn pixel_distance(&self) -> PixelDistance;

    /// Position of this level's pixel-(0,0) center in base-image
    /// coordinates. `(0.0, 0.0)` for even-sample decimation (the
    /// [`pyr_down`](crate::transform::pyr_down) convention: coarse pixel
    /// `k` samples fine pixel `2k`); `(0.5, 0.5)` for an area-averaging 2×
    /// reduction, whose coarse pixel centers sit between fine ones.
    fn origin_offset(&self) -> Point<Self::Space>;

    /// Lifts a level-local sub-pixel point into the base-image frame:
    /// `base = origin_offset + pixel_distance · local`.
    ///
    /// This is the mapping a detector uses to report keypoints found on
    /// this level in base-image coordinates. Both points are in the level's
    /// space: a level and its base lie in one space, and telling a level's
    /// positions from the base's is this mapping's job, not a type's.
    fn to_base(&self, local: Point<Self::Space>) -> Point<Self::Space> {
        let d = self.pixel_distance().get();
        let o = self.origin_offset();
        Point::new(o.x + d * local.x, o.y + d * local.y)
    }

    /// Projects a base-image point back into this level's local
    /// coordinates: `local = (base − origin_offset) / pixel_distance`.
    ///
    /// The exact inverse of [`to_base`](Self::to_base), and the other half
    /// of the same affine map. Detection lifts *out* of a level; anything
    /// that samples *into* one — a descriptor reading a patch around a
    /// keypoint whose position is in base-image coordinates — comes back
    /// through here, so neither direction is re-derived at a call site.
    ///
    /// The division is total: [`PixelDistance`] cannot be zero.
    ///
    /// # Example
    ///
    /// ```
    /// use fovea::{Pixels, Point};
    /// use fovea::image::{Decimated, Image, OriginOffset, PlacedImage};
    /// use fovea::pixel::MonoF32;
    /// use fovea::pixel_distance;
    ///
    /// // A deliberately shifted origin: the round trip has to survive one.
    /// let level = PlacedImage::new(
    ///     Image::<MonoF32>::zero(4, 4),
    ///     pixel_distance!(2.0),
    ///     OriginOffset::new(0.5, 0.5).unwrap(),
    /// );
    ///
    /// let local = Point::new(1.5, 3.0);
    /// assert_eq!(level.to_local(level.to_base(local)), local);
    /// ```
    fn to_local(&self, base: Point<Self::Space>) -> Point<Self::Space> {
        let d = self.pixel_distance().get();
        let o = self.origin_offset();
        Point::new((base.x - o.x) / d, (base.y - o.y) / d)
    }
}

/// A level produced by Gaussian smoothing at a known absolute scale.
///
/// This is deliberately separate from [`Decimated`]: resolution and scale
/// coincide in a textbook Gaussian pyramid but are genuinely orthogonal — a
/// band-pass residual has no meaningful σ, and a constant-resolution scale
/// stack varies σ without decimating. Each trait adds exactly one
/// guarantee.
///
/// # Example
///
/// ```
/// use fovea::{Pixels, Point};
/// use fovea::image::{Image, OriginOffset, ScaleLevel, ScaledImage};
/// use fovea::pixel::MonoF32;
/// use fovea::{pixel_distance, sigma};
///
/// let level = ScaledImage::new(
///     Image::<MonoF32>::zero(8, 8),
///     pixel_distance!(1.0),
///     OriginOffset::ZERO,
///     sigma!(1.6),
/// );
/// assert_eq!(level.sigma().get(), 1.6);
/// ```
pub trait ScaleLevel: PyramidLevel {
    /// Absolute Gaussian σ, expressed in *base-image* pixels.
    ///
    /// Returned as the invariant-carrying [`Sigma`], so the value can flow
    /// into further constructors (or a
    /// [`gaussian_blur`](crate::transform::gaussian_blur)) without
    /// re-validation; use [`Sigma::get`] for arithmetic.
    fn sigma(&self) -> Sigma;
}

// ─── ScaledImage ────────────────────────────────────────────────────────────

/// An image level that carries its scale metadata: sampling geometry
/// ([`Decimated`]) and absolute Gaussian σ ([`ScaleLevel`]).
///
/// This is the thin wrapper for callers who need scale-aware pyramid
/// levels — for example to lift feature positions detected on a coarse
/// level back into base-image coordinates. The rung below it is
/// [`PlacedImage`], which knows its grid and claims no σ; below that a
/// plain [`Image<P>`], which claims neither.
///
/// What separates the three is what has been **established** about the
/// level, not what it costs to carry. A few scalars against a level holding
/// megabytes of pixels is not a trade-off worth making, and a stored σ is
/// cheaper to read than a guessed one is to derive. The reason a level
/// without a σ exists is that it must not claim one it does not have.
///
/// The metadata is supplied explicitly at construction: whoever builds the
/// level states its sampling convention instead of leaving it implicit in
/// the resize kernel.
///
/// # Example
///
/// ```
/// use fovea::{Pixels, Point};
/// use fovea::image::{Decimated, Image, ImageView, OriginOffset, ScaleLevel, ScaledImage};
/// use fovea::pixel::MonoF32;
/// use fovea::{pixel_distance, sigma};
/// use fovea::transform::pyr_down;
///
/// let base = Image::fill(16, 16, MonoF32::new(1.0));
/// let coarse: Image<MonoF32> = pyr_down(&base);
///
/// // This constructor is the path for a level that arrived from elsewhere,
/// // where all four values genuinely are input: the grid follows from
/// // `pyr_down`, and the σ is the caller's to state, because only the caller
/// // knows how sharp the base image was. A pyramid built by
/// // [`Gaussian`](crate::transform::Gaussian) answers for its own geometry
/// // and needs none of this.
/// let level = ScaledImage::new(
///     coarse,
///     pixel_distance!(2.0),
///     OriginOffset::ZERO,
///     sigma!(1.0),
/// );
///
/// assert_eq!(level.size().width, 8);
/// assert_eq!(level.pixel_distance().get(), 2.0);
/// assert_eq!(level.sigma().get(), 1.0);
/// assert_eq!(
///     level.to_base(Point::new(3.0, 4.0)),
///     Point::new(6.0, 8.0),
/// );
/// ```
pub struct ScaledImage<P: Copy, S = Pixels> {
    image: Image<P, S>,
    pixel_distance: PixelDistance,
    origin_offset: OriginOffset<S>,
    sigma: Sigma,
}

// Written by hand rather than derived: a derive would require `S: Clone`
// and `S: Debug` of a marker that is never instantiated.
impl<P: Copy, S> Clone for ScaledImage<P, S> {
    fn clone(&self) -> Self {
        Self {
            image: self.image.clone(),
            pixel_distance: self.pixel_distance,
            origin_offset: self.origin_offset,
            sigma: self.sigma,
        }
    }
}

impl<P: Copy, S> core::fmt::Debug for ScaledImage<P, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ScaledImage")
            .field("image", &self.image)
            .field("pixel_distance", &self.pixel_distance)
            .field("origin_offset", &self.origin_offset)
            .field("sigma", &self.sigma)
            .finish()
    }
}

/// A level's pixel-(0,0) center in base-image coordinates: **finite** along
/// both axes.
///
/// The invariant carrier for a level's origin, [`PlacedImage`]'s and
/// [`ScaledImage`]'s alike, in the same family
/// as [`PixelDistance`] and [`Sigma`](crate::Sigma): a NaN or infinite
/// origin would poison every [`Decimated::to_base`] lift while the
/// constructor's totality claim promised nothing can fail, so the claim is
/// carried by the type instead. Negative offsets are valid — a level padded
/// past its base's origin sits at one.
///
/// [`ZERO`](Self::ZERO) is the unshifted origin, which is what `pyr_down`
/// levels have and most call sites want.
///
/// # Example
///
/// ```
/// use fovea::Pixels;
/// use fovea::image::OriginOffset;
///
/// const UNSHIFTED: OriginOffset = OriginOffset::ZERO;
/// assert_eq!(UNSHIFTED.get().x, 0.0);
///
/// // Literals: checked at compile time in a const context.
/// const HALF: OriginOffset = OriginOffset::new(0.5, 0.5).unwrap();
/// assert_eq!(HALF.get().y, 0.5);
///
/// assert!(OriginOffset::<Pixels>::new(f64::NAN, 0.0).is_none());
/// assert!(OriginOffset::<Pixels>::try_new(f64::INFINITY, 0.0).is_err());
/// ```
pub struct OriginOffset<S = Pixels>(Point<S>);

// Written by hand rather than derived: a derive would require `S: Clone`,
// `S: Debug` and `S: PartialEq` of a marker that is never instantiated.
impl<S> Clone for OriginOffset<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for OriginOffset<S> {}

impl<S> PartialEq for OriginOffset<S> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<S> core::fmt::Debug for OriginOffset<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("OriginOffset").field(&self.0).finish()
    }
}

impl<S: PixelSpace> OriginOffset<S> {
    /// The unshifted origin: this level's pixel (0, 0) sits exactly on the
    /// base image's.
    pub const ZERO: Self = Self(Point::new(0.0, 0.0));

    /// Creates an origin offset, returning `None` if either component is
    /// NaN or infinite.
    ///
    /// `const`, so binding the result to a `const` item checks literals at
    /// compile time. For computed values use [`try_new`](Self::try_new).
    #[must_use]
    pub const fn new(x: f64, y: f64) -> Option<Self> {
        if x.is_finite() && y.is_finite() {
            Some(Self(Point::new(x, y)))
        } else {
            None
        }
    }

    /// Creates an origin offset from computed values, validating them.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterError`](crate::error::ParameterError) if either component is NaN or
    /// infinite.
    pub fn try_new(x: f64, y: f64) -> Result<Self, ParameterError> {
        Self::new(x, y).ok_or_else(|| {
            ParameterError::new("origin offset", Requirement::Finite, Value::F64Pair(x, y))
        })
    }

    /// Returns the offset as a coordinate in base-image units.
    #[inline]
    #[must_use]
    pub const fn get(self) -> Point<S> {
        self.0
    }
}

impl<P: Copy, S: PixelSpace> ScaledImage<P, S> {
    /// Wraps an image with its scale metadata.
    ///
    /// - `pixel_distance` — distance between adjacent samples of this
    ///   level, in base-image pixels (see [`Decimated::pixel_distance`]).
    /// - `origin_offset` — position of this level's pixel-(0,0) center in
    ///   base-image coordinates (see [`Decimated::origin_offset`]).
    /// - `sigma` — absolute Gaussian σ in base-image pixels (see
    ///   [`ScaleLevel::sigma`]).
    ///
    /// This constructor is **total**: every parameter invariant lives in
    /// its type — [`PixelDistance`], [`OriginOffset`] and [`Sigma`] — and
    /// was checked when those values were constructed, literals via their
    /// const `new`, computed values via their `try_new`. Nothing can fail
    /// here.
    pub fn new(
        image: Image<P, S>,
        pixel_distance: PixelDistance,
        origin_offset: OriginOffset<S>,
        sigma: Sigma,
    ) -> Self {
        Self {
            image,
            pixel_distance,
            origin_offset,
            sigma,
        }
    }
    /// Returns the wrapped image.
    pub fn image(&self) -> &Image<P, S> {
        &self.image
    }

    /// Unwraps the level, discarding the scale metadata.
    pub fn into_image(self) -> Image<P, S> {
        self.image
    }
}

impl<P: Copy, S: PixelSpace> ImageView for ScaledImage<P, S> {
    type Pixel = P;
    type Space = S;

    #[inline]
    fn size(&self) -> Size {
        self.image.size()
    }

    #[inline]
    fn pixel_at(&self, x: usize, y: usize) -> P {
        self.image.pixel_at(x, y)
    }
}

impl<P: Copy, S: PixelSpace> RasterImage for ScaledImage<P, S> {
    #[inline]
    fn row(&self, y: usize) -> &[P] {
        self.image.row(y)
    }
}

impl<P: Copy, S: PixelSpace> PyramidLevel for ScaledImage<P, S> {
    #[inline]
    fn as_image(&self) -> &Image<P, S> {
        &self.image
    }
}

impl<P: Copy, S: PixelSpace> Decimated for ScaledImage<P, S> {
    #[inline]
    fn pixel_distance(&self) -> PixelDistance {
        self.pixel_distance
    }

    #[inline]
    fn origin_offset(&self) -> Point<S> {
        self.origin_offset.get()
    }
}

impl<P: Copy, S: PixelSpace> ScaleLevel for ScaledImage<P, S> {
    #[inline]
    fn sigma(&self) -> Sigma {
        self.sigma
    }
}

// ─── PlacedImage ────────────────────────────────────────────────────────────

/// An image level that knows **where it sits** but not how blurred it is:
/// sampling geometry ([`Decimated`]) without an absolute σ.
///
/// This is the level for the case the library could not express before: a
/// grid that is known and a blur that is not. An imported GPU mipmap is
/// exactly that, and so is the output of [`Gaussian`](crate::transform::Gaussian),
/// which halves on a known grid but is told nothing about how sharp its
/// input was. Both used to force an invented `sigma!(1.0)`.
///
/// It pairs with [`ScaledImage<P>`] as a strict extension. `PlacedImage`
/// knows where it sits; `ScaledImage` knows where it sits *and* how blurred
/// it is, and its constructor is this one plus a σ:
///
/// | Caller knows | level type |
/// |---|---|
/// | pixels only | [`Image<P>`] |
/// | pixels + grid | `PlacedImage<P>` |
/// | pixels + grid + blur | [`ScaledImage<P>`] |
///
/// Deliberately **not** [`ScaleLevel`], and deliberately not an
/// `Option<Sigma>` on one shared type. A function that binds
/// `L: ScaleLevel` is then *unreachable* from a pyramid nobody named an
/// assumption for: asking for a σ that was never established is a compile
/// error rather than a plausible `None` one `unwrap_or` away from the very
/// failure this distinction exists to remove.
///
/// # Example
///
/// ```
/// use fovea::{Pixels, Point};
/// use fovea::image::{Decimated, Image, ImageView, OriginOffset, PlacedImage};
/// use fovea::pixel::MonoF32;
/// use fovea::pixel_distance;
/// use fovea::transform::pyr_down;
///
/// let base = Image::fill(16, 16, MonoF32::new(1.0));
/// let coarse: Image<MonoF32> = pyr_down(&base);
///
/// // pyr_down keeps even samples: distance 2, origin unshifted.
/// let level = PlacedImage::new(coarse, pixel_distance!(2.0), OriginOffset::ZERO);
///
/// assert_eq!(level.size().width, 8);
/// assert_eq!(level.pixel_distance().get(), 2.0);
/// assert_eq!(
///     level.to_base(Point::new(3.0, 4.0)),
///     Point::new(6.0, 8.0),
/// );
/// ```
pub struct PlacedImage<P: Copy, S = Pixels> {
    image: Image<P, S>,
    pixel_distance: PixelDistance,
    origin_offset: OriginOffset<S>,
}

// Written by hand rather than derived: a derive would require `S: Clone`
// and `S: Debug` of a marker that is never instantiated.
impl<P: Copy, S> Clone for PlacedImage<P, S> {
    fn clone(&self) -> Self {
        Self {
            image: self.image.clone(),
            pixel_distance: self.pixel_distance,
            origin_offset: self.origin_offset,
        }
    }
}

impl<P: Copy, S> core::fmt::Debug for PlacedImage<P, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PlacedImage")
            .field("image", &self.image)
            .field("pixel_distance", &self.pixel_distance)
            .field("origin_offset", &self.origin_offset)
            .finish()
    }
}

impl<P: Copy, S: PixelSpace> PlacedImage<P, S> {
    /// Wraps an image with its sampling geometry.
    ///
    /// - `pixel_distance`: distance between adjacent samples of this level,
    ///   in base-image pixels (see [`Decimated::pixel_distance`]).
    /// - `origin_offset`: position of this level's pixel-(0,0) center in
    ///   base-image coordinates (see [`Decimated::origin_offset`]).
    ///
    /// This constructor is **total**, for the same reason
    /// [`ScaledImage::new`] is: every parameter invariant lives in its type
    /// and was checked when that value was constructed. Nothing can fail
    /// here.
    pub fn new(
        image: Image<P, S>,
        pixel_distance: PixelDistance,
        origin_offset: OriginOffset<S>,
    ) -> Self {
        Self {
            image,
            pixel_distance,
            origin_offset,
        }
    }

    /// Returns the wrapped image.
    pub fn image(&self) -> &Image<P, S> {
        &self.image
    }

    /// Unwraps the level, discarding the sampling geometry.
    pub fn into_image(self) -> Image<P, S> {
        self.image
    }

    /// Adds an absolute σ, turning this level into a [`ScaledImage`].
    ///
    /// The geometry carries over unchanged; only the claim about blur is
    /// new, which is why it has to be supplied here rather than derived.
    pub fn with_sigma(self, sigma: Sigma) -> ScaledImage<P, S> {
        ScaledImage::new(self.image, self.pixel_distance, self.origin_offset, sigma)
    }
}

impl<P: Copy, S: PixelSpace> ImageView for PlacedImage<P, S> {
    type Pixel = P;
    type Space = S;

    #[inline]
    fn size(&self) -> Size {
        self.image.size()
    }

    #[inline]
    fn pixel_at(&self, x: usize, y: usize) -> P {
        self.image.pixel_at(x, y)
    }
}

impl<P: Copy, S: PixelSpace> RasterImage for PlacedImage<P, S> {
    #[inline]
    fn row(&self, y: usize) -> &[P] {
        self.image.row(y)
    }
}

impl<P: Copy, S: PixelSpace> PyramidLevel for PlacedImage<P, S> {
    #[inline]
    fn as_image(&self) -> &Image<P, S> {
        &self.image
    }
}

impl<P: Copy, S: PixelSpace> Decimated for PlacedImage<P, S> {
    #[inline]
    fn pixel_distance(&self) -> PixelDistance {
        self.pixel_distance
    }

    #[inline]
    fn origin_offset(&self) -> Point<S> {
        self.origin_offset.get()
    }
}

// ─── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::{Mono8, MonoF32};
    use crate::{pixel_distance, sigma};

    fn two_level_pyramid() -> LevelChain<Image<Mono8>> {
        LevelChain::try_from_levels(vec![
            Image::fill(8, 6, Mono8::new(10)),
            Image::fill(4, 3, Mono8::new(20)),
        ])
        .unwrap()
    }

    // ── PyramidLevel ────────────────────────────────────────────────────

    #[test]
    fn image_is_its_own_level() {
        let img: Image<Mono8> = Image::fill(5, 4, Mono8::new(7));
        let view: &Image<Mono8> = img.as_image();
        assert_eq!(view.size(), Size::new(5, 4));
        assert_eq!(view.pixel_at(0, 0), Mono8::new(7));
    }

    // ── Pyramid container ───────────────────────────────────────────────

    #[test]
    fn from_levels_and_depth() {
        let p = two_level_pyramid();
        assert_eq!(p.depth(), 2);
    }

    #[test]
    fn try_from_levels_empty_is_error() {
        let result = LevelChain::<Image<Mono8>>::try_from_levels(vec![]);
        assert_eq!(result.err().unwrap(), PyramidError::Empty);
    }

    #[test]
    fn try_from_levels_rejects_growing_levels() {
        // Coarsest-first is the realistic builder bug: reported, not sorted.
        let result = LevelChain::try_from_levels(vec![
            Image::fill(4, 3, Mono8::new(0)),
            Image::fill(8, 6, Mono8::new(0)),
        ]);
        assert_eq!(
            result.err().unwrap(),
            PyramidError::LevelOrder {
                index: 1,
                previous: Size::new(4, 3),
                current: Size::new(8, 6),
            }
        );
    }

    #[test]
    fn try_from_levels_rejects_single_growing_axis() {
        // Width shrinks but height grows — still not a coarser level.
        let result = LevelChain::try_from_levels(vec![
            Image::fill(8, 6, Mono8::new(0)),
            Image::fill(4, 7, Mono8::new(0)),
        ]);
        assert_eq!(
            result.err().unwrap(),
            PyramidError::LevelOrder {
                index: 1,
                previous: Size::new(8, 6),
                current: Size::new(4, 7),
            }
        );
    }

    #[test]
    fn try_from_levels_allows_equal_sizes() {
        // Same-size levels are legitimate (scale stacks, sub-bands).
        let p = LevelChain::try_from_levels(vec![
            Image::fill(8, 8, Mono8::new(1)),
            Image::fill(8, 8, Mono8::new(2)),
            Image::fill(4, 4, Mono8::new(3)),
        ])
        .unwrap();
        assert_eq!(p.depth(), 3);
    }

    #[test]
    fn level_returns_by_index() {
        let p = two_level_pyramid();
        assert_eq!(p.level(0).size(), Size::new(8, 6));
        assert_eq!(p.level(1).size(), Size::new(4, 3));
    }

    #[test]
    #[should_panic(expected = "no pyramid level 2 at depth 2")]
    fn level_out_of_bounds_panics() {
        let p = two_level_pyramid();
        let _ = p.level(2);
    }

    /// A deliberately contract-breaking implementor: it claims no levels at
    /// all, which clause 1 forbids. The provided accessors are supposed to
    /// panic, and to say which clause was broken while they do it.
    struct NoLevels;

    impl Pyramid for NoLevels {
        type Level = Image<Mono8>;

        fn depth(&self) -> usize {
            0
        }

        fn get(&self, _index: usize) -> Option<&Image<Mono8>> {
            None
        }
    }

    #[test]
    #[should_panic(expected = "contract clause 1")]
    fn finest_names_the_clause_an_empty_implementor_broke() {
        let _ = NoLevels.finest();
    }

    #[test]
    #[should_panic(expected = "contract clause 1")]
    fn coarsest_names_the_clause_an_empty_implementor_broke() {
        let _ = NoLevels.coarsest();
    }

    /// The smallest legal implementor: `depth` and `get` only, so the four
    /// provided accessors are the ones under test, including `iter`, whose
    /// `impl Iterator` return borrows `&self` and is the one shape D2e
    /// wanted compiled rather than assumed.
    struct MinimalPyramid(Vec<Image<Mono8>>);

    impl Pyramid for MinimalPyramid {
        type Level = Image<Mono8>;

        fn depth(&self) -> usize {
            self.0.len()
        }

        fn get(&self, index: usize) -> Option<&Image<Mono8>> {
            self.0.get(index)
        }
    }

    #[test]
    fn the_provided_accessors_derive_from_depth_and_get() {
        let p = MinimalPyramid(vec![
            Image::fill(8, 6, Mono8::new(10)),
            Image::fill(4, 3, Mono8::new(20)),
        ]);
        assert_eq!(p.level(1).size(), Size::new(4, 3));
        assert_eq!(p.finest().size(), Size::new(8, 6));
        assert_eq!(p.coarsest().size(), Size::new(4, 3));
        let widths: Vec<usize> = p.iter().map(|l| l.size().width).collect();
        assert_eq!(widths, [8, 4]);
    }

    #[test]
    fn get_returns_option() {
        let p = two_level_pyramid();
        assert!(p.get(0).is_some());
        assert!(p.get(1).is_some());
        assert!(p.get(2).is_none());
    }

    #[test]
    fn finest_and_coarsest() {
        let p = two_level_pyramid();
        assert_eq!(p.finest().size(), Size::new(8, 6));
        assert_eq!(p.coarsest().size(), Size::new(4, 3));
    }

    #[test]
    fn finest_equals_coarsest_for_single_level() {
        let p = LevelChain::try_from_levels(vec![Image::fill(3, 3, Mono8::new(1))]).unwrap();
        assert_eq!(p.finest().size(), p.coarsest().size());
        assert_eq!(p.depth(), 1);
    }

    #[test]
    fn iter_goes_finest_to_coarsest() {
        let p = two_level_pyramid();
        let sizes: Vec<Size> = p.iter().map(|l| l.size()).collect();
        assert_eq!(sizes, [Size::new(8, 6), Size::new(4, 3)]);
    }

    #[test]
    fn pyramid_is_clone() {
        let p = two_level_pyramid();
        let q = p.clone();
        assert_eq!(q.depth(), p.depth());
        assert_eq!(q.level(1).pixel_at(0, 0), Mono8::new(20));
    }
    #[test]
    fn the_capability_aliases_name_dyadic_chains() {
        let placed: PlacedPyramid<Mono8> = Dyadic::try_new(
            LevelChain::try_from_levels(vec![
                PlacedImage::new(
                    Image::fill(8, 6, Mono8::new(10)),
                    pixel_distance!(1.0),
                    OriginOffset::ZERO,
                ),
                PlacedImage::new(
                    Image::fill(4, 3, Mono8::new(20)),
                    pixel_distance!(2.0),
                    OriginOffset::ZERO,
                ),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(placed.depth(), 2);
        assert_eq!(placed.level(1).pixel_distance().get(), 2.0);

        let scaled: ScaledPyramid<Mono8> = Dyadic::try_new(
            LevelChain::try_from_levels(vec![ScaledImage::new(
                Image::fill(8, 6, Mono8::new(10)),
                pixel_distance!(1.0),
                OriginOffset::ZERO,
                sigma!(0.5),
            )])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(scaled.finest().sigma().get(), 0.5);
    }

    // ── Ownership ───────────────────────────────────────────────────────

    #[test]
    fn into_levels_hands_out_the_levels() {
        let levels = two_level_pyramid().into_levels();
        assert_eq!(levels.len(), 2);
        assert_eq!(levels[0].size(), Size::new(8, 6));
        assert_eq!(levels[1].pixel_at(0, 0), Mono8::new(20));
    }

    #[test]
    fn a_chain_can_be_consumed_by_a_for_loop() {
        let mut widths = Vec::new();
        for level in two_level_pyramid() {
            widths.push(level.size().width);
        }
        assert_eq!(widths, [8, 4]);
    }

    #[test]
    fn a_dyadic_pyramid_can_be_consumed_by_a_for_loop() {
        // The conditional forward: without it this loop would not compile
        // while the one above does, for a type that is a pyramid everywhere
        // else.
        let pyramid = Dyadic::try_new(two_level_pyramid()).unwrap();
        let widths: Vec<usize> = pyramid.into_iter().map(|l| l.size().width).collect();
        assert_eq!(widths, [8, 4]);
    }

    #[test]
    fn a_level_survives_the_chain_it_came_from() {
        // The point of the exit: take one level out and keep it, without
        // cloning its pixels.
        let base = two_level_pyramid()
            .into_levels()
            .into_iter()
            .next()
            .expect("a chain is never empty");
        assert_eq!(base.size(), Size::new(8, 6));
    }

    // ── Dyadic ──────────────────────────────────────────────────────────

    #[test]
    fn try_new_accepts_a_halving_chain() {
        let pyramid = Dyadic::try_new(two_level_pyramid()).unwrap();
        assert_eq!(pyramid.depth(), 2);
        assert_eq!(pyramid.level(1).size(), Size::new(4, 3));
    }

    #[test]
    fn try_new_accepts_an_odd_parent() {
        // 9 and 10 both reduce to 5: ceiling halving, not exact division.
        let chain = LevelChain::try_from_levels(vec![
            Image::fill(9, 7, Mono8::new(1)),
            Image::fill(5, 4, Mono8::new(1)),
            Image::fill(3, 2, Mono8::new(1)),
        ])
        .unwrap();
        assert!(Dyadic::try_new(chain).is_ok());
    }

    #[test]
    fn try_new_accepts_a_single_level() {
        let chain = LevelChain::try_from_levels(vec![Image::fill(7, 5, Mono8::new(1))]).unwrap();
        assert!(Dyadic::try_new(chain).is_ok());
    }

    #[test]
    fn try_new_rejects_equal_size_neighbours() {
        // A legal chain that is nevertheless not dyadic: `try_from_levels`
        // admits equal sizes on purpose.
        let chain = LevelChain::try_from_levels(vec![
            Image::fill(8, 6, Mono8::new(1)),
            Image::fill(8, 6, Mono8::new(1)),
        ])
        .unwrap();
        assert_eq!(
            Dyadic::try_new(chain).err().unwrap(),
            PyramidError::NotDyadic {
                index: 1,
                parent: Size::new(8, 6),
                child: Size::new(8, 6),
            }
        );
    }

    #[test]
    fn try_new_rejects_a_chain_that_shrinks_without_halving() {
        let chain = LevelChain::try_from_levels(vec![
            Image::fill(100, 68, Mono8::new(1)),
            Image::fill(30, 34, Mono8::new(1)),
        ])
        .unwrap();
        assert!(matches!(
            Dyadic::try_new(chain),
            Err(PyramidError::NotDyadic { index: 1, .. })
        ));
    }

    #[test]
    fn try_new_names_the_first_offending_index() {
        let chain = LevelChain::try_from_levels(vec![
            Image::fill(16, 16, Mono8::new(1)),
            Image::fill(8, 8, Mono8::new(1)),
            Image::fill(3, 4, Mono8::new(1)),
        ])
        .unwrap();
        assert!(matches!(
            Dyadic::try_new(chain),
            Err(PyramidError::NotDyadic { index: 2, .. })
        ));
    }

    #[test]
    fn dyadic_forwards_the_pyramid_accessors() {
        let pyramid = Dyadic::try_new(two_level_pyramid()).unwrap();
        assert_eq!(pyramid.finest().size(), Size::new(8, 6));
        assert_eq!(pyramid.coarsest().size(), Size::new(4, 3));
        assert!(pyramid.get(2).is_none());
        let widths: Vec<usize> = pyramid.iter().map(|l| l.size().width).collect();
        assert_eq!(widths, [8, 4]);
    }

    #[test]
    fn into_inner_returns_the_wrapped_container() {
        let pyramid = Dyadic::try_new(two_level_pyramid()).unwrap();
        let chain: LevelChain<Image<Mono8>> = pyramid.into_inner();
        assert_eq!(chain.depth(), 2);
    }
    // ── ScaledImage / capability traits ─────────────────────────────────

    #[test]
    fn scaled_image_accessors() {
        let level = ScaledImage::new(
            Image::fill(4, 4, MonoF32::new(0.5)),
            pixel_distance!(2.0),
            OriginOffset::ZERO,
            sigma!(1.0),
        );
        assert_eq!(level.size(), Size::new(4, 4));
        assert_eq!(level.image().pixel_at(1, 1), MonoF32::new(0.5));
        assert_eq!(level.pixel_distance(), pixel_distance!(2.0));
        assert_eq!(level.origin_offset(), Point::new(0.0, 0.0));
        assert_eq!(level.sigma(), sigma!(1.0));
        let img = level.into_image();
        assert_eq!(img.size(), Size::new(4, 4));
    }

    #[test]
    fn to_base_even_sample_convention() {
        // pyr_down convention: coarse pixel k sits at base pixel 2k.
        let level = ScaledImage::new(
            Image::<MonoF32>::zero(4, 4),
            pixel_distance!(2.0),
            OriginOffset::ZERO,
            sigma!(1.0),
        );
        assert_eq!(level.to_base(Point::new(0.0, 0.0)), Point::new(0.0, 0.0));
        assert_eq!(level.to_base(Point::new(1.5, 3.0)), Point::new(3.0, 6.0));
    }

    #[test]
    fn to_base_area_average_convention() {
        // Area-averaging 2× reduction: coarse pixel centers sit between
        // fine ones — the offset is the whole point of the affine map.
        let level = ScaledImage::new(
            Image::<MonoF32>::zero(4, 4),
            pixel_distance!(2.0),
            OriginOffset::new(0.5, 0.5).unwrap(),
            sigma!(1.0),
        );
        assert_eq!(level.to_base(Point::new(0.0, 0.0)), Point::new(0.5, 0.5));
        assert_eq!(level.to_base(Point::new(2.0, 1.0)), Point::new(4.5, 2.5));
    }

    #[test]
    fn to_base_upsampled_level() {
        // An upsampled "octave −1" is an ordinary level with distance 0.5.
        let level = ScaledImage::new(
            Image::<MonoF32>::zero(16, 16),
            pixel_distance!(0.5),
            OriginOffset::ZERO,
            sigma!(0.8),
        );
        assert_eq!(level.to_base(Point::new(6.0, 10.0)), Point::new(3.0, 5.0));
    }

    #[test]
    fn to_local_inverts_to_base() {
        // Round-trip on the offset convention, where a ratio-only inverse
        // would be wrong: the offset must be subtracted before dividing.
        let level = ScaledImage::new(
            Image::<MonoF32>::zero(4, 4),
            pixel_distance!(2.0),
            OriginOffset::new(0.5, 0.5).unwrap(),
            sigma!(1.0),
        );
        for local in [
            Point::new(0.0, 0.0),
            Point::new(1.5, 3.0),
            Point::new(3.25, 0.75),
        ] {
            assert_eq!(level.to_local(level.to_base(local)), local);
        }
    }

    #[test]
    fn to_local_projects_base_coordinates_into_the_level() {
        let level = ScaledImage::new(
            Image::<MonoF32>::zero(4, 4),
            pixel_distance!(2.0),
            OriginOffset::ZERO,
            sigma!(1.0),
        );
        assert_eq!(level.to_local(Point::new(6.0, 8.0)), Point::new(3.0, 4.0));
        // Base points between this level's samples land on fractions.
        assert_eq!(level.to_local(Point::new(3.0, 1.0)), Point::new(1.5, 0.5));
    }

    #[test]
    fn to_local_on_an_upsampled_level() {
        let level = ScaledImage::new(
            Image::<MonoF32>::zero(16, 16),
            pixel_distance!(0.5),
            OriginOffset::ZERO,
            sigma!(0.8),
        );
        assert_eq!(level.to_local(Point::new(3.0, 5.0)), Point::new(6.0, 10.0));
    }

    #[test]
    fn scaled_pyramid_composes() {
        // A pyramid of ScaledImage levels: capability metadata per level.
        let levels = vec![
            ScaledImage::new(
                Image::<MonoF32>::zero(8, 8),
                pixel_distance!(1.0),
                OriginOffset::ZERO,
                sigma!(0.5),
            ),
            ScaledImage::new(
                Image::<MonoF32>::zero(4, 4),
                pixel_distance!(2.0),
                OriginOffset::ZERO,
                sigma!(1.0),
            ),
        ];
        let p = LevelChain::try_from_levels(levels).unwrap();
        assert_eq!(p.depth(), 2);
        assert_eq!(p.level(1).pixel_distance(), pixel_distance!(2.0));
        assert_eq!(p.level(1).sigma(), sigma!(1.0));
    }

    // ── PlacedImage ─────────────────────────────────────────────────────

    fn placed_level() -> PlacedImage<MonoF32> {
        PlacedImage::new(
            Image::generate(4, 3, |x, y| MonoF32::new((y * 4 + x) as f32)),
            pixel_distance!(2.0),
            OriginOffset::ZERO,
        )
    }

    #[test]
    fn placed_image_carries_its_grid_and_no_sigma() {
        let level = placed_level();
        assert_eq!(level.pixel_distance(), pixel_distance!(2.0));
        assert_eq!(level.origin_offset(), Point::new(0.0, 0.0));
        assert_eq!(level.to_base(Point::new(3.0, 4.0)), Point::new(6.0, 8.0));
        assert_eq!(level.to_local(Point::new(6.0, 8.0)), Point::new(3.0, 4.0));
    }

    #[test]
    fn placed_image_answers_as_an_image() {
        // The delegation is what keeps the break soft: code that never heard
        // of pyramids sees an ordinary raster image.
        let level = placed_level();
        assert_eq!(level.size(), Size::new(4, 3));
        assert_eq!(level.width(), 4);
        assert_eq!(level.pixel_at(2, 1), MonoF32::new(6.0));
        assert_eq!(level.row(1)[2], MonoF32::new(6.0));
        assert_eq!(level.as_image().size(), Size::new(4, 3));
    }

    #[test]
    fn scaled_image_answers_as_an_image_too() {
        let level = ScaledImage::new(
            Image::generate(4, 3, |x, y| MonoF32::new((y * 4 + x) as f32)),
            pixel_distance!(2.0),
            OriginOffset::ZERO,
            sigma!(1.0),
        );
        assert_eq!(level.size(), Size::new(4, 3));
        assert_eq!(level.pixel_at(2, 1), MonoF32::new(6.0));
        assert_eq!(level.row(1)[2], MonoF32::new(6.0));
    }

    #[test]
    fn with_sigma_carries_the_geometry_over() {
        let scaled = placed_level().with_sigma(sigma!(1.5));
        assert_eq!(scaled.pixel_distance(), pixel_distance!(2.0));
        assert_eq!(scaled.origin_offset(), Point::new(0.0, 0.0));
        assert_eq!(scaled.sigma(), sigma!(1.5));
        assert_eq!(scaled.size(), Size::new(4, 3));
    }

    #[test]
    fn into_image_drops_the_geometry() {
        let image = placed_level().into_image();
        assert_eq!(image.size(), Size::new(4, 3));
    }

    #[test]
    fn the_level_traits_ask_nothing_of_the_space() {
        use crate::Pixels;
        use crate::pixel::MonoF32;
        use crate::{pixel_distance, sigma};
        let half: OriginOffset = OriginOffset::new(0.5, 0.5).unwrap();
        assert_eq!(Clone::clone(&half), half);
        assert_ne!(half, OriginOffset::ZERO);
        assert!(format!("{half:?}").starts_with("OriginOffset(Point"));
        assert!(OriginOffset::<Pixels>::new(f64::NAN, 0.0).is_none());
        assert!(OriginOffset::<Pixels>::try_new(0.0, f64::INFINITY).is_err());

        let placed = PlacedImage::new(
            Image::fill(2, 2, MonoF32::new(1.0)),
            pixel_distance!(2.0),
            half,
        );
        let copy = placed.clone();
        assert_eq!(copy.image(), placed.image());
        assert!(format!("{placed:?}").starts_with("PlacedImage { image:"));
        let scaled = placed.with_sigma(sigma!(1.0));
        assert_eq!(scaled.clone().image(), scaled.image());
        assert!(format!("{scaled:?}").starts_with("ScaledImage { image:"));
    }
}

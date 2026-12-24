//! Template matching via sliding-window comparison.
//!
//! Slide a template image over a source image and compute a per-position
//! similarity score.  Three strategies are provided out of the box:
//!
//! * [`SAD`] — Sum of Absolute Differences
//! * [`SSD`] — Sum of Squared Differences
//! * [`NCC`] — zero-mean Normalized Cross-Correlation
//!
//! All three produce an `f32` score map whose dimensions are
//! `(image_w − template_w + 1, image_h − template_h + 1)`.
//!
//! # Examples
//!
//! ```
//! use fovea::image::{Image, ImageView};
//! use fovea::transform::{match_template, SAD};
//!
//! let image = Image::fill(10, 10, 0u8);
//! let template = Image::fill(3, 3, 0u8);
//! let result = match_template(&image, &template, SAD).unwrap();
//! assert_eq!(result.width(), 8);
//! assert_eq!(result.height(), 8);
//! ```
//!
//! # Locating the match between pixels
//!
//! The score map is sampled on the pixel grid, so the best-scoring
//! *position* is at best the nearest whole-pixel offset to where the
//! template actually sits: a report accurate to plus or minus half a pixel,
//! whatever the underlying alignment. Fitting a quadratic to the scores
//! around the winner recovers the rest, via
//! [`analyze::peak::interpolate_peak`](crate::analyze::peak::interpolate_peak).
//!
//! Which extremum to fit is a property of the method, and the method
//! carries it as [`ScorePolarity::EXTREMUM`]: [`SAD`] and [`SSD`] are
//! *minimized* at the best match, [`NCC`] is maximized, and asking the
//! method (`SSD::EXTREMUM`) cannot disagree with the map it produced.
//!
//! ```
//! use fovea::Coordinate;
//! use fovea::analyze::peak::interpolate_peak;
//! use fovea::image::{Image, ImageView};
//! use fovea::pixel::MonoF32;
//! use fovea::transform::{match_template, ScorePolarity, SSD};
//!
//! // A blob sitting half a pixel right of a pixel centre, and a template
//! // of the same blob centred on one.
//! let image: Image<MonoF32> = Image::generate(9, 9, |x, y| {
//!     let (dx, dy) = (x as f64 - 4.5, y as f64 - 4.0);
//!     MonoF32::new((-(dx * dx + dy * dy) / 4.5).exp() as f32)
//! });
//! let template: Image<MonoF32> = Image::generate(3, 3, |x, y| {
//!     let (dx, dy) = (x as f64 - 1.0, y as f64 - 1.0);
//!     MonoF32::new((-(dx * dx + dy * dy) / 4.5).exp() as f32)
//! });
//!
//! let scores: Image<MonoF32> = match_template(&image, &template, SSD)?;
//!
//! // The lowest score. Offsets 3 and 4 tie, so no single pixel is right.
//! let mut best = Coordinate::new(0, 0);
//! for y in 0..scores.height() {
//!     for x in 0..scores.width() {
//!         if scores.pixel_at(x, y).value() < scores.pixel_at(best.x, best.y).value() {
//!             best = Coordinate::new(x, y);
//!         }
//!     }
//! }
//!
//! // SSD is minimized at the match, and its polarity says so.
//! let at = interpolate_peak(&scores, best, SSD::EXTREMUM)
//!     .expect("a smooth score valley has a vertex");
//! assert!((at.x - 3.5).abs() < 1e-3, "{at:?}");
//! assert!((at.y - 3.0).abs() < 1e-3, "{at:?}");
//! # Ok::<(), fovea::Error>(())
//! ```

use core::marker::PhantomData;
use std::ops::Sub as StdSub;

use super::fold::{FoldItem, FoldOp, fold_neighborhood_into};
use crate::border::Skip;
use crate::common::Extremum;
use crate::error::Error;
use crate::image::sequential::Image;
use crate::image::{ImageView, ImageViewMut, RasterImage, RasterImageMut};
use crate::pixel::{
    Array, ChannelwiseMath, HomogeneousPixel, LinearChannel, MonoF32, ZeroablePixel,
};
use crate::{Coordinate, Size};

/// Why a template could not be matched against an image.
///
/// Returned by [`match_template`], [`match_template_into`] and
/// [`MatchMethod::match_into`]. The sizes are data (a template is
/// often a crop the user drew), so each of these is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateMatchError {
    /// The template has zero width or height, so no score is defined.
    EmptyTemplate {
        /// The dimensions of the degenerate template.
        template_size: Size,
    },
    /// The template is larger than the image in one or both dimensions.
    TemplateTooLarge {
        /// The dimensions of the source image.
        image_size: Size,
        /// The dimensions of the template that does not fit.
        template_size: Size,
    },
}

impl From<TemplateMatchError> for Error {
    fn from(e: TemplateMatchError) -> Self {
        match e {
            TemplateMatchError::EmptyTemplate { template_size } => {
                Error::EmptyTemplate { template_size }
            }
            TemplateMatchError::TemplateTooLarge {
                image_size,
                template_size,
            } => Error::TemplateTooLarge {
                image_size,
                template_size,
            },
        }
    }
}

impl core::fmt::Display for TemplateMatchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // One wording per failure: that of the crate-wide error.
        Error::from(*self).fmt(f)
    }
}

impl std::error::Error for TemplateMatchError {}

// ─── ScorePolarity and MatchMethod traits ────────────────────────────────────

/// Where a match method's score map marks the best match: at its
/// smallest value or its largest.
///
/// Every [`MatchMethod`] carries its polarity as `Self::EXTREMUM`, so a
/// caller fitting the score surface with
/// [`interpolate_peak`](crate::analyze::peak::interpolate_peak) asks the
/// method instead of remembering the convention: `SSD::EXTREMUM` is
/// [`Extremum::Minimum`], and passing it cannot disagree with the method
/// that produced the scores.
///
/// # Why a supertrait rather than a const on `MatchMethod`
///
/// `MatchMethod` is parameterized over the three image types, and an
/// associated const on a generic trait cannot be read without naming
/// all of its parameters: `SSD::EXTREMUM` compiles only if the const
/// lives on a non-generic trait. The polarity is a property of the
/// scoring rule alone, so it gets the non-generic home.
pub trait ScorePolarity {
    /// The stationary point at which this method's score map marks the
    /// best match.
    const EXTREMUM: Extremum;
}

/// Strategy trait for template matching algorithms.
///
/// Each strategy defines how to score the similarity between an image
/// patch and a template. The trait is parameterized over input, template,
/// and output image types so that each strategy can express its own
/// pixel-level constraints in its `impl` block — following the same
/// pattern as [`ResizeMethod`](crate::transform::ResizeMethod). The
/// [`ScorePolarity`] supertrait makes every implementor state where its
/// score map marks the best match.
pub trait MatchMethod<I: ImageView, T: ImageView, O: ImageViewMut<Space = I::Space>>:
    ScorePolarity
{
    /// Compute the per-position similarity score map.
    ///
    /// # Errors
    ///
    /// Implementations **must** preflight via
    /// `match_template_preflight` (or perform the equivalent checks)
    /// before doing any subtraction on dimensions. Returning
    /// [`TemplateMatchError::TemplateTooLarge`] for oversized templates is
    /// mandatory so that direct callers of the trait method cannot
    /// reintroduce the wrap/panic behaviour that the
    /// [`match_template_into`] wrapper guards against.
    ///
    /// # Panics
    ///
    /// Panics if `output` dimensions do not match the expected score
    /// map size (programmer precondition — Tier 3).
    fn match_into(&self, image: &I, template: &T, output: &mut O)
    -> Result<(), TemplateMatchError>;
}

/// Shared preflight used by [`match_template_into`] **and** by every
/// built-in [`MatchMethod`] implementation. Verifies that the template
/// has non-zero dimensions and fits inside `image`.
///
/// External strategies should call this at the top of their
/// [`MatchMethod::match_into`] so that direct invocations of the trait
/// method cannot bypass the safety net the wrapper provides.
///
/// # Errors
///
/// - [`TemplateMatchError::EmptyTemplate`] if the template has zero width or height —
///   a degenerate template (for example an empty user crop) is a property
///   of the template data, not a locally decidable caller contract.
/// - [`TemplateMatchError::TemplateTooLarge`] if the template does not fit in `image`
///   along either axis.
///
/// Both are Tier-2 (data-dependent) failures: the template is an image
/// value that typically originates outside the caller's code.
#[inline]
pub(super) fn match_template_preflight<I, T>(
    image: &I,
    template: &T,
) -> Result<(), TemplateMatchError>
where
    I: ImageView,
    T: ImageView,
{
    if template.width() == 0 || template.height() == 0 {
        return Err(TemplateMatchError::EmptyTemplate {
            template_size: template.size(),
        });
    }
    if template.width() > image.width() || template.height() > image.height() {
        return Err(TemplateMatchError::TemplateTooLarge {
            image_size: image.size(),
            template_size: template.size(),
        });
    }
    Ok(())
}

// ─── Convenience functions ───────────────────────────────────────────────────

/// Slide `template` over `image`, writing per-position scores to `output`.
///
/// Output dimensions must be `(image_w - template_w + 1, image_h - template_h + 1)`.
///
/// # Errors
///
/// - [`TemplateMatchError::EmptyTemplate`] if the template has zero width or height.
/// - [`TemplateMatchError::TemplateTooLarge`] if the template does not fit inside
///   `image`.
///
/// Both are data-dependent failures (Tier 2): the template is an image
/// value, typically from a crop or a file.
///
/// # Panics
///
/// Panics if `output` dimensions do not match the expected score map size
/// (programmer precondition — Tier 3: the caller allocated the buffer).
pub fn match_template_into<I, T, O, M>(
    image: &I,
    template: &T,
    output: &mut O,
    method: M,
) -> Result<(), TemplateMatchError>
where
    I: ImageView,
    T: ImageView,
    O: ImageViewMut<Space = I::Space>,
    M: MatchMethod<I, T, O>,
{
    match_template_preflight(image, template)?;
    method.match_into(image, template, output)
}

/// Slide `template` over `image` and return the score map.
///
/// The returned image has dimensions
/// `(image_w - template_w + 1, image_h - template_h + 1)`.
///
/// # Errors
///
/// - [`TemplateMatchError::EmptyTemplate`] if the template has zero width or height.
/// - [`TemplateMatchError::TemplateTooLarge`] if the template is larger than the image
///   in either dimension.
///
/// Both are data-dependent failures (Tier 2): the template is an image
/// value, typically from a crop or a file.
///
/// # Examples
///
/// ```
/// use fovea::image::{Image, ImageView};
/// use fovea::transform::{match_template, SAD};
///
/// let image = Image::fill(10, 10, 0u8);
/// let template = Image::fill(3, 3, 0u8);
/// let result = match_template(&image, &template, SAD).unwrap();
/// assert_eq!(result.width(), 8);
/// assert_eq!(result.height(), 8);
/// ```
pub fn match_template<I, T, S, M>(
    image: &I,
    template: &T,
    method: M,
) -> Result<Image<S, I::Space>, TemplateMatchError>
where
    I: ImageView,
    T: ImageView,
    S: ZeroablePixel,
    M: MatchMethod<I, T, Image<S, I::Space>>,
{
    match_template_preflight(image, template)?;

    let out_w = image.width() - template.width() + 1;
    let out_h = image.height() - template.height() + 1;
    let mut output = Image::<S, _>::zero_in(out_w, out_h);
    // SAFETY (Tier 3): out_w/out_h are computed from the same image and
    // template sizes, so the size check inside match_template_into cannot
    // fail. We unwrap to surface any internal regression as a panic.
    match_template_into(image, template, &mut output, method)
        .expect("match_template: preflight succeeded but match_template_into returned an error");
    Ok(output)
}

// ─── SadFold ─────────────────────────────────────────────────────────────────

/// `FoldOp<P, P>` for Sum of Absolute Differences.
///
/// Template pixel IS the weight — `FoldItem { pixel, weight }` where
/// `weight` is the template pixel at the current kernel position.
pub(crate) struct SadFold<P> {
    _marker: PhantomData<P>,
}

impl<P> SadFold<P> {
    pub(crate) fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<P> FoldOp<P, P> for SadFold<P>
where
    P: HomogeneousPixel,
    P::Channel: PartialOrd + StdSub<Output = P::Channel> + LinearChannel<f32, Accumulator = f32>,
{
    type Accumulator = f32;
    type Output = MonoF32;

    #[inline(always)]
    fn init(&self) -> f32 {
        0.0
    }

    #[inline(always)]
    fn accumulate(&self, acc: &mut f32, item: FoldItem<P, P>) {
        for c in 0..P::CHANNEL_COUNT {
            let a = item.pixel.channel(c);
            let b = item.weight.channel(c);
            // Unsigned abs-diff: max(a,b) - min(a,b). No signed overflow
            // because we check ordering first.
            let diff = if a >= b { a - b } else { b - a };
            *acc += diff.to_accumulator();
        }
    }

    #[inline(always)]
    fn finalize(&mut self, acc: f32) -> MonoF32 {
        MonoF32(acc)
    }
}

// ─── SsdFold ─────────────────────────────────────────────────────────────────

/// `FoldOp<P, P>` for Sum of Squared Differences.
///
/// Uses `f64` accumulator to avoid precision loss with large templates,
/// then converts to `f32` in `finalize`.
pub(crate) struct SsdFold<P> {
    _marker: PhantomData<P>,
}

impl<P> SsdFold<P> {
    pub(crate) fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<P> FoldOp<P, P> for SsdFold<P>
where
    P: HomogeneousPixel,
    P::Channel: PartialOrd + StdSub<Output = P::Channel> + LinearChannel<f32>,
    <P::Channel as LinearChannel<f32>>::Accumulator: Into<f64>,
{
    type Accumulator = f64;
    type Output = MonoF32;

    #[inline(always)]
    fn init(&self) -> f64 {
        0.0
    }

    #[inline(always)]
    fn accumulate(&self, acc: &mut f64, item: FoldItem<P, P>) {
        for c in 0..P::CHANNEL_COUNT {
            let a = item.pixel.channel(c);
            let b = item.weight.channel(c);
            let diff = if a >= b { a - b } else { b - a };
            let d: f64 = diff.to_accumulator().into();
            *acc = d.mul_add(d, *acc);
        }
    }

    #[inline(always)]
    fn finalize(&mut self, acc: f64) -> MonoF32 {
        MonoF32(acc as f32)
    }
}

// ─── SAD strategy ────────────────────────────────────────────────────────────

/// Sum of Absolute Differences (SAD) template matching.
///
/// For each position `(x, y)` where the template fits inside the image,
/// computes:
///
/// `SAD(x, y) = Σ_c Σ_(dx, dy) |I(x+dx, y+dy, c) − T(dx, dy, c)|`
///
/// where `c` iterates over channels, and `(dx, dy)` iterates over
/// template positions.
///
/// Lower scores indicate better matches. A score of `0.0` means a
/// perfect match.
///
/// # Pixel requirements
///
/// Works on any pixel implementing [`HomogeneousPixel`] whose channel
/// supports ordering, subtraction, and [`LinearPixel<f32>`](crate::pixel::LinearPixel) — including
/// `Mono8`, `Rgb8`, raw sensor types, and primitive pixel types.
/// The [`LinearPixel`](crate::pixel::LinearPixel) bound on the channel ensures meaningful
/// arithmetic; it is already implemented for all built-in channel types.
///
/// # Examples
///
/// ```
/// use fovea::image::{Image, ImageView};
/// use fovea::transform::{match_template, SAD};
///
/// let image = Image::fill(5, 5, 100u8);
/// let template = Image::fill(3, 3, 100u8);
/// let result = match_template(&image, &template, SAD).unwrap();
///
/// // Perfect match everywhere — all scores are 0
/// assert_eq!(result.width(), 3);
/// assert_eq!(result.height(), 3);
/// # use fovea::pixel::MonoF32;
/// for y in 0..result.height() {
///     for x in 0..result.width() {
///         assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
///     }
/// }
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SAD;

impl ScorePolarity for SAD {
    /// A sum of absolute differences is zero at a perfect match.
    const EXTREMUM: Extremum = Extremum::Minimum;
}

impl<I, T, O> MatchMethod<I, T, O> for SAD
where
    I: RasterImage,
    T: ImageView<Pixel = I::Pixel>,
    O: RasterImageMut<Pixel = MonoF32, Space = I::Space>,
    I::Pixel: ChannelwiseMath,
    <I::Pixel as HomogeneousPixel>::Channel: PartialOrd
        + StdSub<Output = <I::Pixel as HomogeneousPixel>::Channel>
        + LinearChannel<f32, Accumulator = f32>,
{
    fn match_into(
        &self,
        image: &I,
        template: &T,
        output: &mut O,
    ) -> Result<(), TemplateMatchError> {
        match_template_preflight(image, template)?;
        let expected_w = image.width() - template.width() + 1;
        let expected_h = image.height() - template.height() + 1;
        assert_eq!(
            (output.width(), output.height()),
            (expected_w, expected_h),
            "match_template_into(SAD): output size {}x{} does not match expected {}x{}",
            output.width(),
            output.height(),
            expected_w,
            expected_h
        );
        fold_neighborhood_into(
            image,
            template,
            Coordinate::new(0, 0),
            &Skip,
            output,
            SadFold::new(),
        );
        Ok(())
    }
}

// ─── SSD strategy ────────────────────────────────────────────────────────────

/// Sum of Squared Differences (SSD) template matching.
///
/// For each position `(x, y)` where the template fits inside the image,
/// computes:
///
/// `SSD(x, y) = Σ_c Σ_(dx, dy) (I(x+dx, y+dy, c) − T(dx, dy, c))²`
///
/// Lower scores indicate better matches. A score of `0.0` means a
/// perfect match.
///
/// Uses `f64` internally for the squared accumulator (avoiding precision
/// loss for large templates), then converts to `f32` output.
///
/// # Pixel requirements
///
/// Same as [`SAD`] — [`HomogeneousPixel`] with ordered, subtractable
/// channels and [`LinearPixel<f32>`](crate::pixel::LinearPixel).
///
/// # Examples
///
/// ```
/// use fovea::image::{Image, ImageView};
/// use fovea::transform::{match_template, SSD};
///
/// let image = Image::fill(5, 5, 100u8);
/// let template = Image::fill(3, 3, 100u8);
/// let result = match_template(&image, &template, SSD).unwrap();
///
/// // Perfect match everywhere — all scores are 0
/// # use fovea::pixel::MonoF32;
/// for y in 0..result.height() {
///     for x in 0..result.width() {
///         assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
///     }
/// }
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SSD;

impl ScorePolarity for SSD {
    /// A sum of squared differences is zero at a perfect match.
    const EXTREMUM: Extremum = Extremum::Minimum;
}

impl<I, T, O> MatchMethod<I, T, O> for SSD
where
    I: RasterImage,
    T: ImageView<Pixel = I::Pixel>,
    O: RasterImageMut<Pixel = MonoF32, Space = I::Space>,
    I::Pixel: ChannelwiseMath,
    <I::Pixel as HomogeneousPixel>::Channel:
        PartialOrd + StdSub<Output = <I::Pixel as HomogeneousPixel>::Channel> + LinearChannel<f32>,
    <<I::Pixel as HomogeneousPixel>::Channel as LinearChannel<f32>>::Accumulator: Into<f64>,
{
    fn match_into(
        &self,
        image: &I,
        template: &T,
        output: &mut O,
    ) -> Result<(), TemplateMatchError> {
        match_template_preflight(image, template)?;
        let expected_w = image.width() - template.width() + 1;
        let expected_h = image.height() - template.height() + 1;
        assert_eq!(
            (output.width(), output.height()),
            (expected_w, expected_h),
            "match_template_into(SSD): output size {}x{} does not match expected {}x{}",
            output.width(),
            output.height(),
            expected_w,
            expected_h
        );
        fold_neighborhood_into(
            image,
            template,
            Coordinate::new(0, 0),
            &Skip,
            output,
            SsdFold::new(),
        );
        Ok(())
    }
}

// ─── NccAccum ────────────────────────────────────────────────────────────────

/// One `f64` per channel of `P`, held inline: `[f64; 3]` for `Rgb8`.
type ChannelSums<P> =
    <<P as HomogeneousPixel>::Channels as Array<<P as HomogeneousPixel>::Channel>>::Map<f64>;

/// Running accumulator for Normalized Cross-Correlation.
///
/// The patch enters shifted by the template's mean, `D(c) = I(c) − mean_c(T)`,
/// so a large offset common to patch and template cancels before it is
/// squared. Tracks three sums per output position:
/// - `sum_i`: Σ D(c) over all template positions, one sum per channel
/// - `sum_i_sq`: Σ D(c)² over all template positions and channels
/// - `cross`: Σ D(c)·T'(c), with `T'(c) = T(c) − mean_c(T)`, over all
///   template positions and channels
#[derive(Clone, Copy, Debug)]
pub(crate) struct NccAccum<S> {
    sum_i: S,
    sum_i_sq: f64,
    cross: f64,
}

// ─── NccFold ─────────────────────────────────────────────────────────────────

/// `FoldOp<P, P>` for Normalized Cross-Correlation.
///
/// Precomputed template statistics are stored in the struct:
/// - `template_mean`: the mean of T(c) over the template, one per channel
/// - `template_var`: Σ (T(c) − mean)² / n, each channel about its own mean,
///   summed in a second pass over the centred values; zero for a constant
///   template
/// - `m`: pixel count of the template
/// - `n`: total element count (pixels × channels)
pub(crate) struct NccFold<P: HomogeneousPixel> {
    template_mean: ChannelSums<P>,
    template_var: f64,
    m: f64,
    n: f64,
}

impl<P> FoldOp<P, P> for NccFold<P>
where
    P: HomogeneousPixel,
    P::Channel: LinearChannel<f32>,
    <P::Channel as LinearChannel<f32>>::Accumulator: Into<f64>,
{
    type Accumulator = NccAccum<ChannelSums<P>>;
    type Output = MonoF32;

    #[inline(always)]
    fn init(&self) -> Self::Accumulator {
        NccAccum {
            sum_i: Array::from_fn(|_| 0.0),
            sum_i_sq: 0.0,
            cross: 0.0,
        }
    }

    #[inline(always)]
    fn accumulate(&self, acc: &mut Self::Accumulator, item: FoldItem<P, P>) {
        let means = self.template_mean.as_ref();
        for (c, sum) in acc.sum_i.as_mut().iter_mut().enumerate() {
            let i_val: f64 = item.pixel.channel(c).to_accumulator().into();
            let t_val: f64 = item.weight.channel(c).to_accumulator().into();
            let d = i_val - means[c];
            *sum += d;
            acc.sum_i_sq = d.mul_add(d, acc.sum_i_sq);
            acc.cross = d.mul_add(t_val - means[c], acc.cross);
        }
    }

    #[inline(always)]
    fn finalize(&mut self, acc: Self::Accumulator) -> MonoF32 {
        let n = self.n;
        let channels = P::CHANNEL_COUNT as f64;
        // Each channel about its own mean: the n-th part of Σ_c m·mean_c²
        // is Σ_c mean_c² / channels. The cross term needs no correction,
        // because T' sums to zero in every channel.
        let mut mean_i_sq = 0.0;
        for sum in acc.sum_i.as_ref() {
            let mean_i = sum / self.m;
            mean_i_sq += mean_i * mean_i;
        }
        let mean_sq = acc.sum_i_sq / n;
        let var_i = mean_sq - mean_i_sq / channels;
        let cov = acc.cross / n;
        // On a constant patch `var_i` is rounding residue of either sign,
        // up to about n·ε of `mean_sq`; at or below that bound the patch
        // counts as constant. A NaN, which every comparison fails, takes
        // the zero branch as well.
        let constant = var_i.is_nan() || var_i <= 4.0 * n * f64::EPSILON * mean_sq;
        if constant || self.template_var.is_nan() || self.template_var <= 0.0 {
            return MonoF32(0.0);
        }
        let score = cov / (var_i * self.template_var).sqrt();
        MonoF32(score.clamp(-1.0, 1.0) as f32)
    }
}

// ─── NCC strategy ────────────────────────────────────────────────────────────

/// Zero-mean Normalized Cross-Correlation (NCC) template matching.
///
/// For each position `(x, y)` where the template fits inside the image,
/// computes the correlation coefficient between the image patch and the
/// template after subtracting from each channel its own mean:
///
/// `NCC(x, y) = Σ_c Σ_(dx, dy) I'·T' / √(Σ_c Σ_(dx, dy) I'² · Σ_c Σ_(dx, dy) T'²)`
///
/// where `I' = I(x+dx, y+dy, c) − mean_c(I)` and
/// `T' = T(dx, dy, c) − mean_c(T)`, each mean taken over the patch or the
/// template for channel `c` alone, and the sums run over all channels. This is the
/// score OpenCV computes as `TM_CCOEFF_NORMED`, with the same means per
/// channel.
///
/// - A score of `1.0` means perfect positive correlation.
/// - A score of `-1.0` means perfect negative correlation.
/// - A score of `0.0` means no linear correlation, or that the patch or
///   the template has no variance (a constant region) or holds a NaN.
///   OpenCV scores a constant template `1.0` everywhere instead.
///
/// No score is NaN, and none leaves `[-1.0, 1.0]`: the variances are
/// computed about the template's mean, which keeps a constant float patch
/// from cancelling to a negative variance, and rounding cannot carry a
/// perfect match past `1.0`.
///
/// # Changes in illumination
///
/// Subtracting the means makes the score blind to a change in
/// brightness, and the normalization makes it blind to a change in
/// contrast: a patch `a · T + b` with `a > 0` scores `1.0` against `T`.
/// Because each channel has its own mean, a brightness change that
/// differs between channels, such as a colour cast, is removed as well.
/// A contrast change that differs between channels is not, since the
/// normalization runs over all channels together.
///
/// The price of the per-channel means is that a colour difference that is
/// the same across the whole patch cannot be seen: a part and a colour
/// variant of it with the same structure score alike. [`SSD`] and [`SAD`]
/// compare the colour itself.
///
/// # Pixel requirements
///
/// Works on any pixel implementing [`HomogeneousPixel`] whose channel
/// implements [`LinearPixel<f32>`](crate::pixel::LinearPixel). Does **not** require ordering or
/// subtraction on the channel type (unlike [`SAD`]/[`SSD`]).
///
/// # Examples
///
/// ```
/// use fovea::image::{Image, ImageView};
/// use fovea::transform::{match_template, NCC};
///
/// // 3×1 image with a gradient
/// let image = Image::from_vec(3, 1, vec![10u8, 20, 30]).unwrap();
/// // Template matches the left side
/// let template = Image::from_vec(2, 1, vec![10u8, 20]).unwrap();
/// let result = match_template(&image, &template, NCC).unwrap();
/// assert_eq!(result.width(), 2);
/// assert_eq!(result.height(), 1);
/// // Perfect positive correlation at position (0,0)
/// assert!((result.pixel_at(0, 0).0 - 1.0).abs() < 1e-6);
///
/// // The same structure at twice the contrast and brighter scores the same
/// let changed = Image::from_vec(2, 1, vec![120u8, 140]).unwrap();
/// let result = match_template(&changed, &template, NCC).unwrap();
/// assert!((result.pixel_at(0, 0).0 - 1.0).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NCC;

impl ScorePolarity for NCC {
    /// A normalized cross-correlation is largest (up to `1.0`) at a
    /// perfect match.
    const EXTREMUM: Extremum = Extremum::Maximum;
}

impl<I, T, O> MatchMethod<I, T, O> for NCC
where
    I: RasterImage,
    T: ImageView<Pixel = I::Pixel>,
    O: RasterImageMut<Pixel = MonoF32, Space = I::Space>,
    I::Pixel: ChannelwiseMath,
    <I::Pixel as HomogeneousPixel>::Channel: LinearChannel<f32>,
    <<I::Pixel as HomogeneousPixel>::Channel as LinearChannel<f32>>::Accumulator: Into<f64>,
{
    fn match_into(
        &self,
        image: &I,
        template: &T,
        output: &mut O,
    ) -> Result<(), TemplateMatchError> {
        match_template_preflight(image, template)?;
        let tw = template.width();
        let th = template.height();
        let expected_w = image.width() - tw + 1;
        let expected_h = image.height() - th + 1;
        assert_eq!(
            (output.width(), output.height()),
            (expected_w, expected_h),
            "match_template_into(NCC): output size {}x{} does not match expected {}x{}",
            output.width(),
            output.height(),
            expected_w,
            expected_h
        );

        // Precompute template statistics, one mean per channel.
        let channels = <I::Pixel as HomogeneousPixel>::CHANNEL_COUNT;
        // Two passes, the means first, so the variance sums centred values
        // and cannot cancel to a negative number on a large offset.
        let mut template_sum: ChannelSums<I::Pixel> = Array::from_fn(|_| 0.0);
        for y in 0..th {
            for x in 0..tw {
                let p = template.pixel_at(x, y);
                for (c, sum) in template_sum.as_mut().iter_mut().enumerate() {
                    let v: f64 = p.channel(c).to_accumulator().into();
                    *sum += v;
                }
            }
        }
        let m = (tw * th) as f64;
        let n = (tw * th * channels) as f64;
        let template_mean: ChannelSums<I::Pixel> = Array::from_fn(|c| template_sum.as_ref()[c] / m);
        let mut template_sum_sq = 0.0f64;
        for y in 0..th {
            for x in 0..tw {
                let p = template.pixel_at(x, y);
                for (c, mean) in template_mean.as_ref().iter().enumerate() {
                    let v: f64 = p.channel(c).to_accumulator().into();
                    let d = v - mean;
                    template_sum_sq = d.mul_add(d, template_sum_sq);
                }
            }
        }
        // A constant template leaves only the rounding of its mean, at most
        // about n·ε of it, in every centred value; such a variance is zero.
        let mut mean_t_sq = 0.0;
        for mean in template_mean.as_ref() {
            mean_t_sq += mean * mean;
        }
        let residue = 4.0 * n * f64::EPSILON;
        let template_var = template_sum_sq / n;
        let template_var = if template_var > residue * residue * mean_t_sq / channels as f64 {
            template_var
        } else {
            0.0
        };

        fold_neighborhood_into(
            image,
            template,
            Coordinate::new(0, 0),
            &Skip,
            output,
            NccFold::<I::Pixel> {
                template_mean,
                template_var,
                m,
                n,
            },
        );
        Ok(())
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Size;
    use crate::image::{Image, ImageView};
    use crate::pixel::{Mono8, Rgb8};
    use std::num::Saturating;

    // ── helpers ──────────────────────────────────────────────────────

    fn make_5x5_u8() -> Image<Mono8> {
        Image::generate(5, 5, |x, y| Mono8::new((x + y * 5) as u8))
    }

    // ── ScorePolarity ────────────────────────────────────────────────

    #[test]
    fn each_method_states_where_its_best_match_sits() {
        // Difference sums are zero at a perfect match; a correlation is
        // largest there. A wrong polarity here would send every
        // `interpolate_peak(_, _, M::EXTREMUM)` caller to the wrong
        // stationary point.
        assert_eq!(SAD::EXTREMUM, Extremum::Minimum);
        assert_eq!(SSD::EXTREMUM, Extremum::Minimum);
        assert_eq!(NCC::EXTREMUM, Extremum::Maximum);
    }

    // ── SAD tests ───────────────────────────────────────────────────

    #[test]
    fn sad_uniform_image_uniform_template_zero() {
        let image = Image::fill(5, 5, Mono8::new(42));
        let template = Image::fill(3, 3, Mono8::new(42));
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 3);
        assert_eq!(result.height(), 3);
        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
            }
        }
    }

    #[test]
    fn ssd_uniform_image_uniform_template_zero() {
        let image = Image::fill(5, 5, Mono8::new(42));
        let template = Image::fill(3, 3, Mono8::new(42));
        let result = match_template(&image, &template, SSD).unwrap();
        assert_eq!(result.width(), 3);
        assert_eq!(result.height(), 3);
        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
            }
        }
    }

    #[test]
    fn sad_known_3x3_on_5x5() {
        // 5×5 image with values 0..24 (row-major)
        let image = make_5x5_u8();
        // Template: 3×3 patch from top-left corner of image
        // Image patch at (0,0): 0,1,2,5,6,7,10,11,12
        let template = Image::from_vec(
            3,
            3,
            vec![0, 1, 2, 5, 6, 7, 10, 11, 12]
                .into_iter()
                .map(Mono8::new)
                .collect(),
        )
        .unwrap();
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 3);
        assert_eq!(result.height(), 3);
        // At position (0,0) the patch matches exactly → score = 0
        assert_eq!(result.pixel_at(0, 0), MonoF32(0.0));
        // At position (1,0) the image patch is [1,2,3, 6,7,8, 11,12,13]
        // Diffs vs template [0,1,2, 5,6,7, 10,11,12]: each diff is 1
        // SAD = 9 * 1 = 9
        assert_eq!(result.pixel_at(1, 0), MonoF32(9.0));
    }

    #[test]
    fn ssd_known_3x3_on_5x5() {
        let image = make_5x5_u8();
        let template = Image::from_vec(
            3,
            3,
            vec![0, 1, 2, 5, 6, 7, 10, 11, 12]
                .into_iter()
                .map(Mono8::new)
                .collect(),
        )
        .unwrap();
        let result = match_template(&image, &template, SSD).unwrap();
        // At (0,0): exact match → 0
        assert_eq!(result.pixel_at(0, 0), MonoF32(0.0));
        // At (1,0): each diff is 1, SSD = 9 * 1² = 9
        assert_eq!(result.pixel_at(1, 0), MonoF32(9.0));
    }

    #[test]
    fn sad_exact_match_at_source() {
        let image = make_5x5_u8();
        // Extract a 2×2 patch from position (2, 1)
        // Image values: row 1 = [5,6,7,8,9], row 2 = [10,11,12,13,14]
        // Patch at (2,1): [7,8, 12,13]
        let template = Image::from_vec(
            2,
            2,
            vec![7, 8, 12, 13].into_iter().map(Mono8::new).collect(),
        )
        .unwrap();
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 4);
        assert_eq!(result.height(), 4);
        // Score at (2,1) should be 0 (exact match)
        assert_eq!(result.pixel_at(2, 1), MonoF32(0.0));
        // Score elsewhere should be non-zero
        assert!(result.pixel_at(0, 0).0 > 0.0);
    }

    #[test]
    fn output_size_correct() {
        let image = Image::fill(10, 8, Mono8::new(0));
        let template = Image::fill(3, 2, Mono8::new(0));
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 10 - 3 + 1);
        assert_eq!(result.height(), 8 - 2 + 1);
    }

    #[test]
    fn template_larger_than_image_returns_err() {
        let image = Image::fill(3, 3, Mono8::new(0));
        let template = Image::fill(5, 5, Mono8::new(0));
        let result = match_template(&image, &template, SAD);
        assert!(result.is_err());
    }

    // P1-1: calling the trait method directly (bypassing
    // `match_template_into`) must also return `Err(TemplateTooLarge)`
    // and **must not** wrap/panic on dimension subtraction.
    #[test]
    fn direct_match_into_rejects_oversized_template_sad() {
        let image = Image::fill(3, 3, Mono8::new(0));
        let template = Image::fill(5, 5, Mono8::new(0));
        let mut output: Image<MonoF32> = Image::fill(1, 1, MonoF32(0.0));
        let res = MatchMethod::match_into(&SAD, &image, &template, &mut output);
        assert!(matches!(
            res,
            Err(TemplateMatchError::TemplateTooLarge { .. })
        ));
    }

    #[test]
    fn direct_match_into_rejects_oversized_template_ssd() {
        let image = Image::fill(3, 3, Mono8::new(0));
        let template = Image::fill(5, 5, Mono8::new(0));
        let mut output: Image<MonoF32> = Image::fill(1, 1, MonoF32(0.0));
        let res = MatchMethod::match_into(&SSD, &image, &template, &mut output);
        assert!(matches!(
            res,
            Err(TemplateMatchError::TemplateTooLarge { .. })
        ));
    }

    #[test]
    fn direct_match_into_rejects_oversized_template_ncc() {
        let image = Image::fill(3, 3, Mono8::new(0));
        let template = Image::fill(5, 5, Mono8::new(0));
        let mut output: Image<MonoF32> = Image::fill(1, 1, MonoF32(0.0));
        let res = MatchMethod::match_into(&NCC, &image, &template, &mut output);
        assert!(matches!(
            res,
            Err(TemplateMatchError::TemplateTooLarge { .. })
        ));
    }

    #[test]
    fn template_wider_than_image_returns_err() {
        let image = Image::fill(3, 10, Mono8::new(0));
        let template = Image::fill(5, 2, Mono8::new(0));
        let result = match_template(&image, &template, SAD);
        assert!(result.is_err());
    }

    #[test]
    fn template_taller_than_image_returns_err() {
        let image = Image::fill(10, 3, Mono8::new(0));
        let template = Image::fill(2, 5, Mono8::new(0));
        let result = match_template(&image, &template, SAD);
        assert!(result.is_err());
    }

    #[test]
    #[should_panic]
    fn into_wrong_output_size_panics() {
        let image = Image::fill(5, 5, Mono8::new(0));
        let template = Image::fill(3, 3, Mono8::new(0));
        let mut output = Image::<MonoF32>::zero(1, 1); // wrong size
        match_template_into(&image, &template, &mut output, SAD).unwrap();
    }

    #[test]
    fn match_template_into_rejects_oversized_template() {
        // H2: match_template_into used to delegate directly to the strategy,
        // which then subtracted dimensions and either panicked in debug or
        // wrapped in release. Now it returns Err(TemplateTooLarge) just
        // like the allocating match_template variant.
        let image = Image::fill(3, 3, Mono8::new(0));
        let template = Image::fill(5, 5, Mono8::new(0));
        let mut output = Image::<MonoF32>::zero(1, 1);
        let err = match_template_into(&image, &template, &mut output, SAD);
        assert!(matches!(
            err,
            Err(TemplateMatchError::TemplateTooLarge { .. })
        ));
    }

    #[test]
    fn match_template_into_matches_match_template() {
        let image = make_5x5_u8();
        let template =
            Image::from_vec(2, 2, vec![0, 1, 5, 6].into_iter().map(Mono8::new).collect()).unwrap();

        let result = match_template(&image, &template, SAD).unwrap();

        let mut result_into = Image::<MonoF32>::zero(result.width(), result.height());
        match_template_into(&image, &template, &mut result_into, SAD).unwrap();

        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), result_into.pixel_at(x, y));
            }
        }
    }

    // ── Multi-channel tests ─────────────────────────────────────────

    #[test]
    fn sad_mono8_uniform() {
        let image = Image::fill(5, 5, Mono8::new(100));
        let template = Image::fill(3, 3, Mono8::new(100));
        let result = match_template(&image, &template, SAD).unwrap();
        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
            }
        }
    }

    #[test]
    fn sad_rgb8_uniform() {
        let pixel = Rgb8 {
            r: Saturating(50),
            g: Saturating(100),
            b: Saturating(200),
        };
        let image = Image::fill(5, 5, pixel);
        let template = Image::fill(3, 3, pixel);
        let result = match_template(&image, &template, SAD).unwrap();
        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
            }
        }
    }

    #[test]
    fn sad_rgb8_known_values() {
        // 2x1 image with two different pixels
        let p1 = Rgb8 {
            r: Saturating(10),
            g: Saturating(20),
            b: Saturating(30),
        };
        let p2 = Rgb8 {
            r: Saturating(20),
            g: Saturating(30),
            b: Saturating(40),
        };
        let image = Image::from_vec(2, 1, vec![p1, p2]).unwrap();
        // 1x1 template
        let template = Image::from_vec(1, 1, vec![p1]).unwrap();
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 2);
        assert_eq!(result.height(), 1);
        // At (0,0): exact match
        assert_eq!(result.pixel_at(0, 0), MonoF32(0.0));
        // At (1,0): SAD = |20-10| + |30-20| + |40-30| = 30
        assert_eq!(result.pixel_at(1, 0), MonoF32(30.0));
    }

    #[test]
    fn ssd_rgb8_known_values() {
        let p1 = Rgb8 {
            r: Saturating(10),
            g: Saturating(20),
            b: Saturating(30),
        };
        let p2 = Rgb8 {
            r: Saturating(20),
            g: Saturating(30),
            b: Saturating(40),
        };
        let image = Image::from_vec(2, 1, vec![p1, p2]).unwrap();
        let template = Image::from_vec(1, 1, vec![p1]).unwrap();
        let result = match_template(&image, &template, SSD).unwrap();
        // At (0,0): exact match
        assert_eq!(result.pixel_at(0, 0), MonoF32(0.0));
        // At (1,0): SSD = 10² + 10² + 10² = 300
        assert_eq!(result.pixel_at(1, 0), MonoF32(300.0));
    }

    // ── f32 pixel tests ─────────────────────────────────────────────

    #[test]
    fn sad_f32_pixels() {
        let image = Image::from_vec(3, 1, vec![MonoF32(1.0), MonoF32(2.0), MonoF32(3.0)]).unwrap();
        let template = Image::from_vec(2, 1, vec![MonoF32(1.0), MonoF32(2.0)]).unwrap();
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 2);
        assert_eq!(result.height(), 1);
        // At (0,0): |1-1| + |2-2| = 0
        assert_eq!(result.pixel_at(0, 0), MonoF32(0.0));
        // At (1,0): |2-1| + |3-2| = 2
        assert_eq!(result.pixel_at(1, 0), MonoF32(2.0));
    }

    #[test]
    fn ssd_f32_pixels() {
        let image = Image::from_vec(3, 1, vec![MonoF32(1.0), MonoF32(2.0), MonoF32(3.0)]).unwrap();
        let template = Image::from_vec(2, 1, vec![MonoF32(1.0), MonoF32(2.0)]).unwrap();
        let result = match_template(&image, &template, SSD).unwrap();
        // At (0,0): 0² + 0² = 0
        assert_eq!(result.pixel_at(0, 0), MonoF32(0.0));
        // At (1,0): 1² + 1² = 2
        assert_eq!(result.pixel_at(1, 0), MonoF32(2.0));
    }

    // ── Edge cases ──────────────────────────────────────────────────

    #[test]
    fn template_same_size_as_image() {
        let image = Image::fill(3, 3, Mono8::new(0));
        let template = Image::fill(3, 3, Mono8::new(0));
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 1);
        assert_eq!(result.height(), 1);
        assert_eq!(result.pixel_at(0, 0), MonoF32(0.0));
    }

    #[test]
    fn template_1x1() {
        let image =
            Image::from_vec(3, 1, vec![10, 20, 30].into_iter().map(Mono8::new).collect()).unwrap();
        let template = Image::from_vec(1, 1, vec![Mono8::new(15)]).unwrap();
        let result = match_template(&image, &template, SAD).unwrap();
        assert_eq!(result.width(), 3);
        assert_eq!(result.height(), 1);
        assert_eq!(result.pixel_at(0, 0), MonoF32(5.0)); // |10-15|
        assert_eq!(result.pixel_at(1, 0), MonoF32(5.0)); // |20-15|
        assert_eq!(result.pixel_at(2, 0), MonoF32(15.0)); // |30-15|
    }

    #[test]
    fn zero_size_template_is_error() {
        // A degenerate template (e.g. an empty user crop) is data, not a
        // caller contract: reported as a value, not a crash.
        let image = Image::fill(5, 5, Mono8::new(0));
        let template = Image::<Mono8>::zero(0, 3);
        let result = match_template(&image, &template, SAD);
        assert_eq!(
            result.unwrap_err(),
            TemplateMatchError::EmptyTemplate {
                template_size: Size::new(0, 3),
            }
        );
    }

    // ── NCC tests ───────────────────────────────────────────────────

    #[test]
    fn ncc_exact_copy_is_one() {
        // Image patch [0, 10] with template [0, 10] → NCC = 1.0
        let image = Image::from_vec(2, 1, vec![Mono8::new(0), Mono8::new(10)]).unwrap();
        let template = Image::from_vec(2, 1, vec![Mono8::new(0), Mono8::new(10)]).unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        assert_eq!(result.width(), 1);
        assert_eq!(result.height(), 1);
        assert!((result.pixel_at(0, 0).0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ncc_inverted_copy_is_minus_one() {
        // Image patch [0, 10] with template [10, 0] → NCC = -1.0
        let image = Image::from_vec(2, 1, vec![Mono8::new(0), Mono8::new(10)]).unwrap();
        let template = Image::from_vec(2, 1, vec![Mono8::new(10), Mono8::new(0)]).unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        assert!((result.pixel_at(0, 0).0 - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn ncc_uniform_template_returns_zero() {
        // Uniform template on non-uniform image → zero variance in template → 0.0
        let image =
            Image::from_vec(3, 1, vec![10, 20, 30].into_iter().map(Mono8::new).collect()).unwrap();
        let template = Image::from_vec(2, 1, vec![Mono8::new(5), Mono8::new(5)]).unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
            }
        }
    }

    #[test]
    fn ncc_uniform_image_returns_zero() {
        // Uniform image region → zero variance in image patch → 0.0
        let image = Image::fill(5, 5, Mono8::new(42));
        let template = Image::from_vec(
            2,
            2,
            vec![10, 20, 30, 40].into_iter().map(Mono8::new).collect(),
        )
        .unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), MonoF32(0.0));
            }
        }
    }

    #[test]
    fn ncc_known_values() {
        // Hand-computed NCC for a small case.
        // Image: 3×1 = [2, 4, 6], Template: 2×1 = [2, 4]
        //
        // At (0,0): patch = [2, 4]
        //   n=2, sum_i=6, sum_i_sq=20, cross=4+16=20
        //   t_sum=6, t_sum_sq=20
        //   mean_i=3, mean_t=3, var_i=1, var_t=1, cov=1
        //   ncc = 1.0
        //
        // At (1,0): patch = [4, 6]
        //   n=2, sum_i=10, sum_i_sq=52, cross=8+24=32
        //   mean_i=5, mean_t=3, var_i=1, var_t=1, cov=1
        //   ncc = 1.0
        let image =
            Image::from_vec(3, 1, vec![2, 4, 6].into_iter().map(Mono8::new).collect()).unwrap();
        let template = Image::from_vec(2, 1, vec![Mono8::new(2), Mono8::new(4)]).unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        assert_eq!(result.width(), 2);
        assert!((result.pixel_at(0, 0).0 - 1.0).abs() < 1e-6);
        assert!((result.pixel_at(1, 0).0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ncc_scores_a_constant_float_window_zero_not_nan() {
        // The v0.6.0 review's C2: the one-pass variance of a constant float
        // window cancelled to a tiny negative number, and `sqrt` gave NaN.
        let image: Image<MonoF32> = Image::fill(20, 20, MonoF32::new(0.1));
        let template: Image<MonoF32> = Image::generate(11, 11, |x, y| {
            MonoF32::new(((x * 3 + y * 7) % 11) as f32 / 10.0)
        });
        let result = match_template(&image, &template, NCC).unwrap();
        for y in 0..result.height() {
            for x in 0..result.width() {
                assert_eq!(result.pixel_at(x, y), MonoF32(0.0), "at ({x}, {y})");
            }
        }
    }

    #[test]
    fn ncc_finds_a_part_on_a_dark_float_background() {
        // C2's probe: a part on a background of 7/255 scored 1.0 at the
        // match, but NaN around it suppressed the peak in any peak search.
        let background = 7.0 / 255.0;
        let part = |x: usize, y: usize| ((x * 5 + y * 3) % 7) as f32 / 10.0 + 0.2;
        let image: Image<MonoF32> = Image::generate(30, 30, |x, y| {
            if (12..19).contains(&x) && (9..16).contains(&y) {
                MonoF32::new(part(x - 12, y - 9))
            } else {
                MonoF32::new(background)
            }
        });
        let template: Image<MonoF32> = Image::generate(7, 7, |x, y| MonoF32::new(part(x, y)));
        let result = match_template(&image, &template, NCC).unwrap();
        let mut best = (0, 0, f32::MIN);
        for y in 0..result.height() {
            for x in 0..result.width() {
                let score = result.pixel_at(x, y).0;
                assert!(score.is_finite(), "NaN at ({x}, {y})");
                if score > best.2 {
                    best = (x, y, score);
                }
            }
        }
        assert_eq!((best.0, best.1), (12, 9));
        assert!((best.2 - 1.0).abs() < 1e-6, "score {}", best.2);
    }

    #[test]
    fn ncc_scores_do_not_change_with_a_large_common_offset() {
        // C2's second half: with a large offset the one-pass sums lost the
        // score to cancellation and it exceeded 1. Shifted by the template
        // mean, an offset of 1e7 (exact in f32 for these values) changes
        // nothing.
        let pattern = |x: usize, y: usize| ((x * 7 + y * 13) % 17) as f32;
        let tpl = |x: usize, y: usize| ((x * 11 + y * 3) % 13) as f32;
        let score = |offset: f32| {
            let image: Image<MonoF32> =
                Image::generate(12, 12, |x, y| MonoF32::new(offset + pattern(x, y)));
            let template: Image<MonoF32> =
                Image::generate(5, 5, |x, y| MonoF32::new(offset + tpl(x, y)));
            match_template(&image, &template, NCC).unwrap()
        };
        let plain = score(0.0);
        let shifted = score(1.0e7);
        for y in 0..plain.height() {
            for x in 0..plain.width() {
                let (a, b) = (plain.pixel_at(x, y).0, shifted.pixel_at(x, y).0);
                assert!((a - b).abs() < 1e-6, "at ({x}, {y}): {a} vs {b}");
            }
        }
    }

    #[test]
    fn ncc_output_in_range() {
        // Generate a non-trivial image and template, verify all NCC values in [-1, 1]
        let image = Image::generate(10, 10, |x, y| Mono8::new((x * 7 + y * 13) as u8));
        let template = Image::generate(3, 3, |x, y| Mono8::new((x * 11 + y * 3 + 50) as u8));
        let result = match_template(&image, &template, NCC).unwrap();
        for y in 0..result.height() {
            for x in 0..result.width() {
                let score = result.pixel_at(x, y).0;
                assert!(
                    (-1.0 - 1e-6..=1.0 + 1e-6).contains(&score),
                    "NCC score {} at ({}, {}) is out of [-1, 1] range",
                    score,
                    x,
                    y
                );
            }
        }
    }

    #[test]
    fn ncc_multi_channel_rgb8() {
        let p1 = Rgb8 {
            r: Saturating(10),
            g: Saturating(20),
            b: Saturating(30),
        };
        let p2 = Rgb8 {
            r: Saturating(40),
            g: Saturating(50),
            b: Saturating(60),
        };
        let image = Image::from_vec(2, 1, vec![p1, p2]).unwrap();
        let template = Image::from_vec(2, 1, vec![p1, p2]).unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        assert!((result.pixel_at(0, 0).0 - 1.0).abs() < 1e-6);
    }

    /// The best position under `scores`, the first one on a tie.
    fn best_position(scores: &Image<MonoF32>, extremum: Extremum) -> Coordinate {
        let mut best = Coordinate::new(0, 0);
        for y in 0..scores.height() {
            for x in 0..scores.width() {
                let (score, held) = (scores.pixel_at(x, y).0, scores.pixel_at(best.x, best.y).0);
                let better = match extremum {
                    Extremum::Maximum => score > held,
                    Extremum::Minimum => score < held,
                };
                if better {
                    best = Coordinate::new(x, y);
                }
            }
        }
        best
    }

    #[test]
    fn ncc_finds_the_template_under_changed_brightness_and_contrast() {
        // The template is cut from a pattern at (2, 3); the image is the
        // same pattern at twice the contrast and 30 brighter. NCC scores
        // 1.0 there and lower everywhere else. SSD, which compares the
        // values themselves, ranks another position first.
        let pattern = |x: usize, y: usize| ((x * x * 3 + y * y * 5 + x * y * 7) % 47 + 10) as u8;
        let image = Image::generate(8, 8, |x, y| Mono8::new(2 * pattern(x, y) + 30));
        let template = Image::generate(3, 3, |x, y| Mono8::new(pattern(x + 2, y + 3)));

        let ncc = match_template(&image, &template, NCC).unwrap();
        assert!((ncc.pixel_at(2, 3).0 - 1.0).abs() < 1e-6);
        assert_eq!(best_position(&ncc, NCC::EXTREMUM), Coordinate::new(2, 3));
        // The runner-up, computed independently, is well below.
        assert!(ncc.pixel_at(3, 3).0 < 0.7);

        let ssd = match_template(&image, &template, SSD).unwrap();
        assert_ne!(best_position(&ssd, SSD::EXTREMUM), Coordinate::new(2, 3));
    }

    #[test]
    fn ncc_takes_one_mean_per_channel() {
        // A grey template against the same part under a red cast of +30.
        // Each channel about its own mean, the cast disappears and the
        // score is 1.0; one mean over all channels would score 1/3.
        let grey = |v: u8| Rgb8 {
            r: Saturating(v),
            g: Saturating(v),
            b: Saturating(v),
        };
        let red_cast = |v: u8| Rgb8 {
            r: Saturating(v + 30),
            g: Saturating(v),
            b: Saturating(v),
        };
        let template = Image::from_vec(2, 1, vec![grey(10), grey(20)]).unwrap();
        let image = Image::from_vec(2, 1, vec![red_cast(10), red_cast(20)]).unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        assert!((result.pixel_at(0, 0).0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ncc_f32_pixels() {
        let image = Image::from_vec(3, 1, vec![MonoF32(1.0), MonoF32(2.0), MonoF32(3.0)]).unwrap();
        let template = Image::from_vec(2, 1, vec![MonoF32(1.0), MonoF32(2.0)]).unwrap();
        let result = match_template(&image, &template, NCC).unwrap();
        assert!((result.pixel_at(0, 0).0 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn ncc_match_template_into_matches_allocating() {
        let image = Image::generate(6, 6, |x, y| Mono8::new((x + y * 3) as u8));
        let template = Image::generate(3, 3, |x, y| Mono8::new((x + y * 2 + 1) as u8));

        let result = match_template(&image, &template, NCC).unwrap();
        let mut result_into = Image::<MonoF32>::zero(result.width(), result.height());
        match_template_into(&image, &template, &mut result_into, NCC).unwrap();

        for y in 0..result.height() {
            for x in 0..result.width() {
                assert!(
                    (result.pixel_at(x, y).0 - result_into.pixel_at(x, y).0).abs() < 1e-6,
                    "Mismatch at ({}, {}): {} vs {}",
                    x,
                    y,
                    result.pixel_at(x, y).0,
                    result_into.pixel_at(x, y).0
                );
            }
        }
    }

    #[test]
    fn ncc_template_larger_than_image_returns_err() {
        let image = Image::fill(3, 3, Mono8::new(0));
        let template = Image::fill(5, 5, Mono8::new(0));
        let result = match_template(&image, &template, NCC);
        assert!(result.is_err());
    }
}

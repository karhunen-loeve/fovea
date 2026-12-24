//! Image-producing operations: conversion, resize, geometry, filters, morphology, and template matching.
//!
//! Start with [`convert_image`](crate::transform::convert_image) when the pixel type changes, [`resize`](crate::transform::resize) when
//! dimensions change, [`combine_images`](crate::transform::combine_images) when two same-sized images become one,
//! and the filter/convolution APIs when each output pixel depends on a
//! neighborhood.
//!
//! ## Common choices
//!
//! | Task | Start with | Important constraint |
//! |---|---|---|
//! | Convert sRGB to linear light | [`convert_image`](crate::transform::convert_image) + [`SrgbGamma`](crate::transform::SrgbGamma) | The strategy names the transfer function. |
//! | Resize by copying samples | [`resize`](crate::transform::resize) + [`NearestNeighbor`](crate::transform::NearestNeighbor) | Works for gamma-encoded pixels because no blending occurs. |
//! | Resize smoothly | [`resize`](crate::transform::resize) + [`Bilinear`](crate::transform::Bilinear) | Requires [`crate::pixel::LinearSpace`]. Linearize sRGB first. |
//! | Combine two images pixel-wise | [`combine_images`](crate::transform::combine_images) | Inputs must have the same size. |
//! | Rectify or undistort | [`remap`](crate::transform::remap), [`DestToSourceTable`](crate::transform::DestToSourceTable) | The direction is in the type; the border policy must give every pixel a value. |
//! | Apply a convolution/filter | [`convolve`](crate::transform::convolve) or named filters | Choose an explicit border policy. |
//! | Erode/dilate/median | [`map_neighborhood`](crate::transform::map_neighborhood) or morphology helpers | Use masks for active neighborhood positions. |
//!
//! ## Geometry and flips
//!
//! Pixel **positions** are rearranged without modifying pixel **values**.
//! [`flip_h`](crate::transform::flip_h), [`flip_v`](crate::transform::flip_v),
//! [`rotate_90`](crate::transform::rotate_90),
//! [`rotate_180`](crate::transform::rotate_180),
//! [`rotate_270`](crate::transform::rotate_270),
//! and [`transpose`](crate::transform::transpose) each return a fresh,
//! fully-fledged [`Image`](crate::image::Image) (or write into a caller-supplied
//! [`RasterImageMut`](crate::image::RasterImageMut)).
//! Because the operation is purely a coordinate permutation, the pixel
//! bound is only [`Copy`] — every pixel type the library defines is
//! supported (including [`crate::pixel::Srgb8`] and
//! [`crate::pixel::Indexed8`]). These are physical operations rather
//! than view wrappers, so the result is a normal image.
//!
//! ## Pixel conversion
//!
//! Apply a function to every pixel independently, potentially changing the
//! pixel type.  The workhorse here is [`convert_image`](crate::transform::convert_image)
//! (and the in-place [`convert_image_into`](crate::transform::convert_image_into)).
//! Named strategies such as [`Luminance`](crate::transform::Luminance),
//! [`SrgbGamma`](crate::transform::SrgbGamma), and
//! [`Clamp`](crate::transform::Clamp) cover the most common conversions; the
//! [`PixelMap`](crate::transform::PixelMap) wrapper lets you pass an arbitrary closure.
//!
//! ## Image arithmetic
//!
//! Combine two images of the same size pixel-wise, producing a third image.
//! [`combine_images`](crate::transform::combine_images) is the generic engine;
//! named strategies ([`PixelAdd`](crate::transform::PixelAdd),
//! [`PixelSubtract`](crate::transform::PixelSubtract),
//! [`PixelMultiply`](crate::transform::PixelMultiply),
//! [`AbsDiff`](crate::transform::AbsDiff),
//! [`Min`](crate::transform::Min),
//! [`Max`](crate::transform::Max),
//! [`LinearCombine`](crate::transform::LinearCombine),
//! [`Blend`](crate::transform::Blend),
//! [`Magnitude`](crate::transform::Magnitude),
//! [`MagnitudeHypot`](crate::transform::MagnitudeHypot),
//! [`Direction`](crate::transform::Direction)) cover everyday arithmetic.
//! The gradient-fusion helpers [`gradient_magnitude`](crate::transform::gradient_magnitude)
//! and [`gradient_direction`](crate::transform::gradient_direction) wrap
//! [`Magnitude`](crate::transform::Magnitude) and
//! [`Direction`](crate::transform::Direction) for edge pipelines, and
//! [`non_maximum_suppression`](crate::transform::non_maximum_suppression)
//! thins the resulting ridge.
//! Thin free-function wrappers ([`add`](crate::transform::add),
//! [`subtract`](crate::transform::subtract),
//! [`abs_diff`](crate::transform::abs_diff),
//! [`image_min`](crate::transform::image_min),
//! [`image_max`](crate::transform::image_max)) are provided as
//! discoverability shortcuts.
//!
//! ## Pyramids
//!
//! [`pyr_down`](crate::transform::pyr_down) blurs with the pinned binomial
//! 5×5 kernel and decimates by 2;
//! [`pyr_up`](crate::transform::pyr_up) zero-inserts and interpolates back
//! to an explicit target size. The
//! [`Gaussian`](crate::transform::Gaussian) strategy composes `pyr_down`
//! into a [`Pyramid`](crate::image::Pyramid) via the
//! [`PyramidMethod`](crate::transform::PyramidMethod) trait.
//!
//! ## Demosaicing
//!
//! [`demosaic`](crate::transform::demosaic) turns a raw
//! [Bayer mosaic](crate::pixel::bayer) into RGB at the depth the sensor
//! sampled, with [`BayerBilinear`](crate::transform::BayerBilinear) as the
//! reference algorithm and
//! [`MalvarHeCutler`](crate::transform::MalvarHeCutler) as the quality path.
//! [`white_balance`](crate::transform::white_balance) applies per-colour
//! [`BayerGains`](crate::transform::BayerGains) to the mosaic first — the
//! industrial order, and the one that matters for a gradient-corrected
//! algorithm. Unlike the other neighbourhood operations these take **no
//! border policy**: reflection without edge duplication is the only
//! treatment that preserves a CFA sample's colour, so it is pinned into the
//! contract.
//!
//! ## Neighbourhood transforms
//!
//! Each output pixel is computed from a window of input pixels centred at
//! that position.  Two complementary primitives are provided:
//!
//! * **[`fold_neighborhood`](crate::transform::fold_neighborhood)** — fixed,
//!   weighted aggregation (convolution, separable filters, …).
//!   The [`FoldOp`](crate::transform::FoldOp) trait +
//!   [`ClosureFold`](crate::transform::ClosureFold) wrapper
//!   give a zero-overhead, monomorphised hot path.
//!
//! * **[`map_neighborhood`](crate::transform::map_neighborhood)** — non-linear,
//!   data-dependent transforms (erosion/dilation, median, bilateral, …).
//!   The [`MapOp`](crate::transform::MapOp) trait +
//!   [`ClosureMap`](crate::transform::ClosureMap) wrapper follow the same
//!   design; a boolean [`Mask`](crate::image::Mask) selects which neighbours
//!   are active.
//!
//! Both engines use an interior/boundary split: the interior pixels are
//! processed with fast direct indexing; only the thin boundary strip goes
//! through the [`crate::border::BorderPolicy`] accessor.

mod combine;
mod convert;
mod convolve;
mod convolve_separable;
mod demosaic;
mod filters;
mod fold;
mod geometry;
mod interpolate;
mod map_neighborhood;
mod morphology;
mod pad;
mod pyramid;
mod remap;
mod resize;
mod template_match;

pub use crate::pixel::blend;
pub use combine::{
    AbsDiff, Blend, ClosureCombine, CombinePixels, ComplexMultiply, Direction, DirectionChannel,
    FromParts, LinearCombine, Magnitude, MagnitudeChannel, MagnitudeHypot, Max, Min, PixelAdd,
    PixelMultiply, PixelSubtract, abs_diff, add, combine_images, combine_images_fn,
    combine_images_fn_into, combine_images_into, image_max, image_min, subtract,
};
pub use convert::{
    AddAlpha, BayerToMono, BinaryMask, BinaryThreshold, BinaryThresholdInv, BrightnessContrast,
    Broadcast, Bt601, Bt709, ChannelLut, Clamp, ColorSwap, ComplexMagnitude, ComplexPhase,
    ConvertPixel, ConvertPixelExt, Depalettize, FullRange, ImaginaryPart, Invert, Luminance,
    LuminanceStandard, Lut, Narrow, PixelMap, RealPart, SrgbGamma, Then, ToZeroThreshold,
    ToZeroThresholdInv, TruncateThreshold, convert_image, convert_image_into,
};
pub use convolve::{convolve, convolve_into, correlate, correlate_into};
pub use convolve_separable::{SeparableScratch, convolve_separable, convolve_separable_into};
pub use demosaic::{
    BayerBilinear, BayerGains, DemosaicMethod, MalvarHeCutler, demosaic, demosaic_into,
    white_balance, white_balance_into,
};
pub use filters::{
    DEFAULT_TRUNCATE, box_blur_3x3, box_blur_5x5, emboss, gaussian_blur, gaussian_blur_3x3,
    gaussian_blur_5x5, gaussian_blur_into, gradient_direction, gradient_magnitude, laplacian,
    laplacian_8, non_maximum_suppression, prewitt_x, prewitt_y, scharr_x, scharr_y, sharpen,
    sobel_x, sobel_y,
};
pub(crate) use filters::{
    nms_sector, nms_sector_from_gradient, non_maximum_suppression_from_gradients,
};
pub use fold::{
    ClosureFold, FoldItem, FoldOp, fold_neighborhood, fold_neighborhood_fn,
    fold_neighborhood_fn_into, fold_neighborhood_into,
};
pub use geometry::{
    flip_h, flip_h_into, flip_v, flip_v_into, rotate_90, rotate_90_into, rotate_180,
    rotate_180_into, rotate_270, rotate_270_into, transpose, transpose_into,
};
pub use interpolate::{
    Antialiased, Bilinear, CatmullRom, InterpolationKernel, KeysBicubic, Lanczos, Lanczos2,
    Lanczos3, MAX_SAMPLE_RADIUS,
};
pub use map_neighborhood::{
    ClosureMap, MapItem, MapOp, map_neighborhood, map_neighborhood_fn, map_neighborhood_fn_into,
    map_neighborhood_into,
};
pub use morphology::{
    black_hat, closing, closing_into, dilate, dilate_into, erode, erode_into, median_filter,
    morphological_gradient, opening, opening_into, top_hat,
};
pub use pad::{Margins, PadError, PadGeometry, pad};
pub use pyramid::{Gaussian, PyramidMethod, ScaledGaussian, pyr_down, pyr_up};
pub use remap::{DestToSourceTable, RemapMethod, remap};
pub use resize::{NearestNeighbor, ResizeMethod, resize, resize_into};
pub use template_match::{
    MatchMethod, NCC, SAD, SSD, ScorePolarity, TemplateMatchError, match_template,
    match_template_into,
};

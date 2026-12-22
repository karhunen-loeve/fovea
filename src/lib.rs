#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs)]
#![warn(unreachable_pub)]
#![deny(rustdoc::broken_intra_doc_links)]

//! ## docs.rs guide pages
//!
//! The crate root above is the quick evaluation path. For task-oriented docs,
//! use the documentation-only [`guide`] module on docs.rs:
//!
//! - [`guide`] — first working examples and the core pipeline shape
//! - [`guide::faq`] — common questions about images, pixels, conversions, ROIs, and large images
//! - [`guide::pixel_types`] — how to choose the right pixel type
//! - [`guide::pixel_conversions`] — conversion strategies, common paths, and `.then()` combinator
//! - [`guide::camera_buffers`] — raw bytes, camera SDK buffers, and byte layout
//! - [`guide::large_images`] — slices, rows, tiles, sliding windows, and parallel runtimes
//! - [`guide::numerics`]: which bits are stable, how accuracy is documented, and tie rules
//! - [`guide::scales_of_measurement`]: which pixel values may be averaged, ordered or only compared

extern crate self as fovea;

mod angle;
mod common;
mod internal;

/// The crate's error type and the payload of its parameter errors.
///
/// [`Error`] is also re-exported at the crate root, where most code names
/// it. This module holds what [`Error::InvalidParameter`] carries: a
/// [`ParameterError`](error::ParameterError) with the rejected parameter's
/// name, the [`Requirement`](error::Requirement) it broke and the
/// [`Value`](error::Value) it received.
pub mod error;

/// Image types, views, and containers.
///
/// This module contains all image-related types:
/// - [`Image`](image::Image), [`ImageRef`](image::ImageRef), [`ImageRefMut`](image::ImageRefMut) — owned and borrowed images
/// - [`ImageArray`](image::ImageArray) — compile-time sized images
/// - [`ImageView`](image::ImageView), [`ImageViewMut`](image::ImageViewMut) — trait-based access
/// - [`ContiguousImage`](image::ContiguousImage), [`PlainImage`](image::PlainImage), [`PlainImageMut`](image::PlainImageMut) — progressive trait layers
/// - [`SubView`](image::SubView), [`SubViewMut`](image::SubViewMut) — region-of-interest access
/// - [`Neighborhood`](image::Neighborhood), [`Kernel`](image::Kernel) — kernel/mask types
/// - [`ImagePlanes`](image::ImagePlanes) — planar image representation
/// - [`Pyramid`](image::Pyramid), [`LevelChain`](image::LevelChain), [`Dyadic`](image::Dyadic), [`PyramidLevel`](image::PyramidLevel), [`PlacedImage`](image::PlacedImage), [`ScaledImage`](image::ScaledImage) — multi-resolution pyramids, their containers and their level types
/// - [`zip_pixels`](image::zip_pixels) — pixel-pair iteration
pub mod image;

/// Border policies for out-of-bounds pixel access in neighborhood operations.
///
/// Start with [`Clamp`](border::Clamp) for ordinary image filtering,
/// [`Skip`](border::Skip) for valid-only convolution, and
/// [`Constant`](border::Constant) when the outside of the image should have a
/// known value. These policies are used by neighborhood transforms such as
/// convolution, filters, and morphology.
pub mod border {
    #[doc(inline)]
    pub use crate::image::border::{
        BorderPolicy, Clamp, Constant, FullFrameBorder, Mirror, Skip, Wrap, compute_interior_region,
    };
}

pub use fovea_derive::ChannelwiseMath;
pub use fovea_derive::HomogeneousPixel;
pub use fovea_derive::LinearPixel;
pub use fovea_derive::PlainPixel;
pub use fovea_derive::ZeroablePixel;

/// Pixel types and the traits that make image operations type-safe.
///
/// Start with [`pixel::Srgb8`] (gamma-encoded display/file data),
/// [`pixel::RgbF32`] (linear-light float), or [`pixel::Mono8`] (grayscale).
/// For raw single-sensor colour data, see [`pixel::bayer`].
/// For choosing between types, see [`guide::pixel_types`].
/// For conversion strategies and common paths, see [`guide::pixel_conversions`].
pub mod pixel;

/// Image-producing operations: conversion, resize, geometry, filters, morphology.
///
/// Start with [`transform::convert_image`] when the pixel type changes,
/// [`transform::resize`] when dimensions change, and the filter or
/// convolution APIs when each output pixel depends on a neighborhood.
pub mod transform;

/// Image analysis operations (histograms, statistics, descriptors).
///
/// Distinguished from [`transform`] by output: analysis operations produce
/// data *about* an image (counts, scalars, descriptors), not new images.
pub mod analyze;

/// Feature detection: the detectors, plus the keypoint types they produce
/// and descriptors consume.
///
/// Start with [`features::detect::detect_corners`] and a response strategy
/// ([`features::detect::Harris`], [`features::detect::ShiTomasi`]) to find
/// corners from the gradient, or with [`features::detect::fast`] and a
/// [`features::detect::SegmentTest`] to find them from raw intensities on a
/// ring; and with [`features::Corner`] /
/// [`features::ScaleKeypoint`] to understand what comes back — both families
/// produce the same type and share the same peak stage. Consumers
/// bind the minimum capability they need — [`features::HasPosition`],
/// [`features::HasResponse`], [`features::HasScale`],
/// [`features::HasOrientation`] — instead of accepting one struct with
/// conditionally-valid fields.
pub mod features;

/// Drawing primitives that burn annotations into image pixels.
///
/// Start with the free functions — [`draw::draw_line`], [`draw::draw_rect`],
/// [`draw::draw_circle`], [`draw::draw_polyline`],
/// [`draw::draw_crosshair`] — to annotate a cloned image for archiving or
/// review. The shape structs ([`draw::Line`], [`draw::Rect`],
/// [`draw::Circle`], [`draw::Polyline`], [`draw::Crosshair`]) and the
/// [`draw::Drawable`] trait carry the same operations as storable values,
/// and `Drawable` is the extension point for custom markers.
/// [`draw::draw_text`] labels them in a [`draw::BitmapFont`], measured
/// beforehand with [`draw::BitmapFont::text_size`].
pub mod draw;

/// Units, positions and mappings of the plane: pixels to millimetres.
///
/// Start with [`Point`](geometry::Point) and a unit such as
/// [`Millimeter`](geometry::Millimeter), and with a calibration such as
/// [`UniformScale`](geometry::UniformScale) or
/// [`AxisScale`](geometry::AxisScale). The class of a mapping decides which
/// objects it converts: points under every mapping, vectors under the
/// [`AffineMap`](geometry::AffineMap)s, lengths only under the
/// [`ConformalMap`](geometry::ConformalMap)s. The elements a fit returns,
/// [`Line`](geometry::Line), [`Segment`](geometry::Segment),
/// [`Circle`](geometry::Circle) and [`Ellipse`](geometry::Ellipse), live
/// here with their relations: distances, nearest points, the angle between
/// two lines and where they meet.
pub mod geometry;

/// Measurement tools: the caliper, which finds edges and edge pairs along a
/// path to a fraction of a pixel, and the fits of lines, circles and
/// ellipses with their residuals.
///
/// Start with [`Caliper`](measure::Caliper) and
/// [`profile`](measure::profile), then
/// [`Profile::edges`](measure::Profile::edges) and
/// [`Edges::pairs`](measure::Edges::pairs); fit the points with
/// [`fit`](measure::fit). Results are positions and lengths in
/// pixels, which a calibration from [`geometry`] converts.
pub mod measure;

/// The frequency domain: the discrete Fourier transform of an image and
/// its spectrum.
///
/// Start with [`dft`](frequency::dft) and a method such as
/// [`Radix2`](frequency::Radix2) or [`Auto`](frequency::Auto); the
/// [`Spectrum`](frequency::Spectrum) it returns goes back to an image
/// with [`Spectrum::inverse`](frequency::Spectrum::inverse). A spectrum
/// is not an image, so image operations do not apply to it.
pub mod frequency;

#[cfg(doc)]
pub mod guide;

// ── Core vocabulary types (module-agnostic, kept at root) ────────────────────
pub use angle::{Angle, DynFold, Fold, Isotropic, Period, Unwrapped, Wraps};
pub use common::{
    Coordinate, Extremum, OddWindowSide, Offset, PixelDistance, Rectangle, Sigma, SignedCoordinate,
    Size, Stride, Tolerance,
};
pub use error::Error;
pub use geometry::{
    Circle, Ellipse, IdealPixels, Length, Line, Meter, Micrometer, Millimeter, Pixels, Point,
    Segment, SpectrumPixels,
};

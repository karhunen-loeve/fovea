# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking: one angle type, with its period in the type.**
  `Angle<P = Unwrapped>` replaces `Angle`, `Orientation` and
  `AxialOrientation`. The parameter says after which turn the angle is the
  same again: `Unwrapped` never (an amount of turn), `Fold<1>` after a full
  turn (a direction), `Fold<2>` after half a turn (an axis), `Fold<4>` and
  `Fold<6>` after a quarter and a sixth (a square, a hexagon), `DynFold`
  after a turn known at run time, and `Isotropic` after every turn (a
  disk, which carries no number). `Period` and `Wraps` are the two sealed
  traits behind it. Plain `Angle` means what it did, so code that only
  used `Angle` builds unchanged.

  How to migrate:

  | Before | After |
  |---|---|
  | `Orientation` | `Angle<Fold<1>>` |
  | `AxialOrientation` | `Angle<Fold<2>>` |
  | `Orientation::from_radians(r)` | `Angle::<Fold<1>>::wrap_radians(r)` |
  | `AxialOrientation::from_radians(r)` | `Angle::<Fold<2>>::wrap_radians(r)` |
  | `Orientation::from_atan2(y, x)` | `Angle::from_atan2(y, x)` |
  | `AxialOrientation::from_half_atan2(y, x)` | `Angle::from_half_atan2(y, x)` |
  | `orientation.to_axial()` | `direction.to_fold::<2>()` |

  What else changes with it:

  - **Every angle is `f64`.** `Orientation` was `f32`; `from_atan2`,
    `radians()` and `degrees()` of a direction now take and return `f64`,
    and so does `HasOrientation::orientation`.
  - **The canonical ranges are unchanged**, `(−π, π]` for a direction and
    `(−π/2, π/2]` for an axis, and the same rule holds for every fold:
    centred on zero, the upper end included.
  - **Conversions run towards more symmetry only.** `to_fold::<M>()`
    needs `M` to be a multiple of the angle's fold; anything else does not
    build. There is no `From` between periods.
  - **A parameter error names `"angle"`** where it named `"orientation"`
    or `"axis orientation"`.
  - The types are no longer `#[repr(transparent)]` over a float.

- **Breaking: a function's error type lists only what that function can
  report.** Until now every fallible function returned `fovea::Error`,
  whose variants cover the whole crate, so a signature did not say which
  failures to expect. Now it does:

  ```text
  // before
  pub fn resize(..) -> Result<Image<..>, Error>
  pub fn fit(..)    -> Result<Fit<..>, Error>
  // after
  pub fn resize(..) -> Result<Image<..>, EmptySource>
  pub fn fit(..)    -> Result<Fit<..>, FitError>
  ```

  A function with one way to fail returns a struct with public fields: an
  `error::SizeMismatch`, `LengthMismatch`, `ChannelCountMismatch`,
  `EmptySource`, `AccumulatorOverflow`, `LabelOverflow`,
  `CaliperOutsideImage`, `UnsupportedDftSize` or `ParameterError`. Every
  constructor of a validated type (`Sigma::try_new`, `Tolerance::try_new`,
  ..) returns `ParameterError`. A function with several ways to fail
  returns the enum of its area: `measure::FitError`, `image::PyramidError`,
  `image::StridedError`, `image::PlanesError`,
  `transform::TemplateMatchError`, `transform::PadError`,
  `analyze::quality::SsimError`, `frequency::PhaseCorrelateError`,
  `geometry::UndistortError` and `draw::BitmapFontError`. These enums are
  not `#[non_exhaustive]`, so a `match` over one needs no wildcard arm.

  `fovea::Error` stays and every one of these types converts into it, so
  a function that returns `Result<_, fovea::Error>` and uses `?`
  throughout builds unchanged.

  How to migrate:

  | Code | What to do |
  |---|---|
  | `?` in a function returning `fovea::Error` or `Box<dyn Error>` | nothing |
  | a closure or a `collect` whose error type is written as `fovea::Error` | name the function's own type, or convert with `.map_err(fovea::Error::from)` |
  | `match` on the result of one call | match the function's own type: `Err(EmptySource { target })` where it was `Err(Error::EmptySource { target })` |
  | `match` on a `fovea::Error` | nine variants now wrap a struct: `Error::SizeMismatch(SizeMismatch { expected, actual })` where it was `Error::SizeMismatch { expected, actual }`; the same for `LengthMismatch`, `ChannelCountMismatch`, `EmptySource`, `AccumulatorOverflow`, `LabelOverflow`, `DidNotConverge`, `CaliperOutsideImage` and `UnsupportedDftSize` |

  A failure prints the same text as before, whichever of the types holds
  it. The one difference that was there already: a bare `ParameterError`
  prints without the leading `invalid parameter:` that `fovea::Error`
  puts in front of it.

- **Breaking: an output shape that does not fit the pixel type no longer
  builds.** `histogram()` and `image_statistics()` let the caller choose
  the shape of the result. A single `Histogram` requested from an image
  with three channels, or an array of the wrong length, used to compile
  and panic when run. Both are compile errors now, for `histogram()` and
  for the array shape of `image_statistics()`:

  ```text
  let h: [Histogram<NaturalBins, _>; 4] = histogram(&rgb_image, &NaturalBins)?;
  // error[E0271]: expected an array with a size of 4, found one with a size of 3
  ```

  Calls whose shape fits build unchanged. What changes for implementors:
  `HistogramOutput<S, V>` is now `HistogramOutput<S, P>`, with the pixel
  type where the channel type was, and its `collect` no longer takes the
  channel count. `SingleChannel` gained the supertrait bound
  `HomogeneousPixel<Channels = [Self::Channel; 1]>`; the trait is sealed,
  so no implementation outside the crate is affected.

- **Breaking: `image_moments` requires `LinearSpace`.** A moment sums
  pixel values over positions, which is only meaningful for values
  proportional to light. Every `Mono` and Bayer type has the marker, so
  this rejects no pixel type that `image_moments` accepted in v0.6.0; it
  keeps the sRGB grey types out, which are `SingleChannel` from this
  release on.

### Added

- `SrgbMono8` and `SrgbMono16` are `SingleChannel`, as every other pixel
  type with one channel already was, and `SrgbMono8` implements
  `From<u8>`. `otsu_binary_mask` and `hysteresis_threshold` therefore
  accept an sRGB grey image: a threshold compares values, and gamma
  encoding keeps their order.
- `ssim` and `ssim_map` accept an sRGB grey image. SSIM is published on
  the pixel values as stored, so on a gamma-encoded image the score is
  the one the paper defines. The score depends on the encoding: compare
  scores only where the encoding is the same.
- The single-record shape of `image_statistics()`, `ChannelStatistics<C>`,
  is accepted for every pixel type with one channel. It was limited to
  `SingleChannel` types, which left out `SrgbMono8`.
- `Angle::wrap_degrees`, `Angle::to_unwrapped` (the canonical
  representative as an amount of turn), `Angle::period`,
  `Angle::to_dyn_fold`, `Angle::try_to_fold` for a fold count known at run
  time, and `Angle::isotropic`.

## [0.6.0] — 2026-10-30

### Added

- **Images carry their space.** `ImageView::Space` names the space an
  image's grid lies in, bounded by the new open marker trait
  `geometry::PixelSpace` for spaces measured in pixels: `Pixels`, the
  image as the camera delivered it, and the new `IdealPixels`, the ideal
  image of a lens model, where straight lines are straight. Both are at
  the crate root. `Image<T, S = Pixels>`, `ImageRef`, `ImageRefMut`,
  `ImageArray`, `BinaryImage` and the other image types carry it with
  `Pixels` as the default, so `Image<Mono8>` means what it did. Every
  constructor builds in `Pixels`; every operation passes its input's
  space through, a filter, a resize or a region of interest alike, and a
  position found on an image lies in its space. A unit of the world is no
  pixel space, and the compiler says so: "`Meter<Milli>` is not a space
  measured in pixels".
- **The named relabelling, `into_space`, `as_space` and `as_space_mut`.**
  `image.into_space::<IdealPixels>()` states that an image lies in another
  space, `ideal.as_space::<Pixels>()` borrows it so, without a copy and
  without changing a pixel: `abs_diff(&raw, &ideal.as_space::<Pixels>())`
  compares a camera image with an undistorted one where `abs_diff(&raw,
  &ideal)` does not compile. `ImageRef`, `ImageRefMut` and `ImageArray`
  have `into_space` too.
- **`pixel::ChannelwiseMath`, a marker for pixels whose channels are
  quantities.** It states that every channel is a scalar quantity on its own,
  so a scalar operation applied per channel means something.
  `HomogeneousPixel` keeps its old promise, which was only ever about layout:
  every channel has the same type, stored as an array. Implemented by the
  `Mono`, `MonoA`, `Rgb`, `Rgba`, `Bgr` and `Bgra` families (integer and
  float), the `Srgb` family, the twenty Bayer types and the bare integer
  pixels (`u8` to `i64`). **Not** implemented by `Label32` and `Indexed8`,
  whose values are identifiers rather than quantities. The trait is safe to
  implement: a wrong claim gives meaningless numbers, not undefined
  behaviour.
- `#[derive(ChannelwiseMath)]`, re-exported at the crate root beside the
  other pixel derives. It is deliberately not implied by
  `#[derive(HomogeneousPixel)]`.
- `Coordinate::step(Offset) -> SignedCoordinate`, the total sibling of
  `Coordinate::checked_add`, and `SignedCoordinate::step` and
  `SignedCoordinate::within(Size) -> Option<Coordinate>`, which is the whole
  bounds check in one place.
- **`fovea::error`, a public module for what a parameter error carries.**
  `ParameterError` holds the rejected parameter's name, the `Requirement` it
  broke (`Finite`, `FinitePositive`, `FiniteNonNegative`, `Odd`,
  `AtLeast(n)`, `AtMost(n)`, `InRange`, `OpenInterval`, `Ordered`,
  `StrictlyOrdered`) and the `Value` it received, plus an `index` for one
  element of several, such as the channel of a `Clamp`. Equality compares
  floats by bit pattern, so an error carrying NaN equals itself and
  `assert_eq!` works on it. `Requirement` and `Value` are
  `#[non_exhaustive]`, so a new rule is not a breaking change.
  `fovea::Error` stays at the crate root.
- **Breaking:** `Error::WindowLargerThanImage { window, image }`, returned
  by `ssim` and `ssim_map` when no position has the whole window inside
  the image. `Error` gained a variant, so an exhaustive `match` on it needs
  an arm.
- **Complex pixels, `pixel::ComplexF32` and `pixel::ComplexF64`.** One
  complex value `re + im·i` per pixel, laid out as two floats with `re`
  first. `*` between two of them is the complex product, so `PixelMultiply`
  multiplies complex images as complex numbers; `+`, `-`, negation and
  multiplication by a real scalar work on both parts. Methods `magnitude`,
  `phase`, `conjugate` and `norm_sqr`. They are `HomogeneousPixel`, so
  `ImagePlanes` splits a complex image into its two planes, and
  `LinearSpace`, so blurring, resizing and blending work. They are **not**
  `ChannelwiseMath`, `WhiteChannel` or `PartialOrd`: a per-part maximum,
  difference, threshold or gradient magnitude of a complex image does not
  compile, because it depends on where the real axis lies.
- Four conversion strategies from a complex image to a real one,
  `RealPart`, `ImaginaryPart`, `ComplexMagnitude` and `ComplexPhase`
  (`ComplexF32` to `MonoF32`, `ComplexF64` to `MonoF64`), and the combiner
  `FromParts`, which builds a complex image from a real and an imaginary one
  through `combine_images`. `ComplexMultiply` names the complex product of
  two complex images.
- **Interpolation kernels, `transform::InterpolationKernel`.** A kernel is a
  one-dimensional weight function with a compile-time `RADIUS`, applied
  separably. Shipped: `Bilinear` (now also a kernel), `CatmullRom` (Keys'
  cubic with `a = −0.5`, Pillow's bicubic), `KeysBicubic` with a chosen `a`
  (`keys_bicubic!(-0.75)` is OpenCV's bicubic; any finite `a` is valid),
  and `Lanczos<A>` with `Lanczos2` and `Lanczos3`, both a type and a value.
  There is deliberately no bare `Bicubic`, because libraries disagree on its
  coefficient. The trait is open: a kernel of your own works with resize and
  sampling.
- **Bicubic and Lanczos resize.** Every kernel is a `ResizeMethod`:
  `resize(&img, size, Lanczos3)`. A bare kernel interpolates at a fixed
  width. `Antialiased(kernel)` widens it by the shrink factor, so shrinking
  by more than about two averages the source instead of aliasing fine
  detail into false patterns; when enlarging it equals the bare kernel.
- **Point sampling, `analyze::sampling::sample`.** The value at a sub-pixel
  position, `sample(&img, Point::new(x, y), kernel, &border)`, as the
  pixel type's accumulator so the fraction survives. The position is a
  `Point` in the image's space. The border policy has
  no default: `Skip` returns `None` when the kernel's taps leave the image,
  the other policies always answer. Positions follow the pixel-centre
  convention, `(0.0, 0.0)` being the centre of pixel `(0, 0)`. Kernels up to
  `MAX_SAMPLE_RADIUS` (8) taps a side; a wider one fails to build.
- **Units and positions of the plane, `fovea::geometry`.** `Point<U>`,
  `Vector<U>` and `Length<U>` carry their unit of length in the type:
  `Pixels`, or a metre with a prefix, `Meter<P>`, with `Millimeter`,
  `Micrometer` and a bare `Meter`. Mixing units does not compile, the sum
  of two points does not compile (their difference is a `Vector`), and a
  prefix changes through an explicit `convert`, which multiplies or
  divides by an exact power of ten. `Point`, `Length` and the unit markers
  are also at the crate root.
- **Calibrations as mappings of the plane.** `UniformScale` (square
  pixels), `AxisScale` (a factor per axis, for line-scan cameras and binned
  sensors), `Similarity` (a camera at an angle) and `Affine`, each from one
  unit to another, with an optional translation and reflections allowed:
  `axis_scale!(0.02, -0.02)` maps an image's y-down frame to a y-up machine
  frame. Each stores its inverse, computed and checked at construction
  under one scale-invariant criterion, shared by every class and the
  homography: the matrix normalized by its largest entry must have a
  determinant of at least 10⁻¹² in magnitude, and the inverse's largest
  coefficient must be normal. The same mapping therefore gets the same
  verdict on every path, `Affine::from` of a valid member is always a
  valid `Affine`, and the reflection question is answered on the
  normalized matrix, so it survives a determinant that would underflow.
  The class decides what a mapping converts: every `PlaneMap` converts
  points, every `AffineMap` also displacements and their lengths
  (`length_of`), and only a `ConformalMap`, the uniform scale and the
  similarity, converts a length without a direction, so a radius cannot
  pass through an axis scale. `map_line`, `map_circle`, `map_ellipse`
  and `Fit::map` return `Option`: `None` where the image of the element
  would break the element's own certificate, a radius or axis beyond
  `f64` or underflowed to zero, instead of a `Circle` carrying a value
  `Circle::try_new` rejects. The unvalidated carriers (`Point`,
  `Vector`, `Length`, `Segment`) map totally, and `map_ellipse` computes
  its axes normalized by the largest component, so axes near the ends of
  the `f64` range map exactly like ordinary ones. `AffineMap` and `ConformalMap` are sealed,
  since conversions such as `Fit::map` rely on what they certify; an
  affine calibration of one's own is an `Affine` value, and `PlaneMap`
  stays open for other models. `uniform_scale!` and `axis_scale!` are
  literals checked at compile time.
- `error::Requirement::FiniteNonZero`, for a factor or a determinant that
  must not be zero.
- **`Angle`, an amount of turn in `f64`**, at the crate root. Built by
  `Angle::from_radians` or `Angle::from_degrees`, which reject a value
  that is not finite, and not wrapped: three quarter turns stay three
  quarter turns. It is the rotation of `Similarity::try_linear` and
  `try_new`, the start and the sweep of `Caliper::try_arc`, and what
  `Line::angle_to` returns, so a scale and an angle cannot change places
  and the unit is written at the call site. `Orientation` and
  `AxialOrientation` keep directions and axes, and gain `degrees()`
  beside `radians()`.
- `Vector::normalized`, the vector of length one in the same direction,
  `None` for a zero or non-finite vector.
- `Vector::from_polar(length, angle)`, the vector of polar coordinates:
  `length` along the direction `angle` from the `+x` axis. The length
  carries the unit, the `Angle` none, and the components are Cartesian
  the moment it is built, as every `Vector`'s are.
- **The caliper, `fovea::measure`.** A `Caliper` describes where to
  measure: a segment or an arc, a width to average across and a sampling
  step, with no default for either. `profile(&img, &caliper, kernel,
  &border)` reads the averaged intensities along it from a single-channel
  image. `Profile::edges(polarity, sigma, min_contrast)` returns every edge
  of the polarity (`DarkToLight`, `LightToDark`, `Either`) whose contrast
  reaches `min_contrast!`: the profile is differentiated with a derivative
  of a Gaussian of the given σ, the contrast of an ideal step is its
  height, and the position is the centroid of the derivative's lobe, which
  stays within about 0.001 px of a sub-pixel edge at σ = 1 px where the
  vertex of a parabola would be pulled up to 0.05 px towards a pixel
  boundary. That figure holds for an edge with no other edge of either
  polarity within about 7σ and no more blur than σ: the two sides of a bar
  or a gap narrower than 7σ push each other outward (a bar of 4σ measures
  about 0.23σ too wide), so choose σ at most W/7 for a pair of width W, and
  an edge blurrier than σ locks towards the samples (up to 0.04 px for a
  blur of 2 px at σ = 1 px). `Edges` offers the named selections `first`, `last`,
  `strongest` and `nearest_to`, and `pairs(first, rule)` forms edge pairs
  by a rule the caller names, `Neighbors` or `StrongestOfRun`, or one of
  their own through the `PairRule` trait. A pair's `width` is measured
  along the path, the arc length on an arc. The caliper, its profile and
  its edges lie in the space of the image they are read from: a caliper's
  constructors take the space of their points, `profile` requires the
  image's, and an edge on an image remapped through a lens model is in
  `IdealPixels`. A caliper whose space nothing pins is written
  `let cal: Caliper = ...`, the default `Pixels`. `Edge` has private
  fields, read through `position()`, `along()` and `contrast()` and built
  by the total `Edge::new(position, along, contrast)`, so an edge can carry
  more later without a breaking change; `EdgePair` keeps its public
  fields. `PairRule::pairs` is generic over the space.
- **Breaking:** `Error::CaliperOutsideImage { sample }`, returned by
  `profile` under `Skip` when the caliper's footprint leaves the image.
  `Error` gained a variant, so an exhaustive `match` on it needs an arm.
- **Geometric elements, `Line`, `Segment`, `Circle` and `Ellipse`.** In
  `fovea::geometry` and at the crate root, each in the unit of its points.
  A `Line` is infinite and has a direction of unit length; a `Segment` is
  two points; a `Circle` has a finite positive radius; an `Ellipse` has
  semi-axes with `semi_major >= semi_minor > 0` and the orientation of its
  major axis as an `AxialOrientation`. Constructors report an invalid value
  through their `Result`; semi-axes in the wrong order are an error, not a
  swap. They convert by the class of the mapping: `AffineMap` gained
  `map_line`, `map_segment` and `map_ellipse`, and `ConformalMap` gained
  `map_circle`, so a circle does not pass through an axis scale, where it
  becomes an ellipse. The sealed trait `Element` names an element's unit.
  `draw::Line` and `draw::Circle` keep their names and meaning: they paint
  pixels.
- **Geometric fits, `measure::fit`.** `fit(&points, estimator,
  outliers)` fits a line by `TotalLeastSquares`, a circle by `Taubin` or an
  ellipse by `Fitzgibbon` (the direct least squares method, in Halíř and
  Flusser's stable form), with the outlier rule written out: `AllPoints`,
  `Huber` or `Tukey`, whose threshold is a length in the unit of the
  points (`tukey!(0.5)`, `huber!(0.5)`, or `try_new` for a computed value),
  so a threshold in pixels does not compile against points in millimetres.
  Tukey starts from Huber's result, and must keep a majority: a Tukey fit
  that uses no more than half of the points is `TooFewPoints`, since its
  threshold then lies below the noise and the RMS over the few points kept
  would flatter a poor element. For data whose outliers are the majority,
  the documentation points to a consensus method such as RANSAC, which
  fovea does not provide. The returned `Fit` carries the element
  and its residuals as exact geometric distances, the ellipse's included:
  `rms_residual` over the points that shaped the element, `max_residual`
  and `peak_to_valley` (the form deviation, furthest point outside plus
  furthest inside) over all points, so a chip that Tukey rejects still
  shows where the part is judged; and `used_count` and `outlier_count`. A
  fitted line points from its first input point towards its last, and
  `extent()` is the segment its points cover. `Fit::map` converts a fit and
  its residuals through a `ConformalMap`; under any other calibration the
  points convert first. Each estimator has `MIN_POINTS` (2, 3, 5).
- **Breaking:** `Error::TooFewPoints { required, actual }` and
  `Error::DegeneratePoints`, returned by `fit`. `Error` gained two
  variants, so an exhaustive `match` on it needs two arms.
- **Geometric relations, as methods on the elements.** `distance(p)` and
  `closest_point(p)` on `Line`, `Segment`, `Circle` and `Ellipse`, exact
  for the ellipse. Where the nearest point is not unique, a stated rule
  picks it: at a circle's centre the point in the `+y` direction, on an
  ellipse the one on the positive side of its minor axis, which at the
  centre is the end of the minor axis. `Line::angle_to` returns the signed
  `Angle` that turns one line's direction onto the other's, in
  `(−π, π]`, positive from `+x` towards `+y` (clockwise on the screen in
  an image); `Line::axis` returns the line's `AxialOrientation`, for the
  angle between two lines regardless of direction; `Line::reversed` turns
  a line round. `Line::intersection`
  returns where two lines meet, `None` for parallel lines.
  `Segment::distances_to(&line)` returns the smallest and largest
  distance of the segment from a line, so the extent of one fitted edge
  and the line of another give the width of a slot and its taper.
- **Homography and lens distortion, in `fovea::geometry`.** `Homography`,
  built from its 3×3 matrix by rows, rejects a singular matrix and stores
  its inverse; it converts points only, and none on its vanishing line.
  `CameraMatrix::try_new(FocalLength { x, y }, principal_point)` and
  `BrownConrady::try_new(camera, BrownConradyCoefficients { radial: Radial
  { k1, k2, k3 }, tangential: Tangential { p1, p2 } })`, every coefficient
  by name; `BrownConrady::from_opencv(camera, &coeffs)` takes OpenCV's
  order `(k1, k2, p1, p2[, k3])` and accepts a longer array only if every
  further coefficient is zero. As a mapping the lens sends a pixel of the
  ideal image, `IdealPixels`, to where the camera sees it, `Pixels`.
  `undistort_point` corrects a point measured on the camera image into the
  ideal image, `Point<Pixels>` to `Point<IdealPixels>`, so correcting a
  point twice does not compile. It works by Newton's method to 10⁻⁹ px, accepts only a point where the model is
  one-to-one, inside the fold where the distorted radius stops rising
  (also when it rises again further out, as with `k1 < 0 < k2`), and
  reports `Error::DidNotConverge` otherwise; OpenCV's
  default of five fixed-point steps leaves up to half a pixel in the
  corner of a strong lens.
- **Direction types and composition.** `DestToSource(map)` and
  `SourceToDest::new(map)` say which way a mapping runs; `SourceToDest`
  accepts an `Invertible` mapping (the affine family and the homography),
  not a lens model. Every `AffineMap` is
  `Invertible` through one blanket impl whose inverse is its
  `AffineMap::inverse`, so the two traits cannot name different inverses.
  Each names the space of its destination and of its
  source (`SourceLookup::Dest`, `SourceLookup::Source`), both spaces
  measured in pixels, so a remap through a calibration into world units
  does not compile. `PlaneMap::then` chains any mapping that ends in the
  ideal image with a lens model into a `Chain`, so undistorting and
  rectifying is one remap.
- **`transform::remap`** remaps an image through a direction type with a
  method and a border policy that gives every pixel a value (`Skip` does
  not compile), into an image of the given size. The image must lie in the
  lookup's source space, and the result lies in its destination space: a
  remap through a lens model returns the ideal image, in `IdealPixels`.
  The method is a `RemapMethod`, the shape of `ResizeMethod`: every
  interpolation kernel, on pixels in a linear space, or `NearestNeighbor`,
  which copies the pixel whose extent holds the position and so remaps
  masks, label images and sRGB images. The output pixel type is the
  caller's to name, as for `resize`, so an 8-bit frame can be remapped
  into `MonoF32` without rounding. `RemapMethod` is sealed; a kernel of
  one's own joins through `InterpolationKernel`.
  `DestToSourceTable::new(&lookup, size)` computes the sources once, as
  `f32` displacements from each destination pixel, carries the lookup's
  two spaces, and `table.remap(&frame, method, &border)` applies it to
  every frame.
- `error::Requirement::Zero` and `error::Requirement::OneOf`, for a
  coefficient the model does not use and for an array length.
- **Breaking:** `Error::DidNotConverge { steps }`, returned by
  `undistort_point`. `Error` gained a variant, so an exhaustive `match` on
  it needs an arm.
- **The discrete Fourier transform, `fovea::frequency`.**
  `dft(&img, method)` returns the `Spectrum<P, S>` of a `MonoF32` or
  `MonoF64` image in the space `S`, and `spectrum.inverse(method)` the
  image again, at the source's size, in the same space and with no factor
  to apply. The values are the textbook
  transform, unscaled and with the negative exponent, as numpy, OpenCV and
  FFTW compute it by default; only the half that a real image's symmetry
  leaves independent is stored, and `dft` makes the bins that a real
  image's symmetry ties together exact conjugates. A spectrum is not an
  image, so image operations do not apply to it. The method is always written out:
  `Radix2` for sides that are powers of two, returning a `Result`;
  `Bluestein` for any size; `Auto`, which picks `Radix2` or `Bluestein`
  per side and may pick faster algorithms in later releases. In the
  functions that pad anyway, `phase_correlate`, `PhaseReference` and
  `frequency::convolve`, `Auto` pads every side to a power of two and
  transforms by radix-2, faster than Bluestein at the exact size; this is
  fixed for good, since the padded size changes a phase correlation's
  result. Each method
  answers which sizes it accepts, `Radix2.accepts(size)` and
  `Radix2.next_size(size)`. Nothing is padded behind the caller's back:
  the image is transformed as one period of a periodic signal. An image
  without pixels has an empty spectrum under every method. The
  documentation describes the accuracy and promises no bound: every
  twiddle factor comes from its exact integer index, and `Bluestein`
  rounds more than `Radix2`.
- **Reading and changing a spectrum by frequency.** `FrequencyIndex`
  addresses a bin exactly; an index passed in is taken modulo the size,
  and the spectrum hands indices out in numpy's `fftfreq` range.
  `Frequency<U>` carries its unit, `Bins` or `CyclesPerPixel`, which
  convert only through a spectrum, since only it knows the size.
  `spectrum.at(index)`, `spectrum.frequency_of(index)` and
  `spectrum.convert(f)` read, each returning `None` for the spectrum of an
  image without pixels, which has no bin; `spectrum.apply(|f: Frequency<U>, bin| ...)`
  changes every bin, the unit named by the closure. `apply` visits each
  independent frequency once and keeps the symmetry of a real image:
  what it writes at `f` holds at `−f` as the conjugate, and a bin that is
  its own mirror keeps only its real part.
- **Showing a spectrum.** `spectrum.centered()` is the full spectrum as a
  complex image with the zero frequency in the middle, and
  `magnitude()`, `power()` (the squared magnitude) and `phase()` are real
  images in the same layout, of the source's real type
  `SpectrumSource::Real`, so a later complex source adds without changing
  them. All four lie in `SpectrumPixels`, a space of their own at the
  crate root: a position on a view names a frequency, so it cannot slip
  into an API that expects a position on the image, and
  `FrequencyIndex::from_centered(x, y, size)` is the step back to the bin
  a view pixel shows.
- **Filters in the frequency domain.** `spectrum.filter(&transfer)`
  multiplies every bin by the real gain of a transfer function, a value
  of the open trait `TransferFunction`: `LowPass`, `HighPass`,
  `BandPass`, `BandStop`, `Notch`, or one of the caller's own. The
  methods `low_pass`, `high_pass`, `band_pass`, `band_stop` and `notch`
  build the value and call `filter`. The shapes are `Cutoff<U>` and
  `Band<U>`, validated, with `cutoff!` and `band!` for literals (the
  word other libraries use for the frequency where the gain is a half); the
  profiles are `Ideal`, `Butterworth<N>` with the order as a const
  parameter, and `Gaussian`. Every smooth profile halves the amplitude at
  the cutoff, so exchanging one keeps the place of the edge; a band is the
  difference of two low-passes, so bands add up to the whole spectrum.
  The documentation shows the ideal profile's ringing, measured: 8.8 %
  overshoot at a step, against 3.4 % for `Butterworth::<2>`.
- **Breaking:** `Error::EmptySource { target }`, for an image without
  pixels asked to fill a result that has some; see `pad`, `resize` and
  `remap`.
- `Frequency<CyclesPerPixel>::axis()`, the axis a frequency lies on, an
  `AxialOrientation`, or `None` for the zero frequency.
- **Products of spectra.** `spectrum.multiply(&other)` and
  `spectrum.multiply_conjugate(&other)`, the cyclic convolution and
  cross-correlation of two images, return `Error::SizeMismatch` for
  spectra of images of different sizes.
- **`frequency::convolve(&img, &kernel, &border, method)`** computes what
  `transform::convolve` computes, with the same border policy and output
  region, through the DFT, for `MonoF32` and `MonoF64` images. The DFT
  method is written out; `Radix2` pads on to powers of two. Its
  documentation states the cost of the padding, the crossover against
  the direct path as measured (the direct path faster up to about
  15 × 15 on 512 × 512, this one from about 21 × 21), that one NaN spreads
  to every output pixel, and that its accuracy is relative to the whole
  image. `transform::convolve` is unchanged.
- **Phase correlation, `frequency::phase_correlate(&reference, &moving,
  radius, method)`**, the translation between two images of one size.
  `Ok(Some(found))` carries `found.shift()`, a `Vector` in the images'
  space saying where the content of `moving` lies, so a point `p` of the reference is
  at `p + shift`, and `found.peak()`, 1 for identical images. The phase
  of the cross-power spectrum is weighted by a Gaussian of a mandatory
  radius, a `CorrelationRadius` strictly between 0 and 0.2 cycles per
  pixel (`correlation_radius!(0.06)` for a literal, so a size in pixels
  written by mistake fails to build; above about 0.18 the weight is cut at
  the Nyquist frequency and the peak fit is biased even on clean images,
  so a phase correlation needs an image of at least 16 px a side), and
  its peak is located by a
  three-point Gaussian fit. Both images are windowed by Hann, and a
  second pass windows them over the part they share. The documentation
  gives the accuracy measured by radius and sharpness of the images,
  0.03 as the start for an unknown image, and a recipe to check a radius
  on one's own images. A radius not exceeding 3 frequency bins of the
  shorter side is an `Error::InvalidParameter` naming the smallest one
  allowed, images of different sizes an `Error::SizeMismatch`, and an
  image without structure or with a NaN gives `Ok(None)`. Both images
  lie in one space. `PhaseReference` prepares one reference for many
  images.
- **`transform::pad`**, which enlarges an image and fills the new pixels by
  a border policy: `pad(&img, Size::new(2048, 1024), &Mirror)?` to a target
  size with the image at the origin, or `pad(&img, Margins { left, right,
  top, bottom }, &Constant(v))?` on each side. A target smaller than the
  image is an error, never a crop. An empty image pads under `Constant`,
  whose value needs no pixel, and is an `Error::EmptySource` under the
  policies that copy from the image, as `numpy.pad` does. `Skip` has
  nothing to fill with and does not compile here.
- **Breaking:** `Error::UnsupportedDftSize { method, size }`, returned by
  `dft` and `Spectrum::inverse` under `Radix2`, and
  `Error::PadTargetTooSmall { source, target }`, returned by `pad`. `Error`
  gained two variants, so an exhaustive `match` on it needs two arms.
- **Borrowing a buffer with padded rows, `ImageRef::from_strided` and
  `ImageRefMut::from_strided`.** `from_strided(width, height, row_stride,
  data)` views a buffer whose rows sit further apart than the image is
  wide, as cameras, array libraries and GPU buffers deliver them, without a
  copy and without first viewing the buffer wider than the image. The last
  row may end without its padding. A stride smaller than the width is an
  `Error::InvalidParameter`, a buffer that ends before the last pixel an
  `Error::LengthMismatch` with the length the view needs. The mutable twin
  writes into a buffer another system owns and leaves the padding alone;
  both are safe code.
- **`image::RowStride<P>`**, the distance between rows in pixels of `P`.
  `RowStride::bytes(n)?` converts a count in bytes, as OpenCV's `step`,
  numpy's `strides` and Android's `rowStride` give it, and is an
  `Error::InvalidParameter` when `n` does not hold whole pixels;
  `RowStride::pixels(n)` takes one in pixels. The stride carries its pixel
  type, so a stride converted for `Mono8` does not compile with a buffer of
  `Mono16`.
- `Requirement::MultipleOf(n)`, the rule a byte stride that does not hold
  whole pixels breaks. `Requirement` is `#[non_exhaustive]`, so this is
  not breaking.
- **Text, `draw::Text` and `draw::draw_text`.** A label burned into the
  image next to the geometry it describes: `draw_text(&mut img, "12.5 µm",
  (8, 8), color, background, scale, &FONT_6X13)`. The text is borrowed,
  so drawing allocates nothing; `\n` starts a new line; an integer
  `scale` enlarges each glyph pixel to a block, and a scale of 0 draws
  nothing; `background: Some(bg)` paints whole cells so the text reads on
  any image. Like every shape it clips silently, and its cost follows the
  visible part whatever the scale or position. A character the font does
  not cover is drawn as its `?`.
- **Bitmap fonts, `draw::BitmapFont`, `FONT_6X13` and `FONT_10X20`.** The
  two built-in fonts are the public-domain X11 misc-fixed fonts in cells of
  6 × 13 and 10 × 20 pixels, covering printable ASCII and the printable
  half of ISO 8859-1, so `µ`, `°`, `±`, `Ø` and umlauts render as written.
  `font.text_size(text, scale)` returns the size a text covers before it
  is drawn, which is what placing a label beside a shape needs.
  `BitmapFont::try_new(cell, chars, pixels)` builds a font of your own and
  reports a zero cell, characters out of order or a table that does not
  fit as an error.

### Changed

- **Breaking:** `ImageView` gained the associated type `Space`, which an
  implementor must name; `type Space = Pixels;` keeps the old meaning.
  Generic code that returns `Image<I::Pixel>` from an `ImageView` input
  keeps compiling but returns its image in `Pixels`; write
  `Image<I::Pixel, I::Space>`. Every `_into` function requires its output
  in the input's space, and so do `ResizeMethod` and `MatchMethod`, so
  generic code that passes its own output type adds `Space = I::Space` to
  its bound. Every function that reads two images of one scene (the
  combine family, `zip_pixels`, the gradients, `non_maximum_suppression`,
  `squared_error`, `ssim`, `phase_correlate`) requires them in one space.
  `PyramidMethod::Output` takes the space, `type Output<S: PixelSpace>`;
  `IntoTilesMut` and `HasPosition` gained `Space` as well. The image
  holders `ImagePlanes`, `PlacedImage`, `ScaledImage`, `StructureTensor`
  and `Labeling` carry the space with `Pixels` as the default. A kernel,
  a neighbourhood's weights and a template carry no constraint: they are
  patterns, matched in any space. `IntegralImage` stays in `Pixels`, its
  table being one cell larger than the image on each axis.
- **Breaking:** every position the older analysis functions report is a
  `Point` in the image's space, where it was a `CoordinateF64`:
  `interpolate_peak`, `interpolate_peak_along`, `interpolate_ridge_points`,
  `interpolate_edge_points`, the centroids of `BlobMeasurements`,
  `ComponentStats`, `Contour` and `ImageMoments`, `polygon_centroid`
  (whose integer vertices carry no space, so the result takes the one it
  is used in), `Corner::at` and `ScaleKeypoint::at`, `HasPosition::position`,
  `Decimated::origin_offset`, `to_base` and `to_local`, and
  `OriginOffset::get`. `Corner`, `ScaleKeypoint`, `OriginOffset`,
  `ComponentStats`, `BlobMeasurements`, `Contour`, `ComponentContour`,
  `ContourHierarchy` and `ImageMoments` carry the space with `Pixels` as
  the default. A corner found on an ideal image is a `Corner<IdealPixels>`,
  and passing its position to `undistort_point` does not compile.
  Migration: `CoordinateF64::new(x, y)` becomes `Point::new(x, y)`; a
  corner built from literals with nothing else to pin its space is written
  `let c: Corner = Corner::new(Point::new(x, y), r);`; an implementor of
  `HasPosition` adds `type Space = Pixels;` and returns a `Point<Pixels>`.
  `ComponentStats`, `BlobMeasurements` and `ImageMoments` keep their public
  fields but can no longer be built by a struct literal.
- **Breaking:** `CoordinateF64` and its `From` bridges with `Point<Pixels>`
  are removed; `Point<Pixels>` is the sub-pixel position. There is no
  deprecated alias.
- **Breaking:** `connected_components`, `connected_components_into`,
  `connected_components_with_stats`, `connected_components_with_measurements`
  and `extract_contours` take the image as a named type parameter, so
  that their results can carry its space. A call with a turbofish names
  it with `_`: `connected_components::<Label32, Connectivity4, _>(&img)`.
- **In results:** the `Debug` output of `Image` names its space, and
  `ImageRef` is `Copy` and `Clone` for every pixel type.
- **Breaking:** `resize`, `resize_into`, `remap` and
  `DestToSourceTable::remap` return a `Result`. An image without pixels
  resized or remapped to a target that has some is an
  `Error::EmptySource`, where it panicked before; `remap` under
  `Constant` fills such a target with the constant instead. Migration:
  add `?`, or `.expect(...)` where the source cannot be empty.
  `ResizeMethod::resize_into` returns `Result<(), Error>` too, so calling
  the method directly reports the empty source as the free function does;
  an implementation outside the crate returns `Ok(())` and reports
  `Error::EmptySource` itself.
- **Breaking:** `Orientation::signed_difference` and
  `AxialOrientation::signed_difference` return an `Angle` instead of bare
  radians (`f32` and `f64`). The difference of two directions or two axes
  is an amount of turn, the quantity `Angle` carries; `Angle::abs()` gives
  its magnitude. Migration: append `.radians()` where the raw number is
  wanted, so `a.signed_difference(b).abs() < 1e-6` becomes
  `a.signed_difference(b).abs().radians() < 1e-6`; a printed
  `.to_degrees()` becomes `.degrees()`. For `Orientation` the wrap still
  runs in `f32` and the exact result is widened, so no value changes.
- **Breaking:** `Error` is `#[non_exhaustive]`. It gained eight variants
  in this release, each breaking every exhaustive `match`; from here on a
  new variant can arrive in a patch release. Migration: end a `match` on
  `Error` with a wildcard arm, `_ => ...`.
- **Breaking:** `Error::InvalidParameter` carries a `ParameterError`
  instead of a `String`. A caller or a test now asks which rule failed
  (`e.requirement()`) and with which value (`e.value()`) instead of
  searching the message. The message keeps its form, for example
  `invalid parameter: sigma must be finite and strictly positive, got -1`,
  and the literal macros `sigma!`, `pixel_distance!`, `tolerance!`,
  `window!`, `harris!` and `peak!` fail to build with the same wording that
  `try_new` reports at run time. `Error` no longer allocates. **Migration:**
  match `Error::InvalidParameter(e)` and read `e.requirement()`,
  `e.value()` or `e.index()`; code that needs the text calls
  `e.to_string()`.
- **Breaking:** `Error::InvalidBinningStrategy` is gone. `LinearBins`,
  `CustomBins` and every other `BinningStrategy` report an invalid
  configuration as `Error::InvalidParameter`, and so does `histogram`,
  which calls `validate`.
  **Migration:** match `InvalidParameter` instead; a custom strategy's
  `validate` returns `Err(ParameterError::new(name, requirement, value).into())`.
- **Breaking:** `ssim` and `ssim_map` report a window larger than the image
  as `Error::WindowLargerThanImage` instead of `InvalidParameter`, because
  the failure is a relation between the parameters and the image, like
  `TemplateTooLarge`.
- **Breaking:** `Luminance` takes the colour standard whose weights it uses,
  as a value: `Luminance(Bt709)` or `Luminance(Bt601)`. A bare `Luminance`
  no longer compiles, so no conversion to grey picks a standard silently.
  Until now every `Luminance` used the BT.601 weights `0.299, 0.587, 0.114`
  on linear light, where they give the luminance of no primaries in current
  use. `Bt709` has the weights `0.2126, 0.7152, 0.0722`, which on linear
  light give the luminance for the BT.709 and sRGB primaries: the right
  choice for an image decoded from sRGB with `SrgbGamma`. For integer
  pixels `Bt709` uses fixed-point weights that sum to 65536, so grey stays
  exactly grey. `LuminanceStandard` is the sealed trait both implement, and
  its `WEIGHTS` constant gives their weights. **Migration:** `Luminance`
  becomes `Luminance(Bt601)` to keep every result bit for bit, or
  `Luminance(Bt709)` for physical luminance, which changes the numbers
  (pure red in `Rgb8` goes from 77 to 54, pure green from 149 to 182).
- **Breaking, in results:** `resize` maps pixel centres onto pixel centres
  through the extent of the image, `src = (x + 0.5) · in / out − 0.5`, as
  OpenCV and Pillow do, for `Bilinear` and `NearestNeighbor` as for the new
  kernels. Before, both mapped the corner pixels onto each other,
  `src = x · (in − 1) / (out − 1)`, which put a resized image up to half a
  source pixel off the crate's own pixel-centre geometry. Signatures are
  unchanged; resized pixel values move. A 3×3 image resized to 1×1 now
  yields its centre pixel rather than its top-left one. `Bilinear` runs on
  the shared separable engine: in a benchmark on 2026-09-29, enlarging an
  RGB image was about twice as fast, and shrinking a grey one about a fifth
  slower. **Migration:** none in code; tests that pin resized values need
  new expectations.
- `HysteresisThresholds::try_new` no longer requires `C: Debug`. The bound
  existed only to print the two thresholds into the message, and the error
  now records no value for this generic pair.
- **Breaking:** the channel-wise operations require `ChannelwiseMath`
  instead of `HomogeneousPixel`. That covers the combiners `AbsDiff`,
  `Max`, `Min`, `Magnitude`, `MagnitudeHypot` and `Direction` with
  `abs_diff`, `image_max` and `image_min`; `gradient_magnitude`,
  `gradient_direction` and `non_maximum_suppression`; the conversions
  `TruncateThreshold`, `ToZeroThreshold`, `ToZeroThresholdInv`, `BinaryMask`
  and `Clamp`; `image_statistics`, `squared_error`, `histogram`,
  `equalize_image` and `equalize_image_into`; `match_template` with `SAD`,
  `SSD` and `NCC`; and, because they call those, `canny`,
  `otsu_binary_mask`, `ssim` and `ssim_map`. Functions that required only
  `SingleChannel` require `ChannelwiseMath` as well: `hysteresis_threshold`
  and `hysteresis_threshold_into`, `image_moments`, the sub-pixel peak
  interpolation (`interpolate_peak`, `interpolate_peak_along`,
  `interpolate_ridge_points`, `interpolate_edge_points`,
  `interpolate_corners`, `refine_corners`) and `corner_peaks`, with
  `detect_corners` passing the bound to its response type. The
  channel-wise maximum of two `Label32` images, the difference of two
  `Indexed8` images, a histogram or Otsu threshold of palette indices, a
  hysteresis threshold of indices and the moments of a label image compiled
  before and are compile errors now. `dilate`, `erode` and `median_filter`
  still accept labels through the pixel's `Ord`, as region growing on a
  label image needs. `BrightnessContrast` requires `ChannelwiseMath` on top of
  `LinearPixel`, because its brightness is added to every channel: on
  `ComplexF32` and `ComplexF64` it landed in both the real and the
  imaginary part (`3 + 4i` plus 10 gave `13 + 14i`), and those two are now
  rejected; every other pixel of the crate that it accepted before it
  still accepts. `ImagePlanes` and `ChannelLut` still need only
  `HomogeneousPixel`: splitting into planes and an arbitrary per-channel
  lookup are meaningful on identifiers too. **Migration:** a custom pixel
  type used with any of these operations adds `ChannelwiseMath` to its
  derive list, next to `HomogeneousPixel`. A generic function that forwards
  to one of them replaces its `HomogeneousPixel` bound with
  `ChannelwiseMath`, which implies it.
- **Breaking:** `WhiteChannel` has `ChannelwiseMath` as its supertrait
  instead of `HomogeneousPixel`, because "white" is the top of a quantity's
  range. `Indexed8` no longer implements `WhiteChannel`: index 255 is
  whatever colour the palette stores there. `Invert`, `BinaryThreshold`,
  `BinaryThresholdInv` and `PeakValue::of_pixel` therefore reject palette
  indices, which they accepted before. **Migration:** a custom pixel that
  derives or implements `WhiteChannel` also derives `ChannelwiseMath`.
- **Breaking:** one type for a pixel position that may lie outside the
  image. `SignedCoordinate { x: isize, y: isize }` replaces
  `CoordinateI32`, and it is what the drawing primitives, the border
  policies and the contour tracer now share; before, the same concept was
  spelled `CoordinateI32`, a bare `(isize, isize)` pair and a private
  `i64` pair. The width is `isize` because every pixel of every image fits
  it, so `Coordinate::step` never fails. The drawing primitives stay exact
  over the whole `isize` plane: a line clipped from endpoints near
  `isize::MIN` and `isize::MAX` paints the same pixels as the unclipped
  walk. Its `TryFrom<Coordinate>` fails with `core::num::TryFromIntError`,
  std's error for an integer that does not fit, where `CoordinateI32`'s
  returned `fovea::Error`. **Migration:** `CoordinateI32` becomes
  `SignedCoordinate`; tuple literals such as `(3, -2)` still convert with
  `.into()`, but a tuple of `i32` variables needs `as isize`. A
  `CoordinateI32::try_from(c)?` in a function that returns `fovea::Error`
  no longer compiles, because `TryFromIntError` does not convert into it;
  write the total `c.step(Offset::ZERO)`, since no pixel of an image lies
  past `isize::MAX`.
- **Breaking:** `BorderPolicy::pixel_at(&self, image, at: SignedCoordinate)`
  replaces `pixel_at(&self, image, x: isize, y: isize)`. The four callers in
  the crate formed that position by hand as `x as isize + dx as isize`;
  they now write `Coordinate::step`, and `Constant` tests the bounds with
  `SignedCoordinate::within`. **Migration:** a custom border policy reads
  `at.x` and `at.y`; a caller passes `SignedCoordinate::new(x, y)` or
  `coordinate.step(offset)`.
- **Breaking:** an anchor is a `Coordinate`, not a `(usize, usize)` tuple:
  `Kernel::anchor`, `Neighborhood::anchor`,
  `BorderPolicy::output_region`, `compute_interior_region`, and the
  `anchor` parameter of `fold_neighborhood`, `map_neighborhood` and their
  `_into` and `_fn` variants. **Migration:** `(1, 1)` becomes
  `Coordinate::new(1, 1)`; code that reads `kernel.anchor().0` reads
  `.x`.
- **Breaking:** a displacement in the neighbourhood API is an `Offset`.
  `MapItem { pixel, dx, dy }` becomes `MapItem { pixel, offset }`, and
  `Neighborhood::positions()` yields `(Offset, weight)` pairs instead of
  `(dx, dy, weight)` triples. These were the last public displacement
  pairs, spelled `isize` where `Offset` is `i32`. **Migration:** read
  `item.offset.dx` for `item.dx`, and destructure `(offset, w)` or
  `(Offset { dx, dy }, w)`.
- **Breaking:** a kernel's explicit anchor is a pair of const generics, so
  an anchor outside the kernel no longer panics at run time but fails to
  build. `Neighborhood::with_anchor::<AX, AY>(data)` replaces
  `with_anchor(data, anchor)`, and
  `SeparableKernel::with_anchors::<HA, VA>(h_weights, v_weights)` replaces
  `with_anchors(h_weights, h_anchor, v_weights, v_anchor)`. The kernel's
  size was already const generic, and every anchor in the crate was a
  literal. **Migration:** `with_anchor(data, (0, 2))` becomes
  `with_anchor::<0, 2>(data)`; `with_anchors(h, 0, v, 2)` becomes
  `with_anchors::<0, 2>(h, v)`.
- **In results:** when several vertices are equally far from the first,
  `approximate_polygon` splits the outline at the earliest of them, where
  it took the last. The result changes only on such an exact tie, for
  instance on a shape symmetric about its first vertex. The earlier
  candidate is the rule every other tie in the crate follows.
- **In results:** `by_response_then_position`, and with it
  `sort_by_response` and `retain_top_n`, rank a keypoint whose response is
  NaN after every keypoint with a number. Before, a NaN with the sign bit
  clear ranked first and survived every top-N cut. Among equal responses a
  NaN coordinate ranks last as well. Results change only where a NaN
  occurs.
- **In results:** `NCC` subtracts from each channel its own mean, where it
  subtracted one mean over all channels, and so computes the score of
  OpenCV's `TM_CCOEFF_NORMED`. A brightness change that differs between
  channels, such as a colour cast, no longer lowers the score: a grey
  template against the same part under a red cast of +30 scored 0.33 and
  scores 1.0. Single-channel images score as before, bit for bit. The
  price is that a colour difference that is the same across the whole
  patch cannot be seen, so a colour variant of a part scores like the
  part; `SSD` and `SAD` compare the colour itself. The documentation of
  `NCC` now says that it is zero-mean and what it ignores.

### Performance

- `transform::transpose` and `transpose_into` move the image in square
  blocks of 32 × 32 pixels, so the rows read and the rows written both stay
  in cache. Measured on `Mono8`: 1.37 GiB/s at 256 × 256, 1.23 GiB/s at
  1024 × 1024 and 524 MiB/s at 4096 × 4096, against 428 MiB/s, 211 MiB/s
  and 80 MiB/s before. The output is unchanged, pinned by the existing
  tests.
- `StructureTensor::from_gradients` runs its three same-size blurs through
  one `SeparableScratch`, `ssim` and `ssim_map` their five, and a Gaussian
  pyramid passes one scratch and one blurred buffer to every level. On a
  64 × 48 `MonoF32` pair the tensor allocates 10 times per call instead of
  21; on a 64 × 48 `Mono8` pair `ssim_map` allocates 12 times instead of
  34; each pyramid level after the first allocates only its own pixels,
  once instead of 7 times. `tests/allocation.rs` asserts all three. The
  results are bit for bit the same. No wall-clock claim is made.

### Documentation

- **A guide page on numerics.** `guide::numerics` says that fovea promises
  no bit pattern across builds (FMA, target, compiler, and later threads
  and SIMD), and that a caller who needs identical bits validates and keeps
  one binary; that accuracy is described where it depends on a choice, and
  no numeric precision is guaranteed; and which rule resolves a tie, with
  the operations that apply one.
- `otsu_threshold` states that the lowest of several equally good
  thresholds wins, and `Labeling` states that components are numbered in
  raster order of their first pixel. Both were already the behaviour.
- **A guide page on scales of measurement.** `guide::scales_of_measurement`
  explains which operations a value admits, using Stevens' levels (nominal,
  ordinal, interval, ratio), circular scales for `Orientation` and
  `AxialOrientation`, and vector quantities such as complex amplitudes. It
  shows how `HomogeneousPixel` (layout) and `ChannelwiseMath` (level) keep
  the two questions apart, and where one marker is stricter than the
  systematic requires. Its section on vector quantities says how
  `ComplexF32` and `ComplexF64` map onto them, and the quick choice table of
  `guide::pixel_types` lists them.
- The `analyze::edge` module documentation shows Canny in a loop over
  frames: built from its public stages, with the blur through a
  `SeparableScratch` kept across frames, so the blur allocates nothing
  after the first frame. The mask is the one `canny` gives.
- **The camera-buffer guide names the stride.** *Padded rows* in
  `guide::camera_buffers` takes a plane with `ImageRef::from_strided` and
  `RowStride::bytes` in one call, where it viewed the buffer at its stride
  as if that were the width and cropped the padding away. The paragraphs
  that explained that route and its borrow trap are gone with it.

## [0.5.1] — 2026-09-22

### Documentation

- **The camera-buffer guide shows the strided view it used to only name.**
  `guide::camera_buffers` twice told the reader to reach for a borrowed
  strided view and twice declined to show one, which left the common Android
  `YUV_420_888` case, where `rowStride` is wider than the frame, without a
  worked answer. The page gains a `rowStride` section with a compiling
  example: view the plane at the width the buffer actually has, then `roi`
  the padding away. Nothing is copied, and no stride parameter appears,
  because the width argument carries the row pitch and a sub-view keeps its
  parent's. Both previous hand-waves point at it.

- The same section records the two things that example invites a reader to
  get wrong: the sub-view borrows its parent, so writing it as one chained
  expression fails with `E0716`, and `roi` is gated on
  `OriginInvariantPixel`, which a caller's own pixel type has to implement
  before it can be cropped.

- `tests/camera_buffers.rs` pins the three guarantees the example makes: the
  packed constructor refuses a padded buffer, the strided route reads every
  sample, and a neighbourhood operation on the sub-view agrees with the same
  operation on a packed image.

## [0.5.0] — 2026-09-18

### Changed

- **The pyramid says what it knows.** A Gaussian pyramid used to compute
  each level's sampling geometry and then discard it, leaving the caller to
  restate it from memory. Its levels now carry it. `Gaussian.build` returns
  a `PlacedPyramid<P>`, whose levels answer `pixel_distance()` and
  `origin_offset()`, so lifting a coarse detection into base-image
  coordinates no longer asks the caller for numbers the builder derived.

- **`Pyramid<L>` is now a trait, and the container is `LevelChain<L>`**
  (**breaking**). Implementors owe `depth` and `get`; `level`, `finest`,
  `coarsest` and `iter` are provided in terms of them, and the guarantees
  the old struct got from having a single constructor are now a documented
  four-clause contract on the trait. Callers of the accessors must import
  `Pyramid`. The trait is not object-safe, which is intended: `iter`
  returns `impl Iterator`.

- **`PyramidLevel` requires `RasterImage` and no longer declares `Pixel`**
  (**breaking** for foreign level types, which gain a supertrait to
  satisfy; every level that could already exist satisfies it). In exchange a
  level answers `size()`, `pixel_at()` and `row()` directly, so
  `pyr_down(pyr.level(1))` and `pyr.level(1).size()` compile unchanged, and
  generic code binding both traits no longer has to assert by hand that two
  `Pixel` types are the same. The inherent `ScaledImage::size` is removed
  with it (**breaking**); `size()` now arrives once, from `ImageView`.

- **`PyramidMethod::Level` is replaced by `Output: Pyramid`**
  (**breaking**). `build` names the whole pyramid it returns rather than
  hard-wiring one container, which is what lets `Gaussian` hand its callers
  a `Dyadic` pyramid. The level type is reached as
  `<M::Output as Pyramid>::Level`.

- **`Gaussian::build` returns a different type** (**breaking**):
  `PlacedPyramid<P>` instead of a pyramid of plain `Image<P>` levels.

- **`Error` gains `NotDyadic`** (**breaking**). `Error` is not
  `#[non_exhaustive]`, so adding any variant breaks a downstream `match`
  without a catch-all arm.

- `GaussianPyramid<P>` is **removed** (**breaking**), replaced by
  `PlacedPyramid<P>` and `ScaledPyramid<P>`. The old alias asserted a
  construction method, and after `PlacedImage` the same type also arises
  from an imported mipmap, where that assertion is false. The two new names
  state a capability instead, which is true for both provenances.

### Added

- `PlacedImage<P>`: a level that knows its sampling grid and claims no σ.
  It fills the gap between `Image<P>` (pixels alone) and `ScaledImage<P>`
  (pixels, grid and blur): a level whose grid is known and whose blur is
  not was previously inexpressible, so an imported GPU mipmap had to invent
  a `sigma!(1.0)`. Deliberately not an `Option<Sigma>` on one shared type:
  asking a level for a σ nobody established is a compile error, not a
  plausible `None`.

- `Dyadic<C>`: an adapter over any `Pyramid` whose neighbouring levels
  halve. `try_new` validates the relation for containers of unknown
  provenance; the builders establish it by construction. It is itself a
  `Pyramid`, so it passes anywhere the weaker form does.

- `Dyadic::expand(child)`: lifts a level to its parent's size and returns
  `Option<Image<P>>`. This is `pyr_up` with the target taken from the
  neighbouring level instead of from the caller. The free `pyr_up` stays,
  and stays the right call for an image of unknown provenance: a 51-wide
  image could be the reduction of 101 or of 102, so its parent size is
  genuinely input. Inside a `Dyadic` pyramid it is not, and the ambiguity
  cannot arise.

- `Gaussian::assuming_input_sigma(σ_in)`, which yields `ScaledGaussian` and
  builds a `ScaledPyramid<P>` whose levels carry an absolute σ. See the
  behaviour note below before using it.

- `LevelChain::into_levels` and `IntoIterator` for `LevelChain<L>`, with a
  conditional forward through `Dyadic<C>`. Taking a level out and keeping
  it no longer costs a clone of its pixels.

- `PlacedImage::with_sigma`, which adds an absolute σ to a level whose grid
  is already established.

### Behaviour note: level σ changes, without a compile error

A caller who hand-wrote `sigma!(1.0)` for level 1 of a Gaussian pyramid and
migrates to `Gaussian::assuming_input_sigma(sigma!(0.5))` will now get
**1.118**. This is a correction, not a refinement.

The σ ladder is `σ_k² = σ_in² + (4^k − 1)/3`, in base-image pixels, because
variances add and σ does not. Under Lowe's assumption of σ_in = 0.5 the
first three levels are 1.118, 2.291 and 4.610, where an extrapolation from
the sampling distance would give 1, 2 and 4. By level 3 that extrapolation
is 13% short.

This moves descriptor scales and matching results, and it has **no compile
error attached**, because the migrating caller stops writing the number at
all. Check any threshold or kernel size derived from a level's σ.

The ladder is **nominal**, and it is worth being precise about which part.
The arithmetic is exact: `pyr_down`'s pinned binomial 5-tap has a kernel
variance of exactly 1, convolution adds variances exactly, and the composite
kernel from the base image to level `k` therefore has variance
`(4^k − 1)/3` away from the borders. What is not exact is calling the result
a Gaussian: the 5-tap is not one, and repeated convolution converges to one
without ever being one. A level reports a nominal effective scale under
Gaussian composition, the conventional number every comparable library uses,
not a measurement.

## [0.4.0] — 2026-09-05

### Added

- `OriginOffset`: the invariant carrier for a pyramid level's origin,
  finite along both axes, with a const `ZERO` for the unshifted case that
  is what `pyr_down` levels have. `ScaledImage::new` takes it in place of
  a raw `CoordinateF64` (**breaking**), which makes the constructor's
  documented totality true: a NaN or infinite origin used to poison every
  `to_base` lift while the docs said nothing could fail.
- `CoordinateI32`: the signed member of the coordinate family, for
  whole-pixel positions that may legitimately lie off-frame. The five
  `draw` shapes carry it in their fields (**breaking** for struct
  literals: add `.into()`), while the free functions take
  `impl Into<CoordinateI32>`, so tuple call sites keep compiling.
  `TryFrom<Coordinate>` bridges from contour and component output, and a
  `(y, x)` transposition is now visible wherever shapes are stored or
  built from data.
- The seven public parameter and angle newtypes (`Sigma`, `PixelDistance`,
  `Tolerance`, `OddWindowSide`, `Orientation`, `AxialOrientation`,
  `PeakValue`) and `NmsRadius` are `#[repr(transparent)]`, making the
  wrapper-equals-inner layout a guarantee rather than an accident.
- `Pyramid` and `ScaledImage` derive `Debug` (alongside their existing
  `Clone`), matching the rest of the crate's types.
- `Extremum` lives in the crate root as shared vocabulary: it always served
  both `analyze::peak` and `transform`'s template matching, and now it is
  defined beside `Coordinate` and `Sigma`. `analyze::peak::Extremum`
  re-exports it, so existing imports keep compiling.
- The docs.rs guide gained four FAQ entries covering the release's new
  arcs: finding corners, getting geometry out of a binary mask, comparing
  two images, and drawing results onto an image. The README module table
  now lists `draw` and the new `analyze` and `pixel` members.

- Image pyramids. `image::Pyramid<L>` is a multi-resolution container
  generic over its level type, never empty, with `depth`, `level`/`get`,
  `finest`/`coarsest`, `iter`, and a `try_from_levels` constructor for
  custom builders. The constructor **validates** its input instead of
  trusting it: an empty list is `Error::EmptyPyramid`, and levels that
  grow along either axis (they must be ordered finest → coarsest;
  equal sizes are allowed) are `Error::PyramidLevelOrder` naming the
  first offending index — levels are never silently re-sorted.
  `image::PyramidLevel` is the base level trait; `Image<P>`
  implements it directly, so a Gaussian pyramid is `Pyramid<Image<P>>`
  (aliased `image::GaussianPyramid<P>`) with no wrapper cost.
- `transform::pyr_down` / `transform::pyr_up`: the standard
  resolution-halving and -doubling primitives. Both use the pinned binomial
  5-tap kernel `[1, 4, 6, 4, 1] / 16` per axis (effective σ exactly 1.0)
  with reflect-without-edge-duplication borders, matching OpenCV's
  `pyrDown`/`pyrUp`. `pyr_down` output size is ceiling division
  (`(n + 1) / 2`, even-sample decimation); `pyr_up` takes an **explicit
  target size** so odd-sized parents reconstruct exactly instead of
  guessing between `2·n` and `2·n − 1`, and returns
  `Result<Image<P>, Error>` — a target that cannot be the parent of the
  input is reported as the new `Error::InvalidPyrUpTarget` (a relation
  between two runtime sizes is a recoverable data error, not a panic).
  Both require `LinearSpace` (linearize sRGB first; Bayer CFA data is
  rejected at compile time).
- `transform::PyramidMethod<P>`: pyramid construction strategy trait,
  consumed at build time and not stored in the result. `transform::Gaussian`
  is the first strategy: repeated `pyr_down`, level 0 a copy of the input.
  `max_depth` is an upper bound — builds clamp at the minimum usable level
  size (1×1) instead of erroring, and always contain at least one level.
- Scale capability traits for pyramid levels: `image::Decimated` exposes
  the full affine level→base mapping (`pixel_distance`, `origin_offset`,
  `to_base`) in the pixel-center convention, so keypoints found on a coarse
  level lift exactly into base-image coordinates instead of hand-rolled
  `x · 2^level` math; `image::ScaleLevel` exposes the absolute Gaussian σ
  in base-image pixels. A plain `Pyramid<Image<P>>` implements neither and
  pays nothing; the new `image::ScaledImage<P>` wrapper carries the
  metadata for callers who need it. Its constructor is **total**: it takes
  the invariant-carrying `PixelDistance` and `Sigma` parameter types (see
  below), so an invalid value is caught where it is constructed, not where
  the level is wrapped. `Decimated::pixel_distance()` and
  `ScaleLevel::sigma()` return the same types, so metadata flows through
  chains without re-validation.
- `Sigma` and `PixelDistance`: **invariant-carrying parameter types**
  (finite and strictly positive), the `std::num::NonZeroUsize` pattern
  applied to algorithm parameters. Literals use the `sigma!` /
  `pixel_distance!` macros, which are inline `const { }` blocks, so an
  invalid literal **fails to compile** wherever it is written; values
  computed from data use `try_new`, which returns the new
  `Error::InvalidParameter` so a NaN from an estimator or a formula chain
  is a value, not a crash. `new` is the checked `const fn` under the
  macros and returns `Option<Self>`; there is no panicking constructor. Functions taking these types are total in
  them: `gaussian_blur` (+ its `_into` variant),
  `gaussian_kernel_1d` / `gaussian_kernel_size`, and `canny` now take
  `Sigma` instead of a raw `f32` and no longer document a `sigma <= 0`
  panic. (`truncate` stays a plain `f32` — a structural kernel-shape
  constant — and the `MAX_RADIUS` capacity bound remains a documented
  panic, testable up front via `gaussian_kernel_size`.)
- New `features` module: the keypoint data model feature detectors produce
  and descriptors consume. Each property a keypoint may carry is one trait
  adding one guarantee — `features::HasPosition` (sub-pixel location),
  `features::HasResponse` (detector strength, ranking only),
  `features::HasScale` (characteristic σ in base-image pixels) and
  `features::HasOrientation` (a directed `Orientation`) — instead of one struct
  whose fields are meaningless for half of its producers. Detectors return
  the precise type they can justify, consumers bind the minimum they
  require, and the mismatch is a **compile error**: `features::Corner`
  (position + response, for single-resolution detectors such as Harris,
  Shi-Tomasi and FAST) does not implement `HasScale`, so it cannot reach an
  operation that sizes a patch from a detected scale.
  `features::ScaleKeypoint` (position + response + scale) is the
  scale-selecting counterpart, carrying its σ as the invariant-carrying
  `Sigma` so it flows on — into a `gaussian_blur`, into a patch size —
  without re-validation. `HasOrientation` is defined but has no implementor
  yet: it is the capability rotation-invariant descriptors will bind
  against, and nothing in this release can compute an orientation
  honestly.
- `features::Corner::from_level` / `features::ScaleKeypoint::from_level`:
  the named level→base lift. A keypoint detected on a coarse pyramid level
  is *reported* in base-image coordinates, so keypoints from different
  levels are comparable, and the conversion happens in exactly one place —
  `image::Decimated::to_base` — rather than being re-derived as
  `x · 2^level` per detector, which drops the grid-origin term and drifts
  half a pixel per octave. `ScaleKeypoint::from_level` additionally takes
  the level's σ from `image::ScaleLevel::sigma`, which is already absolute
  in base-image pixels and so is *not* rescaled. Both are total.
- `image::Decimated::to_local`: the inverse of `to_base`
  (`local = (base − origin_offset) / pixel_distance`), completing the
  affine level↔base map. Detection lifts out of a level; anything sampling
  back into one — a descriptor reading a patch around a base-frame
  keypoint — comes back through here, so neither direction is hand-rolled
  at a call site. Total: a `PixelDistance` cannot be zero.
- `features::retain_top_n`, `features::sort_by_response` and the
  `features::by_response_then_position` comparator: **deterministic**
  keypoint selection. Ordering is by response descending with a tie-break
  on `(y, x)` ascending, because exact response ties are the rule rather
  than the exception on synthetic images — without the tie-break, "the
  strongest 50 corners" would depend on the order the detector happened to
  visit pixels in, and could not be asserted in a test. Comparisons use
  `total_cmp`, so a NaN response from a misbehaving detector still yields a
  consistent total order instead of a sort that silently loses keypoints;
  the sort is stable, so keypoints identical in response *and* position
  keep the order they were produced in.
- `features::detect`: the first corner detectors, and the first producers of
  the keypoint model above. `features::detect::Harris` (the classical
  `det(M) − k·tr(M)²`) and `features::detect::ShiTomasi` (`λ_min(M)`, no `k`
  to tune) are two **response strategies** over one shared pipeline rather
  than two detectors: `features::detect::detect_corners(&image, method,
  params)` runs Sobel gradients → gradient products → Gaussian window →
  response → threshold and peak selection, and returns `Vec<Corner>` in
  raster order. A third measure is an implementation of the open
  `features::detect::CornerResponse` trait, not a copied pipeline; the
  arithmetic is generic over `f32` and `f64` accumulators through the sealed
  `features::detect::CornerResponseChannel`, the same two-trait split
  `Magnitude` / `MagnitudeChannel` uses. Single-channel input is a
  compile-time requirement (`pixel::SingleChannel`), not a runtime check.
- `features::detect::Harris` and `features::detect::CornerParams` are
  **invariant-carrying parameter types** (the same discipline as `Sigma` and
  `std::num::NonZeroUsize`): `const fn new` returning `Option<Self>`, plus
  the `harris!` literal macro for the single-scalar `Harris`, and `try_new`
  returning `Error::InvalidParameter` for computed values. `Harris` owns its own
  sensitivity, and its domain `0 < k < 0.25` is a consequence rather than a
  convention — `det ≤ tr²/4` for a symmetric 2×2 matrix, so at `k ≥ 0.25`
  the response is non-positive for *every* tensor and the detector can never
  fire, while at `k ≤ 0` the edge penalty becomes an edge reward. Both ends
  fail silently, which is why they are rejected at construction.
  `CornerParams` carries the window σ, the absolute response threshold
  (finite — a NaN threshold would reject every pixel and look like an empty
  image) and the suppression radius (at least 1). There is deliberately no
  `Default`: a default σ and threshold would be a claim about *your* images.
- `features::detect::StructureTensor` and
  `features::detect::corner_response_map`: the detector's stages, public in
  their own right the way `canny`'s are. `StructureTensor::from_gradients`
  takes **your** gradient images (so Scharr or Prewitt instead of Sobel is a
  choice, not a fork) and windows their products with a Gaussian;
  `StructureTensor::from_smoothed` takes the three already-windowed products,
  so a box window computed from an integral image needs no new API. Both
  report a `Error::SizeMismatch` rather than panicking when the inputs
  disagree. `corner_response_map` returns the cornerness image itself — for
  visualization, for a different thresholding rule, and for calibrating a
  threshold, which the documentation recommends over guessing: the response
  scales with the gradient operator's gain and the image contrast raised to
  the measure's own power (squared for Shi-Tomasi, *fourth* for Harris), so
  the same picture as `Mono8` rather than `MonoF32` scores ≈ 255⁴ higher.
- `features::detect::corner_peaks`: threshold-and-local-maximum selection
  over any response map, shared by every detector in the module. The radius
  is the minimum separation between two reported corners; the comparison
  window is **clipped** at the image border rather than skipped, so a corner
  against the frame edge is still reported. Ties are resolved
  asymmetrically — strictly greater than neighbours earlier in raster order,
  greater or equal to later ones — so a flat plateau yields exactly one
  corner (its raster-first pixel) instead of all of them under `>=` or none
  under `>`. A `NaN` compares false against everything, so it neither wins a
  plateau nor survives its own threshold test.
- `features::detect::detect_corners_in_level`: the same detector on a
  `image::Decimated` pyramid level, with every position lifted into the
  base-image frame through `Corner::from_level`, so results from different
  levels are comparable and concatenate. Multi-resolution search
  deliberately still returns `Corner` and **not** `ScaleKeypoint`: the
  level's σ was imposed by whoever built the pyramid, not selected by the
  detector, and a scale the detector did not choose is exactly the
  conditionally-valid field the capability traits exist to prevent.
  Cross-level duplicate suppression is the caller's policy — the same
  physical corner legitimately appears once per level.
- **FAST**, the segment-test detector, as a second family in
  `features::detect` sharing the first's keypoint type and peak stage
  unchanged. `features::detect::fast(&image, params, &Skip)` scores every
  pixel against the 16-pixel radius-3 ring and returns `Vec<Corner>` in
  raster order; `fast_in_level` is the base-frame pyramid variant, and stays
  `Corner` for the same reason `detect_corners_in_level` does. That two
  detectors this unalike — one averaging gradients over a Gaussian window,
  one reading seventeen raw samples — need no change to `Corner`,
  `HasResponse`, `corner_peaks` or `retain_top_n` is the evidence the
  keypoint model was not shaped around Harris.
- `features::detect::SegmentTest` and `features::detect::FastParams` are
  **invariant-carrying parameter types**, matching `Harris` / `CornerParams`:
  `const fn new` returning `Option<Self>`, and `try_new` returning
  `Error::InvalidParameter` for computed values. Neither takes a literal
  macro: their argument names are the information. `SegmentTest` owns the threshold and the arc length
  because neither decides anything alone, and both its domains are
  consequences rather than conventions. The threshold must be strictly
  positive — at `t = 0` every pixel of a flat field passes on all 16 ring
  positions, so the detector would report the whole image. The arc length
  must satisfy `9 <= n <= 16`: above 16 no arc exists and the detector is
  dead, and at `n <= 8` a straight step edge (which puts up to 8 contiguous
  ring pixels on one side) passes, so the detector stops distinguishing
  corners from edges. As with `Harris`, both failures are silent, which is
  why they are rejected at construction.
- The **threshold is in intensity units**, unlike the structure tensor's:
  `20.0` on a `Mono8` image means twenty grey levels and `0.08` on a
  `MonoF32` image in `0.0..=1.0` means eight per cent contrast. No operator
  gain and no squaring enter it, so it can be reasoned about — from a noise
  estimate, say — instead of calibrated against a response map. Widening
  uses `LinearPixel::to_accumulator`, which does not rescale, so the score is
  reported in those same units.
- `features::detect::fast_score_map` and `features::detect::fast_score_at`:
  the detector's stages, public the way `corner_response_map` is. The score
  is the **largest threshold at which the pixel still passes**, so a pixel is
  a corner at `t` exactly when its score is at least `t` — one number serves
  as both the segment test's threshold and the peak stage's, and raising the
  threshold on an already-computed map is exact. The map is always the
  input's size (so a position in it is a position in the image) and is
  `Image<MonoF32>` whatever the input is, because `HasResponse::response`
  is `f32` and precision the keypoint cannot carry would be precision the map
  only pretends to have. `fast_score_at` returns `Option<f32>`: `None` is
  "the border policy does not score this position", which is a different
  answer from `Some(0.0)`, "scored, and not a corner".
- Border handling reuses the crate's ordinary `BorderPolicy` vocabulary
  rather than a FAST-specific rule. `border::Skip` is the natural choice and
  declines the 3-pixel margin where the ring does not fit — a detection there
  would be made from invented samples — while any full-frame policy
  (`Clamp`, `Mirror`, `Constant`) extends the image and reports corners
  against the frame edge. Declined positions are written as `0.0` in the map,
  which is what every other non-corner reads.
- `features::detect::FAST_RING` and `FAST_RING_RADIUS` are public: the ring
  *is* the detector's geometry, its clockwise order is what "contiguous"
  means, and drawing it over an image is how a score is explained.
- The classical four-point early rejection ships as an **optimization behind
  a benchmark** (`benches/features.rs`), generalised from the textbook
  "three of four cardinals for FAST-12" to `arc_length / 4` of them for any
  arc length — a window of `n` consecutive ring positions covers at least
  that many of the four, however it is placed. It cannot change an answer
  (a test asserts the shipped path matches the plain scan pixel for pixel),
  and it is worth 1.61× at `n = 9`, 5.93× at 12 and 14.6× at 16 on a 512×512
  `Mono8` texture. Its one visible consequence is documented: the score map
  is floored at the test's own threshold, so a corner too faint for the test
  reads `0.0` rather than its true margin.
- `Orientation` and `AxialOrientation`: **angle vocabulary types** that state
  the one thing a bare float cannot — the **modulus**. `Orientation` is a
  *directed* angle mod 2π, canonicalized to (−π, π] (a gradient direction, a
  dominant feature orientation); `AxialOrientation` is an *undirected* axis
  mod π, canonicalized to (−π/2, π/2] (a region's major axis, which has no
  head or tail, so +80° and −100° are the same axis). They are separate
  types because they are not interchangeable: they wrap at different moduli,
  so subtracting one from the other is meaningless, and only the type system
  can say so. Both own the operation that hand-rolled float arithmetic gets
  wrong — `signed_difference`, which wraps across the seam: two directions at
  179° and −179° are 2° apart, not 358°, and two axes at 80° and −80° are 20°
  apart, not 160°. Construction **normalizes** rather than rejects (unlike
  `Sigma`, whose invariant makes σ ≤ 0 meaningless, 7.0 radians is not an
  invalid angle — it is 0.717): `from_radians` wraps and returns
  `Error::InvalidParameter` only for NaN/∞, while `Orientation::from_atan2`
  and `AxialOrientation::from_half_atan2` are **total** — `atan2`'s range is
  already canonical, so the hot path (a per-sample gradient angle) does no
  wrapping at all. `Orientation::to_axial` folds a direction onto its axis;
  the reverse is deliberately absent, since an axis names two opposite
  directions. Note that canonicalizing makes `==` *meaningful* (the same
  direction compares equal) but not bit-exact — wrapping rounds — so compare
  with `signed_difference(…).abs() < tolerance`. Neither type implements
  `PartialOrd`: on a circle there is no least angle, and `a < b` would invite
  reading "counter-clockwise of", which it is not.

- `analyze::contours`: **contour extraction**, giving blobs geometry where
  the component measurements give them aggregates.
  `contours::extract_contours(&binary)` labels the foreground with the
  caller's connectivity and the background with its **dual** (8-connected
  foreground pairs with 4-connected background and vice versa — the
  pairing that keeps "hole" well defined on the grid), classifies each
  background region as outside or hole, and Moore-traces every component's
  outer border plus one inner border per hole. It returns the `Labeling`
  alongside a `contours::ContourHierarchy` indexed the same way (component
  `i` ↔ label `i + 1`), so contours join the stats and measurements tables
  with no translation. Nesting is explicit and unbounded:
  `ComponentContour::enclosing` names the component inside whose hole this
  one sits, and `ComponentContour::euler_number` is `1 − holes`. Thin
  structures trace out-and-back and single pixels yield one-point
  contours — both terminate, which is exactly the case the textbook
  stopping shorthand gets wrong.
- `contours::Contour`: a **certified traced border** — a closed chain of
  integer border pixels in trace order, consecutive points 8-adjacent by
  construction, outer borders clockwise on screen and hole borders
  counterclockwise (a documented property; the outer/hole distinction is
  the explicit `ContourKind`, never decoded from winding). Shape
  descriptors are derived on demand in `f64` and degenerate cases are
  `Option`, not NaN: `area` (shoelace, through pixel *centers* — a 6×6-px
  square measures 25.0, a different question than the pixel-count 36),
  `perimeter` (exact polygon length, diagonals √2), `centroid`,
  `circularity`, `convex_hull`, `solidity`, `chain_code`. There is no
  public constructor — arbitrary vertex lists use the free polygon
  functions instead.
- The contour-side `circularity` is the **geometric** score the
  boundary-pixel count cannot be: bounded by ~1 instead of reading ≈1.25
  for a rasterised disc. It is not bias-free — the traced chain carries
  the 8-connected staircase, so a disc of radius 20 measures ≈0.87 raw
  and ≈0.94 after Douglas–Peucker at ε = 0.8 — and the residual is
  documented with numbers rather than rounded away. No estimator with
  fitted weights is applied silently; if the underlying outline is smooth,
  simplifying first is the caller's named step.
- `contours::polygon_area` / `polygon_perimeter` / `polygon_centroid` /
  `convex_hull` / `approximate_polygon`: **free polygon functions** over
  any `&[Coordinate]` treated as a closed polygon, shared by `Contour`'s
  methods and usable on simplified vertex lists. The shoelace and hull
  arithmetic is exact in integers (`i128` accumulation, no epsilon);
  `convex_hull` is Andrew's monotone chain returning strict corners in
  clockwise-on-screen order, deterministic and input-order-invariant.
  `approximate_polygon` is Douglas–Peucker over a closed polygon with an
  **explicit ε** — nothing in the crate ever simplifies a contour
  implicitly, because the right tolerance is a claim about *your* images.
- `contours::ChainCode` / `contours::ChainDirection`: the compact
  encoding — a start pixel plus one byte-sized Freeman direction per
  border step, with the y-down offsets stated on each variant.
  `ChainCode::from_contour` is total (8-adjacency is certified by
  `Contour`) and `to_points` round-trips exactly.
- `Tolerance`: a third **invariant-carrying parameter type** beside
  `Sigma` and `PixelDistance` — a geometric tolerance in pixels, finite
  and non-negative. Zero is deliberately valid (ε = 0 removes exactly the
  collinear vertices), which is why the strictly-positive `PixelDistance`
  was not reused. The `tolerance!` macro for literals, `try_new` returning
  `Error::InvalidParameter` for computed values, and a `const fn new`
  returning `Option<Self>` underneath.
- `OddWindowSide`: a fourth **invariant-carrying parameter type** beside
  `Sigma`, `PixelDistance` and `Tolerance`, holding the side length of a
  square neighbourhood centred on the pixel being processed, odd and
  non-zero.
  The `window!` macro for literals (an even literal **fails to compile**,
  wherever it is written), `try_new` returning `Error::InvalidParameter` for
  values computed from data, and `radius()` for the half-width, which is exact
  because the side is odd. `adaptive_threshold` / `adaptive_threshold_into`
  take it instead of a bare `usize` (see *Changed*), which removes their
  "window must be odd and non-zero" panic entirely.
- `analyze::threshold::HysteresisThresholds<C>`: the `low <= high`
  threshold pair as one value. The invariant is a *relation*, so neither
  number is checkable on its own and the pair is what gets validated, once,
  where it is born. `try_new` (returning `Error::InvalidParameter`) is the
  only constructor, for literals and for thresholds derived from data alike,
  such as fractions of a measured magnitude peak. `C` is the comparison channel,
  and only `PartialOrd` is required, so the float case works: `!(low <=
  high)` is also exactly the test that rejects a **NaN** threshold, which
  would otherwise pass silently and return an empty mask, since every
  comparison against NaN is false. Unlike the other parameter types there
  is no `const fn new` and no literal macro, because the comparison goes
  through `PartialOrd` on a generic channel and trait methods cannot be
  called in a `const fn`. With no compile-time tier to protect, an
  `Option`-returning `new` would differ from `try_new` only by discarding
  the reason, so it does not exist.
- `transform::Clamp::try_new`: the validating constructor, returning
  `Error::InvalidParameter` and naming the first channel where `lo > hi`. A
  clip range derived from image data (a histogram percentile, an exposure
  estimate) can come out inverted for reasons that are not a programmer bug.
  It replaces the panicking `Clamp::new`, which is **removed** (see
  *Changed*): `Ord` on the channel puts a `const` constructor out of reach,
  so there is no compile-time tier for a second constructor to preserve.
- `analyze::components::Connectivity::Dual`: each connectivity now names
  the connectivity the background must be labeled with when the foreground
  uses it (`Connectivity8::Dual = Connectivity4` and vice versa). Additive:
  the trait is sealed, so no external implementor can break.
- **The Bayer pixel family** — `pixel::bayer`, twenty
  `#[repr(transparent)]` colour-filter-array types: four patterns (RGGB,
  BGGR, GRBG, GBRG) × five depths (8, 10, 12, 14, 16). The sub-word depths
  are aliases of a const-generic `BayerRggb<BITS>` over `Mono<BITS>`, so
  they clamp the same way; the fixed widths wrap `Saturating<u8>` /
  `Saturating<u16>`. Raw sensor data stops being indistinguishable from a
  monochrome frame: `Image<BayerRggb12>` and `Image<BayerBggr12>` are
  different types, so two cameras' frames cannot be mixed.
  **What these types withhold is the point.** They implement `LinearPixel`
  — a weighted sum of raw samples is real work (defect-pixel
  interpolation, local noise estimation, hot-pixel detection), and its
  accumulator is `MonoF32` — but **not `LinearSpace`**, so `blend()` and
  `Bilinear` resize are compile errors; and **not `OriginInvariantPixel`**,
  so `roi`, `tiles`, and `sliding_windows` do not exist for them. Both
  operations mix or re-label neighbouring samples, which in a mosaic means
  mixing or re-labelling colours. `Ord`, `PlainPixel`, `HomogeneousPixel`,
  `SingleChannel`, `WhiteChannel`, and `ZeroablePixel` are all present, so
  thresholding, histograms, min/max, convolution, and zero-copy
  `cast_slice` from a camera buffer all work.
- `pixel::bayer::BayerPixel`: the generic-dispatch trait, carrying the tile
  arrangement as the compile-time constant `PATTERN` and the demosaic
  result type as `RgbOutput` (depth-preserving: `BayerRggb12` →
  `Rgb12`). Not sealed — a downstream float CFA type is a legitimate
  implementor.
- `pixel::bayer::BayerPattern` and `pixel::bayer::CfaColor`: the pattern
  vocabulary. `BayerPattern::tile()` gives the 2×2 arrangement and
  `color_at(x, y)` resolves an image coordinate to the colour that site
  sampled; both are `const fn`, so a `B::PATTERN`-driven lookup folds to a
  pair of parity tests. The SFNC mapping is documented on the enum —
  `BayerRG12` is RGGB, since SFNC abbreviates the tile to its first row.
- `image::BayerSubView` / `image::BayerSubViewMut`: phase-preserving region
  access, the named replacement for the `SubView` methods Bayer images do
  not have. `aligned_bayer_roi` / `aligned_bayer_roi_mut` return `None`
  for an odd `left` or `top` — the crop would silently re-label every
  sample — and `None` out of bounds, the same Tier 1 answer `roi` gives.
  Odd *width* and *height* are fine: truncating mid-tile drops samples but
  does not move the ones that remain. Implemented for every container that
  offers ordinary ROI — `Image<B>`, `ImageArray<B, W, H>`,
  `ImageRef<'_, B>`, and `ImageRefMut<'_, B>` — so the Bayer path has no
  coverage gap relative to `SubView`.
- `transform::BayerToMono`: the named escape hatch out of the CFA family,
  `BayerRggb12 → Mono12` and so on at every depth. Losing the colour a
  sample carries is a real loss, so — like every lossy conversion in this
  crate — it has to be named; there is no `From<BayerRggb12> for Mono12`.
- **Demosaicing** — `transform::demosaic` / `transform::demosaic_into`
  turn a CFA mosaic into RGB at the depth the sensor sampled
  (`Image<BayerRggb12> → Image<Rgb12>`, from `BayerPixel::RgbOutput`; the
  output type is not a call-site choice). Two strategies:
  `transform::BayerBilinear`, the reference algorithm — the average of the
  nearest sites of each missing colour — and `transform::MalvarHeCutler`,
  the quality path, four fixed 5×5 kernels that correct the bilinear
  estimate with a second difference read from the colour that *was*
  sampled at the site. Both are **exact at the sampled sites** (a measured
  sample is never mixed away) and exact wherever the channels vary
  linearly; Malvar–He–Cutler additionally clips rather than wraps where its
  negative weights overshoot.
  **These take no border policy, and that is deliberate.** A CFA sample's
  colour is a function of its coordinate parity, and reflection *without*
  edge duplication is the only policy in the crate that maps a coordinate
  to another of the same parity — `Clamp` duplicates the edge sample and so
  reads red where the kernel expects green, `Wrap` is safe only for even
  dimensions, `Constant` injects a value with no CFA colour at all. The
  reflection is therefore pinned into the contract, as `pyr_down` pins its
  kernel and border. Demosaicing an `aligned_bayer_roi` sub-view is
  well-defined for the same reason its origin must be even.
- `transform::DemosaicMethod<B>`: the CFA interpolation strategy trait. An
  implementation receives the site coordinate and an accessor for the
  border-resolved samples around it (`RADIUS` declares how far it reads)
  and returns the `RgbF32` triple; the engine owns the traversal, the
  interior/boundary split, and the pinned reflection. It is a *site*
  coordinate rather than a fixed weight grid because `FoldOp` applies one
  grid to the whole image and is deliberately blind to position, while a
  demosaic kernel is selected by `(x % 2, y % 2)`.
- **White balance** — `transform::white_balance` /
  `transform::white_balance_into` scale each raw sample by the gain of the
  colour its site sampled, returning the same Bayer type, so the result
  keeps its CFA phase and feeds straight into `demosaic`. Gains are
  `transform::BayerGains`, an invariant-carrying parameter type (finite and
  non-negative; `const fn new` returning `Option<Self>`, `try_new` →
  `Error::InvalidParameter` for ratios estimated from data), keyed by
  `CfaColor` with one gain shared by both green sites. Balancing the mosaic
  before interpolation is the industrial order and the one that matters for
  a channel-mixing algorithm like Malvar–He–Cutler; the cost is that gains
  above `1.0` clip at the sample depth. This is **not** a `ConvertPixel`
  strategy and cannot be one — a per-pixel conversion is blind to position,
  and a CFA sample's colour is its position.
- `transform::SeparableScratch<Acc>`: a caller-owned, reusable working set
  for separable convolution. A two-pass separable convolution needs an
  inter-pass intermediate image, a per-row accumulator and a kernel-position
  list; the one-shot functions allocate them per call, while a scratch owns
  them across calls. The reusing entry points are **methods on the scratch**,
  named exactly like their allocating free-function counterparts:
  `scratch.convolve_separable_into(&src, &kernel, &border, &mut out)` and
  `scratch.gaussian_blur_into(&src, sigma, &border, &mut out)`. The receiver
  expresses the reuse, so no name has to.
  With a caller-owned output as well, a blur in a hot loop — video frames,
  pyramid levels, scale-space octaves — performs **zero heap allocations
  after the first call**, which is asserted directly by a counting allocator
  in the test suite rather than claimed. Buffers grow to fit and are never
  shrunk, so a smaller frame after a larger one reuses the larger storage;
  only capacity carries over between calls, never contents, so one scratch
  can serve different images, kernels, σ values and border policies. Reuse
  stays explicit — there is no hidden pool and no global state, and the
  one-shot free functions are unchanged and remain the default. Two notes
  for callers. `Acc` is the accumulator pixel type (`MonoF32` for `Mono8`),
  so one scratch serves one accumulator type; input and output types may
  differ from it. And because the second pass now reads a borrowed view of
  the scratch, these methods bind
  `for<'r> BorderPolicy<ImageRef<'r, Acc>>` where the free functions bind
  `BorderPolicy<Image<Acc>>` — every built-in policy satisfies both, but a
  custom policy implemented only for `Image<T>` will need the wider impl.
- `image::SeparableWeights`: the trait the separable convolution engine
  consumes — two 1-D weight slices plus their anchors, and a stack-based
  `flipped()` for true convolution. `SeparableKernel<HK, VK>` (compile-time
  tap counts) and `GaussianKernel1D` (σ-derived tap count, symmetric, so its
  `flipped()` returns itself) both implement it, and every separable entry
  point is generic over it. This is what makes a σ-derived kernel a
  first-class argument:
  `convolve_separable(&src, &gaussian_kernel_1d(sigma, 3.0), &Clamp)`
  replaces the removed `gaussian_blur_with` (see *Changed*), and anything
  that needs a σ-shaped separable kernel — scale space, DoG — can now apply
  one directly instead of going through a named blur. Callers may implement
  the trait for their own kernel types; the contract is non-empty axes,
  in-bounds anchors, and a non-allocating `flipped()`.
- `fovea::draw`: drawing primitives that burn annotations into image
  pixels — the workflow behind self-contained inspection records and
  rejection-image archives, and the piece that lets detected keypoints and
  traced contours be *seen*. Five shapes as storable structs with one-shot
  free-function wrappers: `Line` / `draw_line` (Bresenham), `Rect` /
  `draw_rect` and `Circle` / `draw_circle` (midpoint), each outlined or
  filled, `Polyline` / `draw_polyline` (open chain or closed polygon —
  pass a traced contour's vertices), and `Crosshair` / `draw_crosshair`
  (the keypoint marker). All of them implement the new `draw::Drawable<P>`
  trait, the module's extension point: a user-defined marker implements
  `Drawable` and is drawable everywhere the built-ins are. Drawing
  positions are **signed** `(i32, i32)` — a shape centred near the image
  edge legitimately extends past it — and every primitive silently clips
  to the image bounds: no error, no panic. The only bound is `P: Copy`,
  so any pixel type can be drawn onto, and rendering is deliberately
  crisp (hard single-pixel strokes, no anti-aliasing or blending), which
  survives JPEG compression without smearing. Invalid geometry is
  unrepresentable rather than documented away: `Circle::radius` and
  `Crosshair::arm_length` are `u32`, and degenerate polylines (fewer than
  two points) are no-ops so partially built shapes can be handled safely.
  Text rendering and non-destructive display overlays are deferred.
- `analyze::statistics`: whole-image statistics, in two entry points that need
  no configuration and allocate nothing.
  `analyze::statistics::image_statistics` reports minimum, maximum, mean,
  variance and standard deviation per channel as `ChannelStatistics<C>`, with
  the output shape chosen by the caller's annotation exactly as `histogram`
  does (`ChannelStatistics<_>` for single-channel input,
  `[ChannelStatistics<_>; N]`, or `Vec<_>`). Three deliberate choices are
  visible in the signature. **Every accessor returns `Option`:** an image with
  no pixels, or a float channel every sample of which is `NaN`, has no mean and
  says so rather than returning `0.0`. **`min` and `max` come back in the
  channel's own type, not `f64`,** because they are selections rather than
  sums, so a `u64` channel value above `2^53` stays exact where a widened one
  would not. **Both variance conventions ship:** `variance` and `std_dev`
  divide by `n` (an image is the whole population, and this is what imaging
  libraries report), `sample_variance` and `sample_std_dev` divide by `n − 1`
  and are `None` below two samples. Mean and variance use Welford's
  recurrence rather than `Σx² / n − mean²`, which loses catastrophically on
  the ordinary industrial case of 16-bit data with a small spread about a large
  pedestal; accumulation is in `f64` whatever the input width, since a pixel's
  own `f32` accumulator cannot carry the running sum of a multi-megapixel
  frame. `NaN` samples are counted in `nan_count` and excluded from every
  statistic, so `count + nan_count` is the pixel count and a partly-invalid
  image is distinguishable from a clean one. Channels are admitted by the new
  sealed `StatisticsChannel` trait.
- `analyze::statistics::image_moments`: intensity-weighted image moments and
  the invariants derived from them, as a chain of named stages rather than one
  wide struct: `ImageMoments` (raw `m_pq` for `p + q ≤ 3`) →
  `CentralMoments` (translation-invariant, via `central_moments()`) →
  `NormalizedMoments` (translation- and scale-invariant, via `normalized()`) →
  `NormalizedMoments::hu()` (Hu's seven invariants, which add rotation
  invariance). Each step returns `Option` because each can genuinely not exist:
  an image with zero total intensity has no centroid to take moments about, and
  one with non-positive total intensity has no real scale normalisation.
  `CentralMoments` also exposes `orientation()` (an `AxialOrientation`, since an
  ellipse's major axis has no head or tail) and `eccentricity()`. Single-channel
  input is a compile-time bound rather than a documented precondition: "the
  centre of brightness of an RGB image" has no one meaning, so convert with a
  named strategy first. Unlike the summaries above, a `NaN` sample
  **propagates** to every moment: a moment is a sum over every pixel, so
  skipping one would report a figure for an image that was not measured.
  Note the convention difference from `BlobMeasurements::central_moments`,
  which divides by area; the `μ_pq` here are unnormalized sums, which is the
  standard definition and what the Hu invariants are built on.
- `analyze::peak`: peak interpolation, one quadratic fit shared by every
  operation in the crate that reports a position as a pixel index. A corner
  peak, a template-match score, an edge on a gradient ridge and a traced
  contour vertex are all quantized to the grid and so all carry up to half a
  pixel of error along each axis, systematically. Fitting a quadratic to the
  samples around the winner and reporting the fitted vertex removes it.
  `analyze::peak::interpolate_peak` is the 2-D fit over a 3×3 window,
  `interpolate_peak_along` the 1-D fit across a gradient ridge,
  `interpolate_ridge_points` that fit over a list of sites, and
  `parabola_vertex` the 1-D arithmetic on its own for three samples that did
  not come from an image. The 2-D fit **includes the xy cross term**: two
  independent 1-D fits are cheaper and are wrong for a peak whose iso-contours
  lie at an angle to the pixel axes, which is exactly what a corner response
  and a match score surface produce.
  `analyze::peak::Extremum` names which stationary point the caller expects,
  because `transform::SSD` and `SAD` are *minimized* at the best match while
  `NCC` and every corner response are maximized; naming it is what lets the
  fit refuse a surface that curves the other way instead of returning the
  wrong stationary point silently. Every entry point returns `Option`: a flat
  plateau has no unique vertex, a saddle is not a maximum, and a site on the
  image border has no neighbour on one side.
- `analyze::edge::interpolate_edge_points` and
  `features::detect::interpolate_corners`: the two named call sites of the
  above. `interpolate_edge_points` turns a `canny` mask plus the magnitude and
  gradient stages into a point list, one interpolated position per kept pixel.
  `interpolate_corners` takes `&mut [Corner]` and moves each corner to the
  interpolated peak of the response map, composing after the detector like
  `features::retain_top_n` does, and returns how many were interpolated. Two
  requirements
  neither type system can express, so both are documented and
  regression-tested: `interpolate_edge_points` needs the **unthinned**
  magnitude (suppression zeroes exactly the two neighbours each fit reads, so
  a thinned map leaves every point on its pixel centre, which is a plausible
  wrong answer), and `interpolate_corners` needs corners in the *response map's*
  frame, so it runs on `corner_peaks` output before any level→base lift.
  For contours, `interpolate_ridge_points` takes `Contour::points` as its
  sites and returns one entry per vertex **in vertex order**, `None` where the
  fit was refused rather than dropping it, because a contour is a sequence and
  removing a vertex splices two unrelated parts of the outline together.
- **Naming, and what interpolation does not do.** Nothing added here is called
  "sub-pixel" or "refinement". Interpolation removes the ≤0.5 px *grid
  quantization*; it leaves the surface's own *localization bias* untouched,
  because it locates the extremum of the surface it is handed. A
  structure-tensor response peak drifts inward from the corner as its window
  grows (measured and regression-tested since the detectors landed), and
  interpolating a displaced peak yields a precise displaced peak. Removing
  that needs a different computation over a different input, which is what
  `refine_corners` (below) does for corners; "refine" is reserved for that
  step. The distinction is stated in the `analyze::peak` module docs
  with both error magnitudes, because every surveyed library ships the two
  concepts under the single word "sub-pixel", which is how a position that is
  still a pixel off comes to be described as sub-pixel refined.
- `features::detect::refine_corners`: the corner **accuracy** step, the half
  of corner localization that interpolation cannot do. Per corner it solves
  the Förstner gradient-orthogonality least squares over a window of the
  caller's gradient images (`radius` of about 2σ for the tensor family, 3
  for the segment test): near a corner every pixel's gradient is
  perpendicular to the edge line through that pixel, so the corner is the
  least-squares intersection of the edge lines the window's gradients imply.
  It reads the gradient field and never the response map, which is what lets
  it remove both detector families' localization biases: the
  structure-tensor peak's window-induced inward drift (one full pixel per
  axis at σ = 1.6 on the regression fixture) and the segment test's
  raster-first plateau bias (two full pixels on the same fixture). Refined
  positions land within 0.05 px of the geometric corner for every window σ
  from 0.8 to 2.0, regression-tested; the remaining few hundredths are the
  gradient operator's own support mixing the two edges near the apex, the
  method's noise floor. Composes in place over `&mut [Corner]` like
  `interpolate_corners` and returns how many corners were refined; a corner
  whose fit is refused (incomplete window, rank-deficient gradients, a
  solution outside its own window) keeps its position. Returns `Result`:
  `gx` and `gy` are two separately produced images (`Error::SizeMismatch`),
  and a zero radius is rejected as `Error::InvalidParameter` because a
  single-pixel window would silently refuse every corner. Responses are left
  alone; the output type stays `Corner`, with the changed error model
  documented rather than encoded in a new type.
- `analyze::quality`: image quality metrics, the first operations in the crate
  that take **two** images and report how far apart they are.
  `squared_error(&a, &b)` makes one pass over both and returns a
  `SquaredError` holding a `ChannelSquaredError` per channel; every value
  metric is an accessor on it — `sum_squared_error`, `mean_squared_error`,
  `root_mean_squared_error`, `max_absolute_error` and
  `peak_signal_to_noise_ratio` — and `SquaredError::pooled()` returns the same
  record with the channels' accumulators summed. Per channel rather than
  pooled by default because "the MSE of a colour image" is three different
  numbers in the literature and a demosaic regression cares which; note that
  the pooled PSNR is the PSNR of the pooled MSE, the figure other libraries
  report, and is *not* the mean of the per-channel PSNRs. Accessors return
  `Option` (an empty pair, or a float pair whose every difference is `NaN`,
  has no mean error), a `NaN` difference is counted in `nan_count` and
  excluded, and an MSE of zero gives `f64::INFINITY` for the PSNR rather than
  an error, because that is what the definition says. Both images must be the
  same pixel type — an error between `Mono8` and `MonoF32` needs a range
  convention this crate deliberately does not have — while the two *image*
  types stay independent, so a region of view compares against an owned
  reference. `max_absolute_error` ships beyond the three planned metrics
  because it is the assertion a regression test actually wants: a small mean
  hides one catastrophic pixel.
- `analyze::quality::PeakValue`: the full-scale value (`L`) PSNR divides by and
  SSIM's `C1` / `C2` are fractions of, as an invariant-carrying parameter type
  alongside `Sigma`, `PixelDistance` and `Tolerance`. `PeakValue::of_pixel::<P>()`
  reads the pixel type's own `WhiteChannel`, so `Mono<10>` reports **1023, not
  65535** — a PSNR built on the channel type's storage maximum is 36 dB
  optimistic on 10-bit sensor data. Float-channel pixels do not implement
  `WhiteChannel` and therefore **fail to compile** through that constructor
  rather than silently assuming `1.0`; a float caller writes
  `peak!(1.0)` and owns the assumption. The `peak!` macro for literals,
  `try_new` for computed values, and a `const fn new` returning
  `Option<Self>` underneath. The rustdoc states what it is not: the range
  of the representation, not the largest value the data happens to contain.
- `analyze::quality::ssim` / `ssim_map`: structural similarity, one score or
  the per-position map it averages. `SsimParams::reference(peak)` builds the
  published parameters of Wang et al. (2004) — an 11-tap Gaussian window at
  σ = 1.5, `K1 = 0.01`, `K2 = 0.03` — so a score is comparable with MATLAB's
  `ssim`, OpenCV's sample and scikit-image's `gaussian_weights=True` path;
  `SsimParams::TRUNCATE` is pinned at 3.0 rather than the crate's blur default
  of 4.0 precisely to derive 11 taps from σ = 1.5 instead of 13. Parameters
  are a value, not a `_with` suffix. Implemented as five separable Gaussian
  convolutions with the `Skip` border, **not** on the integral image: a
  summed-area table has no product accumulator for the covariance term and
  computes a uniform window, which is not the window any published figure
  uses. Each image is globally mean-centred before the moments are formed,
  which is load-bearing rather than tidy — the separable engine's kernel taps
  are `f32`, so an uncentred moment on a narrow signal riding a large pedestal
  carries enough absolute error to drive the window variance negative; on the
  regression fixture the uncentred score is 0.703 where the correct answer is
  0.967, and with the peak named for the signal it reaches −30, outside SSIM's
  range. Single-channel by a compile-time bound, because `C1` and `C2` are
  fractions of one dynamic range and colour SSIM has no settled definition:
  convert with `Luminance` and name the choice. The map is the
  `(w − 2r) × (h − 2r)` block where the window lies wholly inside the frame,
  with map `(x, y)` reporting input `(x + r, y + r)`, the convention
  `match_template` already uses; an image the window does not fit is
  `Error::InvalidParameter` rather than a clipped window, since a value
  extrapolated past the edge is not a measurement. `NaN` propagates here,
  where `squared_error` excludes it, because a window statistic has no
  per-position count to record an exclusion in.
- Literal macros for the invariant-carrying parameter types: `sigma!`,
  `pixel_distance!`, `tolerance!`, `window!`, `peak!` and `harris!`. Each
  expands to an inline `const { }` block around the type's checked
  constructor, so an invalid literal is a **compile error** wherever it is
  written, not only inside a `const` item:

  ```rust
  let blurred: Image<MonoF32> = gaussian_blur(&img, sigma!(1.4), &Clamp);
  const WINDOW: OddWindowSide = window!(31);
  // error[E0080]: evaluation panicked: sigma must be finite and
  //               strictly positive
  let bad = sigma!(-1.4);
  ```

  A value that is not a constant expression does not compile through a
  macro (`error[E0435]`); that is what `try_new` is for, and it reports a
  reason the caller can act on. The macros are the reason no parameter type
  needs a panicking constructor: the compile-time guarantee that a `const fn`
  only *sometimes* delivers is unconditional here.
- `Offset`: the grid-displacement vocabulary type, `Offset { dx: i32, dy:
  i32 }` in `common` and re-exported at the crate root beside `Coordinate`.
  One named type for "a signed step on the pixel grid" — a connectivity
  neighbourhood, a detector's sampling ring, a chain-code direction, a
  filter tap — which the crate previously spelled as bare pairs in four
  different widths. It carries **no invariant** (every `(dx, dy)` is a
  meaningful step, so there is no `try_new` and no validation); what it
  carries is the field names, which is what makes a transposed step fail to
  compile instead of silently answering a different question. Deliberately
  not an arithmetic type, and deliberately **without** `From<(i32, i32)>`:
  the pair is the shape the transposition slips through, pinned by a
  `compile_fail` doctest.
- `Coordinate::checked_add(Offset) -> Option<Coordinate>` and
  `Coordinate::offset_to(Coordinate) -> Offset`. `checked_add` is the
  crate's one neighbourhood bounds check, replacing four open-coded
  versions that each handled the negative half differently (a widening cast
  to `i64` and a four-way range test in the labeling engine, an
  off-view-reports-label-0 helper in the contour tracer, a `debug_assert!`
  in the chain decoder, and a pair of `checked_add_signed` calls in the
  peak fitter). It covers the negative half only, because the far
  edge already has an answer: `ImageView::get` returns `Option`, so
  `c.checked_add(off).and_then(|p| img.get(p.x, p.y))` is the whole check,
  composed from two operations that each say what they mean.
  `offset_to` is the inverse, saturating rather than wrapping for
  separations beyond `i32`.

### Changed

- **Breaking:** `BlobMeasurements::perimeter` is renamed to
  **`boundary_pixels`**. The value is unchanged — the count of 4-connected
  boundary pixels — but a pixel *count* is not a geometric length, and a
  field named `perimeter` invited using it as one (the documented
  `circularity ≈ 1.25` artifact is that misuse, baked in). The honest
  perimeter is now available where a length is meant:
  `Contour::perimeter` from `analyze::contours` (see *Added*).
  `BlobMeasurements::circularity()` keeps its cheap single-pass semantics
  and its documented bias, and now points at `Contour::circularity` for
  the geometric score.
- **Breaking:** the error-handling convention was sharpened: a `panic!` is
  reserved for contracts that are locally decidable at the call site
  (indexed access with a `get` alternative, caller-allocated `_into`
  output buffers, structural constants, internal invariant backstops);
  everything whose validity depends on data — validating constructors and
  relations between separately obtained runtime values — returns
  `Result<_, Error>`. Three previously panicking sites move accordingly:
  - `match_template` / `match_template_into` report a zero-width or
    zero-height template as the new `Error::EmptyTemplate` instead of
    panicking — the template is data (typically a crop or a file), and its
    other data failure (`TemplateTooLarge`) was already an error.
  - `ImagePlanes::replace_plane` returns `Result<Image<_>, Error>`:
    a size-mismatched replacement plane is `Error::SizeMismatch` (the
    plane is data); an out-of-range plane *index* still panics, the same
    data-vs-constant split as `i32::from_str_radix` (`Err` for the
    string, panic for the radix).
  - `otsu_binary_mask` is bound on `pixel::SingleChannel` instead of
    asserting `CHANNEL_COUNT == 1` at runtime — a multi-channel pixel
    type is now a compile error, matching `hysteresis_threshold`.
  - `non_maximum_suppression` returns `Result<Image<P>, Error>`: a
    magnitude/direction size mismatch is `Error::SizeMismatch` rather than
    a panic, since it is a relation between two separately obtained runtime
    sizes.
- **Breaking:** `BlobMeasurements::orientation` returns `AxialOrientation`
  instead of a raw `f64` (see *Added*). The value, range and y-down sign
  convention are unchanged — `½·atan2(2·μ11, μ20 − μ02)` in (−π/2, π/2] — but
  the type now states that the angle is an **axis**, not a direction, which a
  bare `f64` could not: nothing previously stopped a blob's orientation being
  compared against, or subtracted from, a mod-2π feature orientation, and the
  result would have been silently wrong near the seam. Call `.radians()` for
  the bare angle, or prefer `.signed_difference(other)` when comparing two
  blobs' axes, which wraps at π instead of reading 80° and −80° as 160° apart.
- **Breaking:** `analyze::threshold::hysteresis_threshold` (+ its `_into`
  variant) and `analyze::edge::canny` take one `HysteresisThresholds`
  argument instead of two bare `low` / `high` values (see *Added*). Build
  the pair with `HysteresisThresholds::try_new(low, high)?`, whether the two
  numbers are literals or computed. Both
  functions are now **total in their thresholds** and their
  `!(low <= high)` panic is gone; `canny`'s only remaining panic is
  `gaussian_blur`'s `MAX_RADIUS` capacity bound. `canny` still takes its
  pair in `f32` and widens it to the accumulator channel, which is `f32` or
  `f64` and nothing else, since `MagnitudeChannel` is sealed over exactly
  those two, so the widening is order-preserving and the pair is re-typed
  rather than re-validated.
- **Breaking:** `analyze::threshold::adaptive_threshold` (+ its `_into`
  variant) takes `OddWindowSide` instead of `window: usize` (see *Added*).
  Write `window!(31)` for a literal, `OddWindowSide::try_new(side)?` for
  a side computed from data. The value's meaning is unchanged: it is still
  the window's side length, not its radius, matching OpenCV's `blockSize`.
  The "window must be odd and non-zero" panic is gone from both
  functions.
- **Breaking:** `gaussian_blur` (+ its `_into` variant),
  `gaussian_kernel_1d` / `gaussian_kernel_size`, and `canny`
  take the new `Sigma` parameter type instead of a raw `f32` σ (see
  *Added*). Write `sigma!(…)` for literals; validate computed values
  with `Sigma::try_new(…)?` where they are produced.
- **Breaking:** `gaussian_blur_with` and `gaussian_blur_with_into` are
  **removed**. A `truncate` other than the default is not a variant of
  "blur" — it is a different kernel, and kernels are values here. Build one
  with `gaussian_kernel_1d(sigma, truncate)` and hand it to
  `convolve_separable`, which now accepts any `SeparableWeights` value:

  ```rust
  // before
  let out: Image<MonoF32> = gaussian_blur_with(&src, sigma, 3.0, &Clamp);
  gaussian_blur_with_into(&src, sigma, 3.0, &Clamp, &mut dst);

  // after
  let kernel = gaussian_kernel_1d(sigma, 3.0);
  let out: Image<MonoF32> = convolve_separable(&src, &kernel, &Clamp);
  convolve_separable_into(&src, &kernel, &Clamp, &mut dst);
  ```

  Results are identical — both paths correlate the same normalized taps,
  pinned by `gaussian_blur_equals_convolve_with_its_own_kernel`.
  `gaussian_blur` and `gaussian_blur_into` are **unchanged**: σ with the
  default `truncate` stays a one-call operation.

  Why it existed at all: a σ-derived kernel had no way into the separable
  engine, so the only place left for the parameter was the function name —
  where `_with` already meant something else in this crate
  (`connected_components_with_stats` returns extra data;
  `debug_histogram_with` in `fovea-display` takes an options struct). The
  rule going forward is the one the rest of the crate already follows:
  **a variant is a value**, as with `resize` + `Bilinear`, `demosaic` +
  `MalvarHeCutler`, `convert_image` + `Luminance`, `combine_images` +
  `AbsDiff`.
- **Breaking:** `convolve_separable` and `convolve_separable_into` are now
  generic over `image::SeparableWeights` instead of taking
  `&SeparableKernel<HK, VK>` concretely. Ordinary calls are unaffected —
  `SeparableKernel` implements the trait — but code that spelled the const
  generic parameters explicitly through a turbofish, or stored a function
  pointer to either function, must drop the turbofish or re-infer the type.
- **Breaking:** the label-index vocabulary narrows from `u64` to `u32`:
  `LabelPixel::MAX_LABEL`, `LabelPixel::from_label_index` /
  `to_label_index`, `Labeling::label_count`, the count
  `connected_components_into` returns,
  `Error::LabelOverflow::label_capacity`, and the label
  `ContourHierarchy::component_for_label` takes. The engine's
  provisional-label and compaction buffers (and its union-find) move to
  `u32` with them, halving the width of the working set that both
  full-image labeling passes read and write, the passes hysteresis
  thresholding and blob measurements ride on. This is a buffer-width
  result, not a benchmark: no wall-clock claim is made. The narrowing is
  also what makes the types honest about capacity: those buffers are what
  bounds a labeling pass, so a `u64` index advertised a range no pass
  could deliver, and a hypothetical `Label64` could never have carried a
  label that `Label32` cannot. Labels are bounded by the image's pixel
  count, so nothing reachable changes below a 4-gigapixel input; an image
  that would need the `(u32::MAX + 1)`-th provisional label now returns
  `Error::LabelOverflow` when the engine's label space is spent, instead
  of a capacity the types promised and the buffers did not have.
- **Breaking (for implementors):** `MatchMethod` gains the non-generic
  supertrait `transform::ScorePolarity`, whose associated const
  `EXTREMUM` states where the method's score map marks the best match:
  `SAD` and `SSD` carry `Extremum::Minimum`, `NCC` carries
  `Extremum::Maximum`. The peak fit is now asked for the method's own
  polarity, `interpolate_peak(&scores, best, SSD::EXTREMUM)`, instead of
  a convention the caller has to remember and can invert without any
  diagnostic. Callers of `match_template` are unaffected; an external
  `MatchMethod` implementor must add the one-line `ScorePolarity` impl.
  The const lives on a supertrait rather than on `MatchMethod` itself
  because an associated const on a trait with three type parameters
  cannot be read without naming all three: `SSD::EXTREMUM` compiles only
  from a non-generic trait.

- **Breaking:** no invariant-carrying parameter type has a panicking
  constructor any more. `new` on `Sigma`, `PixelDistance`, `Tolerance`,
  `OddWindowSide`, `PeakValue`, `Harris`, `SegmentTest`, `FastParams`,
  `CornerParams` and `BayerGains` returns **`Option<Self>`** instead of
  `Self`, and `Clamp::new` is **removed** in favour of `Clamp::try_new`.
  The old shape rested on a mistaken premise: a `const fn` whose body
  `assert!`s is a compile error only when the compiler happens to evaluate
  it at compile time, and a runtime abort everywhere else, with nothing at
  the call site to say which applies. `Sigma::new(detail_estimate(&image))`
  compiled and aborted on a flat frame, which is the per-function panic the
  parameter types exist to remove, relocated one call earlier rather than
  eliminated.

  The compile-time guarantee moved to the literal macros (see *Added*),
  which deliver it unconditionally. Migration is mechanical:

  ```rust
  // before                              // after
  Sigma::new(1.4)                         sigma!(1.4)
  OddWindowSide::new(31)                  window!(31)
  Harris::new(0.04)                       harris!(0.04)
  Sigma::new(computed)                    Sigma::try_new(computed)?
  Clamp::new(lo, hi)                      Clamp::try_new(lo, hi)?
  SegmentTest::new(0.08, 9)               SegmentTest::new(0.08, 9).unwrap()
  ```

  The four composites (`SegmentTest`, `FastParams`, `CornerParams`,
  `BayerGains`) get no macro, because their argument *names* are the
  information and `harris!(1.4, 0.01, 3)` reads worse than the named
  constructor; bind them to a `const` item and `.unwrap()` is checked at
  compile time as before. `HysteresisThresholds` and `Clamp` get neither a
  macro nor an `Option` constructor: both compare through a trait method
  (`PartialOrd`, `Ord`), which a `const fn` cannot call on stable Rust, so
  there is no compile-time tier for a second constructor to preserve and
  `try_new` alone carries them.
- **Breaking:** the four public places that spelled a grid displacement as
  a bare pair now take or return the new `Offset` (see *Added*):
  `analyze::components::Connectivity::OFFSETS` is `&'static [Offset]` (was
  `&'static [(i32, i32)]`), `features::detect::FAST_RING` is `[Offset; 16]`
  (was `[(isize, isize); 16]`), `analyze::contours::ChainDirection::offset`
  returns `Offset` and `ChainDirection::from_offset` takes one argument
  instead of two, and `transform::DemosaicMethod::interpolate` takes
  `at: Coordinate` with `S: Fn(Offset) -> f32` (was `x: usize, y: usize`
  with `S: Fn(isize, isize) -> f32`).

  Three widths for one concept was the symptom; the unshared bounds check
  was the problem, and it is now `Coordinate::checked_add`. The
  `DemosaicMethod` half is where the type-level argument bites hardest:
  `MalvarHeCutler`'s row and column kernels are each other's transpose, so
  a tap written `(dy, dx)` is a *different* kernel that still compiles, and
  until now only a numeric round-trip test stood between that and a wrong
  colour. Migration is mechanical — `(dx, dy)` becomes `Offset::new(dx,
  dy)`, `(0, 0)` becomes `Offset::ZERO`, and a destructuring `let (dx, dy)
  = …` becomes field access.
- **Breaking:** the four structure-tensor detector entry points take their
  response strategy by value: `StructureTensor::response(&self, method: M)`,
  `corner_response_map(&image, method, window)`, `detect_corners` and
  `detect_corners_in_level` likewise (was `&M` everywhere). The demosaic,
  template-matching, resize and image-combining engines already took their
  strategies by value, so the detect family was the one place a caller had
  to borrow a `Copy`-sized marker, and the inconsistency was between
  shipped siblings. Migration: delete the `&`.
- **Breaking:** the non-maximum-suppression radius is a validated type,
  `features::detect::NmsRadius` (at least 1, with `const fn new -> Option`,
  `try_new -> Result` and `get`), replacing three hand-written "must be at
  least 1" validations with three message phrasings. `CornerParams` and
  `FastParams` carry it as a field and their `nms_radius()` accessors
  return it; `refine_corners` takes it for the fitting window, whose
  at-least-one-pixel invariant is the same one (a single-pixel window has
  a rank-one normal matrix, so every fit would be refused), and is
  therefore total in its radius. `FastParams::new` is total now that both
  fields carry their own invariants, and `FastParams::try_new` is removed.
  `corner_peaks` deliberately keeps its raw `usize`: it is the permissive
  primitive, where radius 0 degenerates to "every pixel above the
  threshold". Migration: `NmsRadius::new(3).unwrap()` for a literal
  (checkable in a `const` item), `NmsRadius::try_new(r)?` for a computed
  radius.
- **Breaking** for downstream implementors: `StatisticsOutput<C>` gained
  the pixel type as a parameter, `StatisticsOutput<C, P>`, and the
  single-record `ChannelStatistics<C>` shape is implemented only for
  `P: SingleChannel`. Binding a single record on a colour image is now a
  compile error carrying the former panic message's advice, instead of a
  run-time panic. Call sites of `image_statistics` are unchanged unless
  they relied on the panic, which no longer compiles; the array shape's
  length check stays at run time.
- **Breaking:** `Depalettize::from_slice` is replaced by
  `Depalettize::try_from_slice -> Result`. A partial palette routinely
  arrives from a decoded file, so its length is data, and data failures
  are errors, not panics; this was the one value-certifying constructor
  in the crate that still aborted. The full-array
  `Depalettize::new([P; 256])` is unchanged and total.
- **Breaking** for implementors: `PyramidMethod::build` accepts any
  `RasterImage` view (`fn build<I: RasterImage<Pixel = P>>(&self, image:
  &I, ...)`) instead of binding concrete `&Image<P>`, so a pyramid can be
  built straight from a borrowed buffer or ROI. Call sites are unaffected;
  an owned `Image<P>` still satisfies the bound. Custom implementations add
  the generic parameter.
- **Breaking** in name only: `AdaptiveAccumulator::Offset` is renamed
  `BiasValue`. The trait is sealed, so no downstream implementations exist;
  the associated type was nameable, hence the label. The crate reserves
  `Offset` for grid displacements, and this was the one surface where the
  same name meant a signed brightness bias.
- A `SeparableWeights` implementation returning an empty weight slice or
  an out-of-bounds anchor now fails at the engine's boundary with a
  message naming the trait and the offending method, instead of
  underflowing the interior-region arithmetic several frames deeper in a
  panic that named neither. Correct implementations are unaffected; the
  checks run once per call, not per pixel.

### Fixed

- `canny`'s documentation listed the wrong accumulator for `Mono16`: it
  claimed `Mono16` widens to `MonoF64` like `Mono32` and `Mono64`, when in
  fact `Mono16` — and `Mono<BITS>` — accumulate in `MonoF32`. Documentation
  only; the bound the compiler enforces never changed, so no behaviour or
  signature moves with this. Corrected while writing the same sentence for
  the corner detectors, which do widen `Mono32` and up.
- `connected_components` (and through it `_with_stats`,
  `_with_measurements` and `extract_contours`) reported `LabelOverflow`
  against the engine's *provisional* label count, so an ordinary image
  whose components merge through many provisional labels could fail to
  label into a narrow `LabelPixel` type: a one-component 7x2 comb-over-bar
  image overflowed a `MAX_LABEL = 3` label type. The capacity check now
  runs in pass 2 against the final compacted count, matching the
  documented contract; exhausting the engine's own `u32` provisional
  space, which takes more than `u32::MAX` disconnected foreground sites,
  is reported with `label_capacity == u32::MAX`. On an `Err`,
  `connected_components_into` may leave a prefix of the output buffer
  written, now documented.
- `parabola_vertex` and `interpolate_peak` returned `Some(NaN)` for an
  infinite sample, outside their documented ranges: infinite curvature
  passes the positive definiteness guards and the vertex quotient of two
  infinities is NaN, which the negatively-written containment guard let
  through, so `interpolate_corners` then counted a NaN position as a
  successful refinement. Both guards are rewritten in the positive, and an
  infinite sample is refused exactly like a NaN one.
- The line and circle walks are clipped to the frame. Painted pixels were
  always correct, but the walks stepped through the *ideal* shape, so
  `draw_line(&mut img, (i32::MIN, 0), (i32::MAX, 0), color)` cost roughly
  twenty seconds to paint four pixels and a `u32::MAX` circle radius ran
  the octant walk about three billion times. Both walks now fast-forward
  their exact internal state past invisible iterations, so the cost
  follows the visible portion; the painted output is unchanged, pinned
  pixel-for-pixel against the unclipped walks by exhaustive sweeps.
- `Orientation::from_atan2` and `AxialOrientation::from_half_atan2` could
  return exactly `-π` (respectively `-π/2`), outside their documented
  canonical ranges: `atan2` returns the closed `[-π, π]`, and a
  negative-zero `y` beside a negative `x` lands on the bottom endpoint.
  That single boundary value now folds to the top of the range, the same
  angle spelled canonically.
- `pyr_up` doubled the brightness of a length-1 axis: the doubled-weight
  interpolation kernel compensates for zero-inserted samples, and a
  dimension-1 source upsampled to a dimension-1 target (the only case where
  an axis stays its own length) has none, so a flat 1xN bar came back at
  twice its value. Such an axis now takes the normalized weights, and a
  flat field stays flat for every valid source/target pair. Found by the
  degenerate-size fixtures the v0.4.0 review asked for.
- `pyr_up`'s target validation could overflow and abort in debug builds: a
  zero-area image can legally carry a dimension past `usize::MAX / 2`, and
  any `Size` can be named as the target. The validation now uses checked
  arithmetic and rejects such targets as invalid.
- `eccentricity` (on `CentralMoments` and `BlobMeasurements`) could exceed
  its documented `[0, 1]` for a near-collinear shape at a large coordinate
  offset, where cancellation pushes the smaller eigenvalue slightly below
  zero (1.000 000 19 measured at x = 65 535). The guarding clamp is now
  two-sided.
- `Contour::solidity` returned `Some(0.0)`, outside its documented
  `(0, 1]`, for a bent one-pixel out-and-back trace: the trace encloses no
  area while its point set's hull does, so the degenerate-hull guard did
  not fire. Zero enclosed area now yields `None`, symmetric with
  `centroid`. `circularity` is unchanged: its `Some(0.0)` for a line-like
  chain is a meaningful zero-roundness score over a nonzero perimeter.
- `Rect` painted a span to the *left* of its anchor for a width or height
  past `i64::MAX`: the plain cast wrapped (`usize::MAX as i64` is `-1`)
  and `hspan` accepts either argument order, so the output was silently
  wrong rather than clipped. The extents now saturate, and a pathological
  `Size` clips like any other off-image extent.
- `ssim` / `ssim_map` clamp the windowed covariance into the
  Cauchy-Schwarz bound over the (already clamped) variances. Without it,
  an image compared against itself scored a hair off exactly 1.0 wherever
  its raw windowed variance rounded a step below zero, contradicting the
  documented identity; and a residual covariance over clamped-to-zero
  variances could push a map value marginally past 1.0. Epsilon-scale on
  real data, and NaN samples still propagate.
- The detect module documentation claimed "no parameter moves a detection"
  for the segment test. True for the threshold, which only filters; false
  for the arc length, which changes the score map itself, so detections
  can move or vanish between arc lengths (the suite's own right-angle
  fixture vanishes outright between 9 and 12). The claim is narrowed to
  the threshold and pinned by a mixed-contrast filtering test.

### Performance

- `fast_score_map` splits each scan line into a hot span whose whole ring is
  guaranteed inside the frame and cold strips that keep the border-policy path,
  the same interior/boundary split `fold_neighborhood` already uses. The hot
  span reads the seven scan lines the ring spans once per line instead of once
  per sample, through a const table that rewrites each ring offset as
  `(row, dx)`, and pays no per-sample bounds test. Under `Skip`, the documented
  default, the cold strips are empty and the border policy is never consulted.
  Measured **1.11× / 1.15× / 1.18×** at arc length 9 / 12 / 16 on a 512×512
  `Mono8` texture. Behaviour is unchanged and pinned as such: a test compares
  the map against the per-pixel `fast_score_at`, which always takes the general
  path, over every pixel under both `Clamp` and `Skip`. Also folded in: the
  twelve non-cardinal ring positions are a constant rather than a linear search
  per pixel.
- Documented in `segment_score`, for the reader who has the same idea: the
  `O(16 · arc_length)` arc scan was replaced with an `O(16 + arc_length)`
  sliding-window minimum, measured, and reverted. Sixteen ring positions are too
  few for the asymptotics to pay for the scratch arrays they need, and the
  replacement was ≈6 % *slower* at arc length 9, which is the variant ORB uses.

## [0.3.0] — 2026-07-27

### Added

- `pixel::SingleChannel`: a sealed marker trait for pixel types with exactly
  one channel (`Mono8/16/32/64`, `Mono<N>`, `MonoF32`/`MonoF64`, `Label32`,
  `Indexed8`, and the primitive scalar pixels). It turns "this operation is
  monochrome-only" into a bound the compiler checks;
  `hysteresis_threshold` now uses it in place of a runtime
  `CHANNEL_COUNT` assertion.
- `transform::MagnitudeHypot`: an overflow-safe `CombinePixels` sibling of
  `Magnitude`, computing `sqrt(a² + b²)` via `f32::hypot` / `f64::hypot`.
  Use it when inputs can approach the limits of the float range; `Magnitude`
  itself now takes the direct, vectorizable route (see *Changed*). The
  sealed `MagnitudeChannel` trait gained a matching `magnitude_hypot`
  method beside `magnitude`.
- `analyze::components::connected_components_with_measurements`: opt-in blob
  shape analysis. Returns one `BlobMeasurements` per component alongside the
  labeling — area, bounding box, centroid sums, the raw second-order moment
  sums (`sum_x2`/`sum_y2`/`sum_xy`), and a 4-connected boundary-pixel
  `perimeter` — with derived `f64` descriptors (`centroid`,
  `equivalent_diameter`, `orientation`, `eccentricity`, `circularity`,
  `central_moments`) computed on demand. Everything accumulates in the same
  single pass 2 as the labeling; no separate contour extraction. The perimeter
  boundary test is fixed at 4-connectivity independent of the labeling
  `Connectivity`, and all measurements are view-relative (a blob clipped by the
  view edge is measured as clipped). The cheap `connected_components_with_stats`
  path is unchanged: the extra moment + boundary work is gated behind a
  monomorphised sink and compiles away when not requested. Note the 4-connected
  boundary-pixel count undercounts diagonal outline, so `circularity` of a
  rasterised disc reads ≈1.25 (above 1) while a square reads ≈π/4 — treat it as
  a relative shape score within a tolerance band.
- `CoordinateF64`: sub-pixel `f64` companion to `Coordinate`, with
  `From<Coordinate>`/`From<(f64, f64)>`. `BlobMeasurements::centroid`
  returns it, and `ComponentStats::centroid` was changed to return it (see
  *Changed → Breaking*).
- `analyze::edge::canny`: single-scale Canny edge detector composing the full
  pipeline — `gaussian_blur(sigma)` → Scharr `Gx`/`Gy` → gradient magnitude +
  direction → non-maximum suppression → `hysteresis_threshold` — and returning
  a `BinaryImage`. `sigma` is a true Gaussian standard deviation; `low`/`high`
  are absolute, kernel-independent gradient-magnitude thresholds (stable
  because the blur preserves brightness). Generic over any single-channel
  input whose linear accumulator is a float pixel: `Mono8`/`MonoF32` accumulate
  in `MonoF32`, `Mono16`/`Mono32`/`Mono64`/`MonoF64` in `MonoF64`. Every stage
  is a public function, so callers can swap operators or inspect intermediates
  by composing the pipeline by hand. Demo: `fovea-examples/src/canny.rs`.
- `transform::gradient_magnitude` and `transform::gradient_direction`: named
  wrappers over `combine_images` with the `Magnitude` (L2, `hypot`) and the new
  `Direction` (`atan2`) strategies, fusing an `Gx`/`Gy` pair into an
  edge-strength map or a gradient-angle map. Both are generic over the
  float-channel pixel types the strategies support (`MonoF32`, `MonoF64`, …)
  and return `Err(Error::SizeMismatch)` on differing input sizes.
- `transform::non_maximum_suppression`: thins a gradient-magnitude ridge to
  single-pixel width by zeroing any pixel that is not a local maximum along its
  quantised gradient direction (sectors 0°/45°/90°/135°). Ties are kept
  (inclusive `>=`, OpenCV-compatible); border pixels whose along-gradient
  neighbour is out of bounds are suppressed. Generic over single-channel float
  pixels; panics on a magnitude/direction size mismatch.
- `transform::Direction` (and the sealed `transform::DirectionChannel` trait):
  a `CombinePixels` strategy computing channel-wise `atan2(b, a)` in radians on
  `(-π, π]`, the directional companion to the existing `Magnitude` strategy.
  Defined for `f32` / `f64` channels.
- `analyze::threshold::adaptive_threshold` (and `_into`): local-mean
  adaptive thresholding for uneven illumination — a pixel is foreground iff
  `pixel > local_mean(window) − bias`, returning a `BinaryImage`. Built by
  composition over the integral-image engine, so the per-pixel window mean
  is `O(1)` and the whole pass is `O(n)` regardless of `window` size. The
  accumulator is named explicitly (`Mono32` / `Mono64` / `MonoF64`) exactly
  as for `integral_image`, and fixes the offset domain via the new `Bias<A>`
  newtype (`i64` for integer accumulators, `f64` for `MonoF64`); positive
  bias biases toward foreground. The decision `(pixel + offset) · area > sum`
  is evaluated in an exact `i128` (integer) / `f64` (float) domain — no
  per-pixel division or rounding. Edges use a **clipped** window (exact,
  allocation-free; matches scikit-image's `threshold_local`, differs from
  OpenCV's replicate border). The boundary is strict `>` (equality is
  background, matching Otsu). Single-channel-ness is enforced at compile time
  (the accepted accumulators are only valid for monochrome sources).
  Inherits `Error::AccumulatorOverflow` (Tier 2) from the integral
  pre-flight; panics (Tier 3) on an even/zero `window` or an `out`/input size
  mismatch. New public items: `adaptive_threshold`, `adaptive_threshold_into`,
  `Bias`, and the sealed `AdaptiveAccumulator` trait.
- `analyze::threshold::hysteresis_threshold` (and `_into`): double-threshold
  segmentation that keeps a **weak** pixel (`value >= low`) only when its
  8-connected component contains a **strong** pixel (`value >= high`),
  returning a `BinaryImage`. Both comparisons are inclusive (matching the
  Canny literature / OpenCV, and intentionally differing from Otsu's
  exclusive `>`). Accepts any single-channel pixel, including the `MonoF32`
  gradient-magnitude image of a Canny pipeline; built by composition over
  `connected_components` rather than new machinery. The strong mask is never
  materialized. Panics (Tier 3) on a multi-channel pixel, an `out`/input size
  mismatch, or `!(low <= high)`.
- Parameterized Gaussian blur: `gaussian_blur(image, sigma, border)` and
  `gaussian_blur_with(image, sigma, truncate, border)` (plus `_into`
  variants writing to a caller-owned output) derive a normalized separable
  kernel from `sigma`, matching the SciPy / scikit-image convention
  (radius `= round(truncate · sigma)`, default `truncate = 4.0`). The kernel
  is generated allocation-free into a bounded stack buffer; a `sigma` whose
  radius exceeds `MAX_RADIUS` (64, i.e. `sigma > MAX_RADIUS / truncate`)
  panics, as does `sigma <= 0`. The kernel generator is exposed at the image
  layer as `gaussian_kernel_1d`, `gaussian_kernel_size`, `GaussianKernel1D`,
  and the `MAX_RADIUS` bound. The fixed `gaussian_blur_3x3` /
  `gaussian_blur_5x5` paths remain as fast const-sized convenience
  functions.
- `FullRange` conversions completing the const-generic `Mono<N>`
  (`Mono10` / `Mono12` / `Mono14`) coverage: `Mono8/16/32/64 → Mono<N>`
  (e.g. padding an 8-bit reference up to 12-bit) and `Mono<N1> → Mono<N2>`
  (e.g. `Mono10 → Mono12` for mixed-camera pipelines, including the
  equal-depth identity case). The previously shipped
  `Mono<N> → Mono8/16/32/64` direction is unchanged. Rounding is symmetric,
  so a widen-then-narrow round-trip is lossless when the wider depth is a
  superset of the narrower one.

### Changed

- **Breaking:** `ComponentStats::centroid` returns `CoordinateF64` instead
  of `(f64, f64)`. Destructuring call sites (`let (cx, cy) =
  stats.centroid();`) no longer compile; use `let c = stats.centroid();`
  with `c.x` / `c.y`, or `let (cx, cy) = stats.centroid().into();`. The
  sibling `BlobMeasurements::centroid` is new in this release and returns
  the same type, so the two agree.
- **Breaking:** `hysteresis_threshold` / `hysteresis_threshold_into` are
  bound on the new `pixel::SingleChannel` marker instead of
  `HomogeneousPixel`. Passing a multi-channel pixel is now a compile error
  rather than a runtime panic; every single-channel type that previously
  worked still works unchanged.
- **Breaking (numerical, narrow):** the `Magnitude` combine strategy — and
  therefore `gradient_magnitude` and the magnitude stage of `canny` —
  computes `sqrt(a² + b²)` directly instead of calling
  `f32::hypot` / `f64::hypot`. The results are identical for any input
  whose square is representable, which covers gradients of real image
  data; the direct form inlines and autovectorizes where the libm call did
  neither. Inputs large enough to overflow the square (above ≈1.8·10³⁸ for
  `f32`) now yield `inf` where they previously yielded a finite value —
  use the new `MagnitudeHypot` strategy if that matters for your data.
- `canny` no longer materialises an `atan2` gradient-direction image.
  Non-maximum suppression reads the sector it needs straight from
  `gx`/`gy`, removing one transcendental call and one full-image
  allocation per invocation. The output mask is unchanged, and the staged
  `gradient_direction` → `non_maximum_suppression` composition stays
  public for callers who want to inspect the angle map.
- **Breaking:** `gaussian_blur_3x3` and `gaussian_blur_5x5` are now
  **normalized** (kernel sums to 1) and therefore **preserve brightness**,
  matching `box_blur_3x3` / `box_blur_5x5` and every mainstream library.
  Previously they convolved with the raw integer kernels `[1, 2, 1]`
  (sum 16) and `[1, 4, 6, 4, 1]` (sum 256), scaling output brightness by
  ×16 / ×256 and silently saturating into integer output types. Callers
  that relied on the old scaling should divide by 16 / 256, or convolve
  directly with `Neighborhood::gaussian_3x3` / `gaussian_5x5` (the raw
  integer kernels are unchanged and remain available at that layer, where
  the caller owns the scale). The `SeparableKernel::gaussian_3` /
  `gaussian_5` factories are likewise normalized now (weights
  `[0.25, 0.5, 0.25]` and `[0.0625, 0.25, 0.375, 0.25, 0.0625]`).
- Internal (no public behaviour change): the separable convolution path no
  longer materializes its 1-D kernel weights onto the heap. Weights are now
  borrowed as `ImageRef` views and fed to a new no-flip correlation core, with
  true convolution flipping the kernel on the stack via
  `SeparableKernel::flipped`. This removes ~6–8 small per-call allocations from
  `gaussian_blur*`, `box_blur_*`, and `convolve_separable*`, closing the
  kernel-allocation half of the previously documented separable-convolution
  allocation deviation. The image-sized working-set buffers (intermediate +
  accumulator + output) are unchanged; reusing those across calls is the
  deferred follow-up (tracked in OPT-004). The
  `SeparableKernel::to_h_image` / `to_v_image` helpers were removed.
- `hysteresis_threshold_into` builds its weak mask by row iteration rather
  than a per-pixel `pixel_at`, and `non_maximum_suppression` walks
  previous/current/next row slices instead of recomputing a bounds-checked
  index per neighbour. Behaviour is unchanged.

### Fixed

- `BlobMeasurements::eccentricity` documented its range as `[0, 1)`, but a
  straight axis-aligned blob has `λ₂ = 0` and returns exactly `1.0`. The
  range is `[0, 1]`; the doc and its test now say so.
- `gaussian_kernel_size` / the internal radius helper now document that
  they deliberately do **not** enforce `MAX_RADIUS`, unlike
  `gaussian_kernel_1d` and the `gaussian_blur*` family, which panic above
  it. Keeping the size query total is what lets a caller test whether a
  `sigma` is admissible instead of catching a panic.
- Shipped documentation no longer cites `PHILOSOPHY.md` sections or
  internal plan "Decision N" tags. Those files are not part of the
  published crate, so the references dangled on docs.rs; each is replaced
  by the reasoning it stood for.

## [0.2.0] — 2026-06-12

### Added

- `OriginInvariantPixel`: a safe marker trait for pixel types whose
  semantic meaning is invariant under translation of the image origin. It
  is implemented for every shipped pixel family (`Mono*`, `MonoA*`,
  `Rgb*` / `Bgr*`, `Srgb*`, `Indexed8`, `Label32`) and for `bool` (the
  pixel type of `BinaryImage`).
- `SrgbBgr` pixel family: `SrgbBgr8`, `SrgbBgr16`, `SrgbBgra8`,
  `SrgbBgra16` — gamma-encoded sRGB values in BGR channel order, for
  zero-copy interop with OpenCV `Mat` buffers and similar BGR-native
  camera SDKs. These types implement `PlainPixel`, `OriginInvariantPixel`,
  and all relevant conversion paths but deliberately omit `LinearSpace` so
  that bilinear interpolation on gamma-encoded data remains a compile error.
- `transform::resize` module documentation: method selection table
  (`NearestNeighbor` vs `Bilinear`), working doctest showing the correct
  linearize-then-resize pipeline, and a guide to implementing custom resize
  strategies.

### Changed

- **Breaking:** `SubView` / `SubViewMut` — and therefore `roi`, `roi_mut`,
  `tiles`, and `sliding_windows` — are now gated on
  `T: OriginInvariantPixel` instead of `T: Copy`. Ordinary same-pixel-type
  ROI and tiling is available only for pixel types whose meaning survives
  an origin shift, so coordinate-dependent pixels (e.g. future Bayer CFA
  types) can no longer silently produce a phase-shifted view. `ImageView`,
  `ImageViewMut`, `RasterImage`, `ContiguousImage`, and the (ungated)
  `IntoTilesMut` are unchanged and remain available for any `T: Copy`.
  Code that used these APIs on raw channel images such as `Image<u8>`
  should switch to a real pixel type such as `Mono8` (or `bool` for binary
  images).
- **Breaking:** Renamed `SubView::into_tiles` to `SubView::tiles`. The
  method borrows `&self` and returns a borrowing iterator, so the
  `into_*` prefix (which by convention signals a consuming `self`-by-value
  conversion) was misleading and inconsistent with the sibling
  `SubView::sliding_windows`. There is no deprecated alias; update call
  sites from `img.into_tiles(size)` to `img.tiles(size)`.
- `#![warn(missing_docs)]` promoted to `#![deny(missing_docs)]`. All
  public API items now have documentation; the deny lint enforces that
  new public items ship with docs.
- `transform` module overview rewritten with task-oriented section headings
  ("Geometry and flips", "Pixel conversion", "Image arithmetic",
  "Neighbourhood transforms") replacing the opaque "Level 0–3" numbering.
  The quick-start lookup table and submodule links are unchanged.
- README install instructions changed from a pinned `[dependencies]` TOML
  snippet to `cargo add fovea` so the snippet stays accurate across
  releases without manual maintenance.

### Fixed

- Renamed `analyze/histogram/histogram.rs` → `analyze/histogram/engine.rs`
  to eliminate the `clippy::module_inception` warning (module named the
  same as its parent). Follows the existing `analyze/integral/engine.rs`
  convention. The public API is unchanged — `Histogram` is still re-exported
  at `fovea::analyze::histogram::Histogram`.
- Eliminated all remaining `cargo clippy` warnings:
  - Five `needless_range_loop` instances in `image/sequential.rs` tests
    refactored to `for (x, &pixel) in row.iter().enumerate()`.
  - One `needless_range_loop` in `benches/geometry.rs` refactored to
    `for (x_out, pixel) in dst.iter_mut().enumerate()`.
  - `drop_non_drop` at `sequential.rs` — suppressed with a scoped
    `#[allow]`; the explicit `drop(view)` is intentional (it ends the
    borrow, making `data` readable on the next line).
  - Four `neg_cmp_op_on_partial_ord` instances in `pixel/tests.rs` —
    suppressed with a scoped `#[allow]`; these tests deliberately assert
    that `NaN` comparisons return `false`, which is the correct IEEE 754
    behaviour the tests are verifying.

## [0.1.1] — 2026-05-29

First real public release. `0.1.0` was a name-reservation placeholder
published from an empty source tree; this is the first version with
actual functionality.

### Added

- Initial public release of the `fovea` computer-vision library.
- Core image types: `Image`, `ImageRef`, `ImageRefMut`, `ImageArray`,
  `ContiguousImage`, `PlainImage`, `PlainImageMut`, `SubView`,
  `SubViewMut`, `Neighborhood`, `Kernel`, `ImagePlanes`.
- Trait-based access via `ImageView` and `ImageViewMut`.
- Pixel types with explicit colour-space and channel semantics
  (`Srgb8`, `Srgba8`, `Rgb8`, `Mono<BITS>`, `MonoF32`, `RgbF32`, …).
- Derive macros (`PlainPixel`, `HomogeneousPixel`, `LinearPixel`,
  `ZeroablePixel`) re-exported from `fovea-derive`.
- `transform` module:
  - Unary pixel transforms (`convert_image` with strategies like
    `Luminance`, `SrgbGamma`, `Narrow`, `Invert`, `Clamp`, `Lut`).
  - Binary pixel transforms (`combine_images` with strategies like
    `PixelAdd`, `AbsDiff`, `Blend`).
  - Neighbourhood transforms (`fold_neighborhood`,
    `map_neighborhood`) for convolution, separable filters,
    morphology, and median filtering.
  - Geometric transforms (resize, flip, rotate).
- `analyze` module: histograms, integral images / summed-area tables,
  connected components, statistics.
- `border` module: explicit border policies for neighbourhood
  operations.
- Three-tier error convention: `Option` for absence,
  `Result<T, Error>` for caller-data failures, `panic!` for
  programmer bugs.

[0.6.0]: https://github.com/karhunen-loeve/fovea/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/karhunen-loeve/fovea/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/karhunen-loeve/fovea/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/karhunen-loeve/fovea/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/karhunen-loeve/fovea/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/karhunen-loeve/fovea/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/karhunen-loeve/fovea/releases/tag/v0.1.1

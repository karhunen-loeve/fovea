# fovea

[![Crates.io](https://img.shields.io/crates/v/fovea.svg)](https://crates.io/crates/fovea)
[![Documentation](https://docs.rs/fovea/badge.svg)](https://docs.rs/fovea)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/karhunen-loeve/fovea/blob/main/LICENSE)

`fovea` is an image processing and machine vision library for Rust. Its pixel types know their colorspace, their channel order and their byte layout. So when you mix them up, the compiler tells you.

Maybe you have seen one of these bugs:

- Someone passed BGR where the code expected RGB.
- An sRGB image was resized with bilinear interpolation, and the result came out too dark.
- A camera buffer was read as "probably 16-bit grayscale". It was not.

In fovea, none of these compile. `Bgr8` and `Rgb8` are different types. Bilinear resize only accepts linear-light pixels. And every pixel type spells out its byte layout.

## What is in the crate

- **Images and pixels.** Owned images and borrowed views. Zero-copy ROIs, tiles and image pyramids. Pixel types for mono, RGB, BGR, sRGB, alpha, Bayer raw, labels and complex values, and `Mono<12>` for 12-bit cameras.
- **Transforms.** Pixel conversions, resize, affine and homography warps, remap. Convolution, Gaussian and median filters, Sobel, Canny, morphology. Demosaicing and template matching.
- **Analysis.** Histograms, Otsu and adaptive thresholds, connected components, contours. Image statistics, moments and SSIM.
- **Features.** Structure-tensor and FAST corners, refined to sub-pixel accuracy.
- **Metrology.** Calipers that find edges to a fraction of a pixel. Line, circle and ellipse fits that handle outliers. Pixels to millimetres, and lens correction.
- **Frequency domain.** The DFT, filters on spectra, and phase correlation for sub-pixel shifts. FFT convolution for large kernels.
- **Drawing.** Lines, rectangles, circles, crosshairs and text, for marking up your results.

The core crate has no third-party dependencies. For reading and writing image files, add `fovea-io`.

## The compiler catches the image bug

Here is the resize bug from above. Nearest-neighbor resize only copies pixels, so it works fine on sRGB. Bilinear resize mixes neighboring pixels. That only gives the right result in linear light, so you decode first:

```rust
use fovea::Size;
use fovea::image::{Image, ImageView};
use fovea::pixel::{RgbF32, Srgb8};
use fovea::transform::{Bilinear, NearestNeighbor, SrgbGamma, convert_image, resize};

fn main() -> Result<(), fovea::Error> {
    let srgb = Image::generate(4, 3, |x, y| {
        Srgb8::new((x * 40) as u8, (y * 60) as u8, 128)
    });

    // Nearest neighbor copies samples, so sRGB input is fine.
    let preview: Image<Srgb8> = resize(&srgb, Size::new(8, 6), NearestNeighbor)?;
    assert_eq!(preview.size(), Size::new(8, 6));

    // Bilinear blends samples, so decode to linear light first.
    let linear: Image<RgbF32> = convert_image(&srgb, SrgbGamma);
    let resized: Image<RgbF32> = resize(&linear, Size::new(8, 6), Bilinear)?;
    assert_eq!(resized.size(), Size::new(8, 6));
    Ok(())
}
```

Forget the decode, and the code does not compile:

```compile_fail
use fovea::Size;
use fovea::image::Image;
use fovea::pixel::Srgb8;
use fovea::transform::{Bilinear, resize};

let srgb = Image::fill(4, 3, Srgb8::new(128, 64, 32));

// Error: Bilinear needs LinearSpace pixels, and Srgb8 is gamma-encoded.
let resized = resize(&srgb, Size::new(8, 6), Bilinear);
```

Note that `Rgb8` and `Srgb8` look the same in memory: three bytes each. But `Rgb8` holds linear light and `Srgb8` holds gamma-encoded values. Operations that blend pixels take the first one and refuse the second.

The rest of the crate works the same way. A conversion that loses information has a name, like `Narrow` or `Luminance`, so you can see it in the code. A point in pixels and a point in millimetres have different types. So do a camera image and the same image after lens correction.

## When to use fovea

- You read pixel data straight from industrial, scientific or machine-vision cameras.
- Correct results matter more than convenience. Think inspection, metrology, robotics, medical or lab automation.
- You want the compiler to keep a whole team honest about colorspaces and pixel formats.
- You hand image buffers to a camera SDK, a GPU or C code, and the byte layout has to be right.

## When to use something else

- For real-time video decoding, use FFmpeg bindings.
- For deep learning, use `candle`, `ort` or the tensor runtime you already have.
- For many file formats behind a simple API, or a quick JPEG resize in a web app, use the `image` crate.

## Install

```sh
cargo add fovea
cargo add fovea-io --features png   # for PNG, JPEG or BMP files
```

Then head to the [getting-started guide](https://docs.rs/fovea/latest/fovea/guide/index.html) on docs.rs. It builds a first pipeline with you. From there, you can read about [choosing a pixel type](https://docs.rs/fovea/latest/fovea/guide/pixel_types/index.html), [camera buffers](https://docs.rs/fovea/latest/fovea/guide/camera_buffers/index.html) and [large images](https://docs.rs/fovea/latest/fovea/guide/large_images/index.html). There is also a [FAQ](https://docs.rs/fovea/latest/fovea/guide/faq/index.html).

## Crate ecosystem

| Crate | Purpose |
|---|---|
| `fovea` | Images, pixels, transforms, analysis and measurement. |
| `fovea-io` | PNG, JPEG and BMP files. Each codec is a feature. |
| `fovea-display` | Showing images on screen, and debug windows. |
| `fovea-derive` | Derive macros. You get them through `fovea`. |

For complete programs that use several crates together, see the [fovea-examples](https://github.com/karhunen-loeve/fovea-examples) repository.

## Further reading

The author writes about computer vision bugs and the math behind them at [karhunen-loeve.github.io](https://karhunen-loeve.github.io/):

- [The Blue Face Bug](https://karhunen-loeve.github.io/01-rgb-bgr-the-blue-face-bug.html): three bytes do not tell you which channel comes first.
- [128 Is Not the Middle](https://karhunen-loeve.github.io/02-gamma-blind-interpolation.html): the average of black and white is 188. Every naive resize, blur and blend gets this wrong.
- [Climbing the Pyramid](https://karhunen-loeve.github.io/03-pyramids-and-scale-space.html): what goes wrong when you shrink an image step by step, and where your coordinates drift.
- [Fourier Is the Eigenbasis of Convolution](https://karhunen-loeve.github.io/04-fourier-is-the-eigenbasis-of-convolution.html): why an FFT blur moves structures from the right edge over to the left.

You can also try fovea in your browser. The [FAST corners](https://karhunen-loeve.github.io/tools/fast-corners.html) demo runs the crate as WebAssembly. Your image never leaves your machine.

## License

Licensed under the [MIT License](https://github.com/karhunen-loeve/fovea/blob/main/LICENSE).

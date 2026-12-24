//! Test support for the measure module: a flat part rendered at a known
//! pose, as the ground truth an accuracy claim is measured against.
//!
//! The image is computed from the scene, never drawn and then blurred. A
//! part is a union of rectangles, with solid disks and round holes. Each
//! rectangle is rendered as its exact convolution with a Gaussian of the
//! stated sigma, which has a closed form, so the edges carry no
//! rasterization or interpolation error and the blur keeps the area and
//! the centroid of the part. A disk has a radial profile of the same
//! error-function shape around its radius, which keeps its centre exactly.
//!
//! Pixel centres lie at integer coordinates, as everywhere in the crate,
//! and a pixel holds the value of the blurred scene at its centre.
//!
//! The disturbances are a lighting gradient, a straight occluder that
//! covers a requested share of the outline, and seeded Gaussian noise.
//!
//! Nothing here is public. The noise algorithm and every default may
//! change; a test asserts tolerances, never the bits of a noisy image.

use crate::Angle;
use crate::frequency::testing::Rng;
use crate::image::Image;
use crate::pixel::{Mono8, MonoF32};

/// The Gaussian distribution function, by Abramowitz and Stegun 7.1.26.
/// The absolute error is below 1.5e-7, far below one grey level of an
/// 8-bit image.
pub(crate) fn phi(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = 1.0 - poly * (-z * z).exp();
    0.5 * (1.0 + if x < 0.0 { -erf } else { erf })
}

/// An axis-aligned rectangle in the frame of the part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rect {
    pub(crate) x0: f64,
    pub(crate) x1: f64,
    pub(crate) y0: f64,
    pub(crate) y1: f64,
}

impl Rect {
    /// The rectangle around `center` with the half sides `half`.
    pub(crate) fn centered(center: [f64; 2], half: [f64; 2]) -> Self {
        Self {
            x0: center[0] - half[0],
            x1: center[0] + half[0],
            y0: center[1] - half[1],
            y1: center[1] + half[1],
        }
    }

    fn intersection(self, other: Rect) -> Option<Rect> {
        let r = Rect {
            x0: self.x0.max(other.x0),
            x1: self.x1.min(other.x1),
            y0: self.y0.max(other.y0),
            y1: self.y1.min(other.y1),
        };
        (r.x0 < r.x1 && r.y0 < r.y1).then_some(r)
    }

    fn area(self) -> f64 {
        (self.x1 - self.x0) * (self.y1 - self.y0)
    }

    fn center(self) -> [f64; 2] {
        [0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)]
    }

    fn contains(self, p: [f64; 2]) -> bool {
        self.x0 < p[0] && p[0] < self.x1 && self.y0 < p[1] && p[1] < self.y1
    }

    /// The rectangle convolved with a Gaussian of `sigma`, at `p`.
    fn coverage(self, p: [f64; 2], sigma: f64) -> f64 {
        (phi((p[0] - self.x0) / sigma) - phi((p[0] - self.x1) / sigma))
            * (phi((p[1] - self.y0) / sigma) - phi((p[1] - self.y1) / sigma))
    }

    /// Points on the four sides with their outward normals, about
    /// `spacing` apart. The corners themselves are never sampled.
    fn outline(self, spacing: f64, out: &mut Vec<([f64; 2], [f64; 2])>) {
        let corners = [
            [self.x0, self.y0],
            [self.x1, self.y0],
            [self.x1, self.y1],
            [self.x0, self.y1],
        ];
        // With y pointing down this order runs clockwise on screen, and
        // the outward normal of a side is its direction turned back by a
        // quarter turn: (dx, dy) to (dy, -dx).
        for k in 0..4 {
            let (a, b) = (corners[k], corners[(k + 1) % 4]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let length = dx.hypot(dy);
            let steps = (length / spacing).ceil().max(1.0) as usize;
            let normal = [dy / length, -dx / length];
            for i in 0..steps {
                let t = (i as f64 + 0.5) / steps as f64;
                out.push(([a[0] + t * dx, a[1] + t * dy], normal));
            }
        }
    }
}

/// A disk in the frame of the part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Disk {
    pub(crate) center: [f64; 2],
    pub(crate) radius: f64,
}

impl Disk {
    fn distance_from_center(self, p: [f64; 2]) -> f64 {
        (p[0] - self.center[0]).hypot(p[1] - self.center[1])
    }

    fn contains(self, p: [f64; 2]) -> bool {
        self.distance_from_center(p) < self.radius
    }

    /// One inside, zero outside, with the error-function profile of
    /// `sigma` across the radius.
    fn coverage(self, p: [f64; 2], sigma: f64) -> f64 {
        phi((self.radius - self.distance_from_center(p)) / sigma)
    }

    /// The integral of [`Self::coverage`] over the plane: π(r² + σ²), for
    /// a radius of several sigma.
    fn mass(self, sigma: f64) -> f64 {
        std::f64::consts::PI * (self.radius * self.radius + sigma * sigma)
    }

    /// Points on the circle with the normals pointing away from the
    /// centre, about `spacing` apart.
    fn outline(self, spacing: f64, out: &mut Vec<([f64; 2], [f64; 2])>) {
        let steps = (std::f64::consts::TAU * self.radius / spacing)
            .ceil()
            .max(8.0) as usize;
        for i in 0..steps {
            let (sin, cos) = ((i as f64 + 0.5) / steps as f64 * std::f64::consts::TAU).sin_cos();
            out.push((
                [
                    self.center[0] + self.radius * cos,
                    self.center[1] + self.radius * sin,
                ],
                [cos, sin],
            ));
        }
    }
}

/// A flat part: the union of its rectangles and solid disks, minus its
/// holes. The origin of its frame is the reference point a pose places.
///
/// What the caller keeps to: the rectangles may overlap each other, a
/// solid disk touches nothing else, and a hole lies inside the material,
/// several sigma from any other edge.
#[derive(Clone, Debug)]
pub(crate) struct Part {
    rects: Vec<Rect>,
    disks: Vec<Disk>,
    holes: Vec<Disk>,
}

impl Part {
    pub(crate) fn new(rects: Vec<Rect>, disks: Vec<Disk>, holes: Vec<Disk>) -> Self {
        assert!(rects.len() <= 8, "the union is expanded over every subset");
        Self {
            rects,
            disks,
            holes,
        }
    }

    /// A bracket with two arms of different length, steps where they
    /// meet, and a hole in the long arm. It has no symmetry, so its angle
    /// is unambiguous over the full turn.
    ///
    /// It spans x from -32 to 32 and y from -12 to 48.
    pub(crate) fn bracket() -> Self {
        Self::new(
            vec![
                Rect::centered([2.0, 0.0], [30.0, 10.0]),
                Rect::centered([-22.0, 18.0], [10.0, 30.0]),
            ],
            Vec::new(),
            vec![Disk {
                center: [18.0, 0.0],
                radius: 5.0,
            }],
        )
    }

    /// A rectangle about the origin: it maps to itself after half a turn.
    pub(crate) fn rectangle(half_width: f64, half_height: f64) -> Self {
        Self::new(
            vec![Rect::centered([0.0, 0.0], [half_width, half_height])],
            Vec::new(),
            Vec::new(),
        )
    }

    /// A square about the origin: it maps to itself after a quarter turn.
    pub(crate) fn square(half_side: f64) -> Self {
        Self::rectangle(half_side, half_side)
    }

    /// A disk about the origin: it looks the same at every angle.
    pub(crate) fn disk(radius: f64) -> Self {
        Self::new(
            Vec::new(),
            vec![Disk {
                center: [0.0, 0.0],
                radius,
            }],
            Vec::new(),
        )
    }

    /// Calls `term` with every signed rectangle of the union's expansion
    /// by inclusion and exclusion: the rectangles themselves count once,
    /// the overlap of two is taken away, of three added back, and so on.
    fn expansion(&self, mut term: impl FnMut(f64, Rect)) {
        for subset in 1usize..(1 << self.rects.len()) {
            let mut overlap: Option<Rect> = None;
            let mut empty = false;
            for (i, &r) in self.rects.iter().enumerate() {
                if subset & (1 << i) == 0 {
                    continue;
                }
                overlap = match overlap {
                    None => Some(r),
                    Some(o) => o.intersection(r),
                };
                if overlap.is_none() {
                    empty = true;
                    break;
                }
            }
            if empty {
                continue;
            }
            let sign = if subset.count_ones() % 2 == 1 {
                1.0
            } else {
                -1.0
            };
            term(sign, overlap.expect("a non-empty subset has an overlap"));
        }
    }

    /// How much of the blurred part lies at `p`, a point of the part's
    /// frame: one deep inside, zero far outside.
    pub(crate) fn coverage(&self, p: [f64; 2], sigma: f64) -> f64 {
        let mut value = 0.0;
        self.expansion(|sign, r| value += sign * r.coverage(p, sigma));
        for d in &self.disks {
            value += d.coverage(p, sigma);
        }
        for h in &self.holes {
            value -= h.coverage(p, sigma);
        }
        value
    }

    /// The integral of [`Self::coverage`] over the plane and its centroid,
    /// from the areas of the pieces. The blur moves neither, except that a
    /// disk gains πσ².
    pub(crate) fn mass_and_centroid(&self, sigma: f64) -> (f64, [f64; 2]) {
        let (mut mass, mut mx, mut my) = (0.0, 0.0, 0.0);
        let mut add = |m: f64, c: [f64; 2]| {
            mass += m;
            mx += m * c[0];
            my += m * c[1];
        };
        self.expansion(|sign, r| add(sign * r.area(), r.center()));
        for d in &self.disks {
            add(d.mass(sigma), d.center);
        }
        for h in &self.holes {
            add(-h.mass(sigma), h.center);
        }
        (mass, [mx / mass, my / mass])
    }

    /// Whether `p` lies in the material of the unblurred part.
    pub(crate) fn contains(&self, p: [f64; 2]) -> bool {
        (self.rects.iter().any(|r| r.contains(p)) || self.disks.iter().any(|d| d.contains(p)))
            && !self.holes.iter().any(|h| h.contains(p))
    }

    /// Points on the outline of the unblurred part, about `spacing`
    /// apart, each with the unit normal that points from the material to
    /// the background. Sides that lie inside the union are left out.
    pub(crate) fn outline(&self, spacing: f64) -> Vec<([f64; 2], [f64; 2])> {
        let mut candidates = Vec::new();
        for r in &self.rects {
            r.outline(spacing, &mut candidates);
        }
        for d in &self.disks {
            d.outline(spacing, &mut candidates);
        }
        let solid = candidates.len();
        for h in &self.holes {
            h.outline(spacing, &mut candidates);
        }
        // Out of a hole the material lies away from the centre.
        for (_, n) in &mut candidates[solid..] {
            *n = [-n[0], -n[1]];
        }
        const STEP: f64 = 1e-6;
        candidates.retain(|&(p, n)| {
            self.contains([p[0] - STEP * n[0], p[1] - STEP * n[1]])
                && !self.contains([p[0] + STEP * n[0], p[1] + STEP * n[1]])
        });
        candidates
    }
}

/// Where the part lies in the image: its reference point at `(x, y)`,
/// turned by `angle` and enlarged by `scale`.
///
/// The angle turns the `x` axis towards the `y` axis, clockwise on screen,
/// as [`Similarity`](crate::geometry::Similarity) does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) angle: Angle,
    pub(crate) scale: f64,
}

impl Pose {
    pub(crate) fn new(x: f64, y: f64, degrees: f64, scale: f64) -> Self {
        assert!(scale > 0.0 && scale.is_finite());
        Self {
            x,
            y,
            angle: Angle::from_degrees(degrees).expect("a finite angle"),
            scale,
        }
    }

    /// A direction of the part's frame, in the image.
    pub(crate) fn turn(self, v: [f64; 2]) -> [f64; 2] {
        let (sin, cos) = self.angle.radians().sin_cos();
        [cos * v[0] - sin * v[1], sin * v[0] + cos * v[1]]
    }

    /// A point of the part's frame, in the image.
    pub(crate) fn to_image(self, p: [f64; 2]) -> [f64; 2] {
        let r = self.turn(p);
        [self.scale * r[0] + self.x, self.scale * r[1] + self.y]
    }

    /// A point of the image, in the part's frame.
    pub(crate) fn to_part(self, q: [f64; 2]) -> [f64; 2] {
        let (sin, cos) = self.angle.radians().sin_cos();
        let (dx, dy) = (q[0] - self.x, q[1] - self.y);
        [
            (cos * dx + sin * dy) / self.scale,
            (-sin * dx + cos * dy) / self.scale,
        ]
    }
}

/// A point of the part's outline in the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OutlinePoint {
    pub(crate) position: [f64; 2],
    /// The unit normal, from the material to the background.
    pub(crate) normal: [f64; 2],
}

/// A straight occluder: everything on one side of a line has one grey.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Occluder {
    /// The unit normal of the line, pointing into the covered side.
    normal: [f64; 2],
    /// A point `p` is covered where `normal · p` exceeds this.
    offset: f64,
    level: f64,
}

/// A part at a pose, and everything that disturbs its image.
///
/// Grey values are fractions of full scale: 0 is black and 1 is white.
#[derive(Clone, Debug)]
pub(crate) struct Scene {
    part: Part,
    pose: Pose,
    width: usize,
    height: usize,
    background: f64,
    foreground: f64,
    blur: f64,
    lighting: [f64; 2],
    occluder: Option<Occluder>,
    noise: Option<(f64, u64)>,
}

impl Scene {
    /// The outline spacing, in pixels, at which an occluder counts the
    /// share it covers.
    const SHARE_SPACING: f64 = 0.25;

    /// A light part (0.8) on a dark background (0.2), blurred with a
    /// sigma of one pixel, undisturbed.
    pub(crate) fn new(part: Part, pose: Pose, width: usize, height: usize) -> Self {
        Self {
            part,
            pose,
            width,
            height,
            background: 0.2,
            foreground: 0.8,
            blur: 1.0,
            lighting: [0.0, 0.0],
            occluder: None,
            noise: None,
        }
    }

    /// The grey of the background and of the part.
    pub(crate) fn with_levels(mut self, background: f64, foreground: f64) -> Self {
        self.background = background;
        self.foreground = foreground;
        self
    }

    /// The sigma of the blur, in pixels of the image at every scale.
    pub(crate) fn with_blur(mut self, sigma: f64) -> Self {
        assert!(sigma > 0.0 && sigma.is_finite());
        self.blur = sigma;
        self
    }

    /// A lighting gradient: the brightness changes by the fractions
    /// `per_pixel_x` and `per_pixel_y` per pixel, about the image centre.
    pub(crate) fn with_lighting(mut self, per_pixel_x: f64, per_pixel_y: f64) -> Self {
        self.lighting = [per_pixel_x, per_pixel_y];
        self
    }

    /// Covers `share` of the part's outline with a straight occluder of
    /// the grey `level`. The occluder comes in along `degrees`: at 0 it
    /// covers the points of largest `x` first.
    ///
    /// The line is placed between two outline points, so the covered share
    /// is the requested one to within one point; [`Self::covered_share`]
    /// reports it.
    pub(crate) fn with_occlusion(mut self, share: f64, degrees: f64, level: f64) -> Self {
        assert!((0.0..=1.0).contains(&share));
        let (sin, cos) = degrees.to_radians().sin_cos();
        let normal = [cos, sin];
        let mut along: Vec<f64> = self
            .outline(Self::SHARE_SPACING)
            .iter()
            .map(|p| normal[0] * p.position[0] + normal[1] * p.position[1])
            .collect();
        along.sort_by(|a, b| b.total_cmp(a));
        let covered = (share * along.len() as f64).round() as usize;
        let offset = if covered == 0 {
            along[0] + 1.0
        } else if covered == along.len() {
            along[covered - 1] - 1.0
        } else {
            0.5 * (along[covered - 1] + along[covered])
        };
        self.occluder = Some(Occluder {
            normal,
            offset,
            level,
        });
        self
    }

    /// Gaussian noise of the standard deviation `sigma`, a fraction of
    /// full scale, drawn from the generator seeded with `seed`.
    pub(crate) fn with_noise(mut self, sigma: f64, seed: u64) -> Self {
        self.noise = Some((sigma, seed));
        self
    }

    pub(crate) fn pose(&self) -> Pose {
        self.pose
    }

    /// The outline of the part in the image, about `spacing` pixels
    /// apart, whether an occluder covers a point or not.
    pub(crate) fn outline(&self, spacing: f64) -> Vec<OutlinePoint> {
        self.part
            .outline(spacing / self.pose.scale)
            .into_iter()
            .map(|(p, n)| OutlinePoint {
                position: self.pose.to_image(p),
                normal: self.pose.turn(n),
            })
            .collect()
    }

    fn covers(&self, p: [f64; 2]) -> bool {
        self.occluder
            .is_some_and(|o| o.normal[0] * p[0] + o.normal[1] * p[1] > o.offset)
    }

    /// The share of the outline that lies under the occluder.
    pub(crate) fn covered_share(&self) -> f64 {
        let outline = self.outline(Self::SHARE_SPACING);
        let covered = outline.iter().filter(|p| self.covers(p.position)).count();
        covered as f64 / outline.len() as f64
    }

    /// The scene at the image position `(x, y)`, without noise.
    pub(crate) fn value(&self, x: f64, y: f64) -> f64 {
        // A Gaussian of sigma in the image is one of sigma / scale in the
        // frame of the part, since the pose keeps shapes.
        let coverage = self
            .part
            .coverage(self.pose.to_part([x, y]), self.blur / self.pose.scale);
        let mut value = self.background + (self.foreground - self.background) * coverage;
        if let Some(o) = self.occluder {
            let depth = o.normal[0] * x + o.normal[1] * y - o.offset;
            let cover = phi(depth / self.blur);
            value = value * (1.0 - cover) + o.level * cover;
        }
        let cx = (self.width as f64 - 1.0) / 2.0;
        let cy = (self.height as f64 - 1.0) / 2.0;
        value * (1.0 + self.lighting[0] * (x - cx) + self.lighting[1] * (y - cy))
    }

    /// One standard normal value per pixel, row by row: Box and Muller's
    /// transform of two uniform values of the seeded generator.
    fn noise_field(&self) -> Vec<f64> {
        let Some((sigma, seed)) = self.noise else {
            return vec![0.0; self.width * self.height];
        };
        let mut rng = Rng::new(seed);
        (0..self.width * self.height)
            .map(|_| {
                let u1 = 1.0 - 0.5 * (rng.value() + 1.0);
                let u2 = 0.5 * (rng.value() + 1.0);
                sigma * (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
            })
            .collect()
    }

    /// The profile of a disk is one at its centre only if the radius is
    /// several sigma; below four the stated area of a disk no longer holds.
    fn check(&self) {
        let sigma = self.blur / self.pose.scale;
        for d in self.part.disks.iter().chain(&self.part.holes) {
            assert!(
                d.radius >= 4.0 * sigma,
                "a disk of radius {} is too small for a blur of {sigma} in its frame",
                d.radius
            );
        }
    }

    fn sample(&self, noise: &[f64], x: usize, y: usize) -> f64 {
        self.value(x as f64, y as f64) + noise[y * self.width + x]
    }

    /// The image as floating point, 0 black and 1 white, not clamped.
    pub(crate) fn render(&self) -> Image<MonoF32> {
        self.check();
        let noise = self.noise_field();
        Image::generate(self.width, self.height, |x, y| {
            MonoF32::new(self.sample(&noise, x, y) as f32)
        })
    }

    /// The image as a camera delivers it: 8 bits, rounded and clamped.
    pub(crate) fn render_mono8(&self) -> Image<Mono8> {
        self.check();
        let noise = self.noise_field();
        Image::generate(self.width, self.height, |x, y| {
            Mono8::new(
                (self.sample(&noise, x, y) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::statistics::image_moments;
    use crate::geometry::{AffineMap, Similarity, Vector};
    use crate::image::ImageView;
    use crate::{Pixels, Point};

    /// The sum of the scene over every pixel and its centroid, for a
    /// scene of background 0 and foreground 1.
    fn mass_and_centroid(scene: &Scene) -> (f64, [f64; 2]) {
        let (mut m, mut mx, mut my) = (0.0, 0.0, 0.0);
        for y in 0..scene.height {
            for x in 0..scene.width {
                let v = scene.value(x as f64, y as f64);
                m += v;
                mx += v * x as f64;
                my += v * y as f64;
            }
        }
        (m, [mx / m, my / m])
    }

    fn silhouette(part: Part, pose: Pose) -> Scene {
        Scene::new(part, pose, 240, 240).with_levels(0.0, 1.0)
    }

    #[test]
    fn phi_is_the_normal_distribution_function() {
        assert!((phi(0.0) - 0.5).abs() < 1e-8);
        // Tabulated values.
        assert!((phi(1.0) - 0.841_344_746).abs() < 2e-7);
        assert!((phi(-2.0) - 0.022_750_132).abs() < 2e-7);
        assert!((phi(1.3) + phi(-1.3) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn a_straight_edge_crosses_half_height_at_its_stated_position() {
        // The left side of the rectangle sits at x = 60.3 - 40 = 20.3.
        let scene = Scene::new(
            Part::rectangle(40.0, 60.0),
            Pose::new(60.3, 120.0, 0.0, 1.0),
            240,
            240,
        )
        .with_blur(1.5);
        assert!((scene.value(20.3, 120.0) - 0.5).abs() < 1e-7);
        // One sigma into the part: Φ(1) of the way up.
        let expected = 0.2 + 0.6 * 0.841_344_746;
        assert!((scene.value(21.8, 120.0) - expected).abs() < 1e-6);
        assert!((scene.value(5.0, 120.0) - 0.2).abs() < 1e-9);
        assert!((scene.value(60.0, 120.0) - 0.8).abs() < 1e-9);
    }

    #[test]
    fn the_bracket_has_the_area_its_pieces_add_up_to() {
        // Two arms of 60 x 20, an overlap of 16 x 20, and a hole of
        // radius 5 that the profile of sigma 1 counts as π·26.
        let (mass, centroid) = Part::bracket().mass_and_centroid(1.0);
        let expected = 2400.0 - 320.0 - std::f64::consts::PI * 26.0;
        assert!((mass - expected).abs() < 1e-9, "{mass}");
        let cx = (1200.0 * 2.0 - 1200.0 * 22.0 + 320.0 * 20.0 - std::f64::consts::PI * 26.0 * 18.0)
            / expected;
        let cy = 1200.0 * 18.0 / expected;
        assert!((centroid[0] - cx).abs() < 1e-12 && (centroid[1] - cy).abs() < 1e-12);
    }

    #[test]
    fn the_blur_keeps_the_area_and_the_centroid_at_any_pose() {
        // The check that makes the image a ground truth: summed over the
        // pixels, the rendered part has the area and the centroid that
        // follow from its geometry and the stated pose, at sub-pixel
        // positions, odd angles and several scales.
        for (pose, blur) in [
            (Pose::new(120.0, 100.0, 0.0, 1.0), 1.0),
            (Pose::new(118.37, 101.62, 23.7, 1.0), 1.0),
            (Pose::new(121.9, 99.05, -141.3, 1.25), 0.8),
            (Pose::new(119.5, 112.25, 90.0, 0.8), 1.0),
        ] {
            let scene = silhouette(Part::bracket(), pose).with_blur(blur);
            let (mass, centroid) = mass_and_centroid(&scene);
            let (part_mass, part_centroid) = Part::bracket().mass_and_centroid(blur / pose.scale);
            let expected = pose.to_image(part_centroid);
            assert!(
                (mass - part_mass * pose.scale * pose.scale).abs() < 2e-3,
                "{pose:?}: mass {mass}"
            );
            assert!(
                (centroid[0] - expected[0]).abs() < 2e-6
                    && (centroid[1] - expected[1]).abs() < 2e-6,
                "{pose:?}: centroid {centroid:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn a_disk_keeps_its_centre_and_gains_sigma_squared() {
        let pose = Pose::new(117.31, 122.84, 37.0, 1.0);
        let scene = silhouette(Part::disk(30.0), pose).with_blur(1.5);
        let (mass, centroid) = mass_and_centroid(&scene);
        let expected = std::f64::consts::PI * (900.0 + 2.25);
        assert!((mass - expected).abs() < 2e-3, "{mass} vs {expected}");
        assert!((centroid[0] - 117.31).abs() < 2e-6 && (centroid[1] - 122.84).abs() < 2e-6);
    }

    #[test]
    fn the_pose_turns_the_way_the_crate_turns() {
        let pose = Pose::new(31.5, -4.25, 33.0, 1.7);
        let crate_map = Similarity::<Pixels, Pixels>::try_new(
            pose.scale,
            pose.angle,
            Vector::new(pose.x, pose.y),
        )
        .unwrap();
        for p in [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [-3.5, 7.25]] {
            let mine = pose.to_image(p);
            let theirs = crate_map.map_point(Point::new(p[0], p[1]));
            assert!((mine[0] - theirs.x).abs() < 1e-12 && (mine[1] - theirs.y).abs() < 1e-12);
            let back = pose.to_part(mine);
            assert!((back[0] - p[0]).abs() < 1e-12 && (back[1] - p[1]).abs() < 1e-12);
        }
        // A quarter turn takes the x axis onto the y axis, which points
        // down in an image.
        let quarter = Pose::new(0.0, 0.0, 90.0, 1.0).turn([1.0, 0.0]);
        assert!(quarter[0].abs() < 1e-15 && (quarter[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn the_crate_measures_the_centroid_the_pose_states() {
        // The same check through the rendered `f32` image and the crate's
        // own moments.
        let pose = Pose::new(118.37, 101.62, 23.7, 1.0);
        let image = silhouette(Part::bracket(), pose).render();
        let centroid = image_moments(&image).centroid().unwrap();
        let expected = pose.to_image(Part::bracket().mass_and_centroid(1.0).1);
        assert!(
            (centroid.x - expected[0]).abs() < 1e-4 && (centroid.y - expected[1]).abs() < 1e-4,
            "{centroid:?} vs {expected:?}"
        );
    }

    #[test]
    fn the_outline_lies_at_half_height_and_its_normals_point_out() {
        let pose = Pose::new(118.37, 101.62, 23.7, 1.3);
        let scene = silhouette(Part::bracket(), pose);
        let outline = scene.outline(1.0);
        // The perimeter of the bracket is 2·(64 + 60) + 4 for the two
        // steps, plus the hole.
        let perimeter = (252.0 + std::f64::consts::TAU * 5.0) * pose.scale;
        assert!((outline.len() as f64 - perimeter).abs() < 0.03 * perimeter);

        let mut straight = 0;
        for point in &outline {
            let [x, y] = point.position;
            let value = scene.value(x, y);
            // A straight side reads one half; an outer corner pulls the
            // value down to a quarter, an inner one up to three quarters.
            assert!((0.24..0.76).contains(&value), "{point:?}: {value}");
            let length = point.normal[0].hypot(point.normal[1]);
            assert!((length - 1.0).abs() < 1e-12);
            if (value - 0.5).abs() < 1e-4 {
                straight += 1;
                // The grey falls along the normal, and only along it.
                let h = 1e-3;
                let gx = (scene.value(x + h, y) - scene.value(x - h, y)) / (2.0 * h);
                let gy = (scene.value(x, y + h) - scene.value(x, y - h)) / (2.0 * h);
                let cosine = (gx * point.normal[0] + gy * point.normal[1]) / gx.hypot(gy);
                assert!(cosine < -0.999, "{point:?}: cosine {cosine}");
            }
        }
        // The hole of radius 5 is too curved to read exactly one half, and
        // points near a corner do not either.
        assert!(
            straight * 10 > outline.len() * 6,
            "{straight} of {}",
            outline.len()
        );
    }

    #[test]
    fn the_symmetric_parts_repeat_and_the_bracket_does_not() {
        let differs = |part: Part, first: f64, second: f64| {
            let a = Scene::new(part.clone(), Pose::new(120.3, 119.6, first, 1.0), 240, 240);
            let b = Scene::new(part, Pose::new(120.3, 119.6, second, 1.0), 240, 240);
            let mut worst = 0.0f64;
            for y in (0..240).step_by(3) {
                for x in (0..240).step_by(3) {
                    worst = worst
                        .max((a.value(x as f64, y as f64) - b.value(x as f64, y as f64)).abs());
                }
            }
            worst
        };
        assert!(differs(Part::rectangle(40.0, 20.0), 17.0, 197.0) < 1e-9);
        assert!(differs(Part::rectangle(40.0, 20.0), 17.0, 107.0) > 0.5);
        assert!(differs(Part::square(30.0), 17.0, 107.0) < 1e-9);
        assert!(differs(Part::square(30.0), 17.0, 62.0) > 0.5);
        assert!(differs(Part::disk(30.0), 17.0, 62.0) < 1e-9);
        assert!(differs(Part::bracket(), 17.0, 197.0) > 0.5);
    }

    #[test]
    fn an_occluder_covers_the_share_it_was_asked_for() {
        let pose = Pose::new(118.37, 101.62, 23.7, 1.0);
        let points = Scene::new(Part::bracket(), pose, 240, 240)
            .outline(Scene::SHARE_SPACING)
            .len() as f64;
        for share in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0] {
            for degrees in [0.0, 70.0, 200.0] {
                let scene =
                    Scene::new(Part::bracket(), pose, 240, 240).with_occlusion(share, degrees, 0.2);
                let covered = scene.covered_share();
                assert!(
                    (covered - share).abs() <= 1.0 / points,
                    "asked {share} along {degrees}, got {covered}"
                );
            }
        }
        // Along 0 degrees the occluder covers the right of the image with
        // its own grey and leaves the left alone.
        let scene = Scene::new(Part::bracket(), pose, 240, 240).with_occlusion(0.5, 0.0, 0.35);
        assert!((scene.value(230.0, 100.0) - 0.35).abs() < 1e-9);
        assert!((scene.value(5.0, 100.0) - 0.2).abs() < 1e-9);
    }

    #[test]
    fn lighting_scales_the_scene_about_the_image_centre() {
        let pose = Pose::new(120.0, 100.0, 0.0, 1.0);
        let scene = Scene::new(Part::bracket(), pose, 240, 240).with_lighting(0.001, -0.002);
        // The centre of a 240 x 240 image lies at 119.5.
        assert!((scene.value(119.5, 5.5) - 0.2 * (1.0 + 0.002 * 114.0)).abs() < 1e-9);
        assert!((scene.value(219.5, 119.5) - 0.2 * 1.1).abs() < 1e-9);
        // Inside the long arm of the part.
        let flat = Scene::new(Part::bracket(), pose, 240, 240);
        assert!((flat.value(125.0, 100.0) - 0.8).abs() < 1e-9);
        assert!((scene.value(125.0, 100.0) - 0.8 * (1.0 + 0.0055 + 0.039)).abs() < 1e-9);
    }

    #[test]
    fn noise_repeats_with_its_seed_and_has_the_stated_deviation() {
        let pose = Pose::new(60.0, 50.0, 10.0, 1.0);
        let clean = Scene::new(Part::bracket(), pose, 128, 128);
        let noisy = clean.clone().with_noise(0.02, 7);
        let (a, b) = (noisy.render(), noisy.render());
        let other = clean.clone().with_noise(0.02, 8).render();
        let reference = clean.render();

        let (mut sum, mut squares, mut changed) = (0.0, 0.0, 0);
        for y in 0..128 {
            for x in 0..128 {
                assert_eq!(a.pixel_at(x, y), b.pixel_at(x, y));
                if a.pixel_at(x, y) != other.pixel_at(x, y) {
                    changed += 1;
                }
                let d = f64::from(a.pixel_at(x, y).value())
                    - f64::from(reference.pixel_at(x, y).value());
                sum += d;
                squares += d * d;
            }
        }
        let n = 128.0 * 128.0;
        let mean = sum / n;
        let deviation = (squares / n - mean * mean).sqrt();
        assert!(changed > 16_000);
        // Five standard errors of the mean, and five percent on the
        // deviation, whose own standard error is about half a percent.
        assert!(mean.abs() < 5.0 * 0.02 / 128.0, "mean {mean}");
        assert!(
            (deviation - 0.02).abs() < 0.05 * 0.02,
            "deviation {deviation}"
        );
    }

    #[test]
    #[should_panic(expected = "too small for a blur")]
    fn a_hole_smaller_than_four_sigma_is_refused() {
        // At a scale of 0.8 a blur of two pixels is 2.5 in the frame of
        // the part, and the hole has a radius of 5.
        let pose = Pose::new(60.0, 50.0, 0.0, 0.8);
        let _ = Scene::new(Part::bracket(), pose, 128, 128)
            .with_blur(2.0)
            .render();
    }

    #[test]
    fn the_eight_bit_image_rounds_and_clamps() {
        let pose = Pose::new(60.0, 50.0, 10.0, 1.0);
        let scene = Scene::new(Part::bracket(), pose, 128, 128);
        let image = scene.render_mono8();
        for (x, y) in [(3, 3), (60, 50), (40, 44), (59, 61), (30, 70)] {
            let expected = (scene.value(x as f64, y as f64) * 255.0).round() as u8;
            assert_eq!(image.pixel_at(x, y).value(), expected);
        }
        assert_eq!(image.pixel_at(3, 3).value(), 51);
        assert_eq!(scene.pose(), pose);

        // Levels beyond full scale stay inside the 8 bits.
        let bright = scene.with_levels(-0.5, 1.5).render_mono8();
        assert_eq!(bright.pixel_at(3, 3).value(), 0);
        assert_eq!(bright.pixel_at(60, 50).value(), 255);
    }
}

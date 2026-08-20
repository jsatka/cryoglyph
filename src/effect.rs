use crate::TextArea;
use std::fmt::{self, Display, Formatter};

/// Maximum number of rasterized glyphs that one effect group can union.
///
/// A deliberately small, deterministic limit keeps the fragment shader's
/// per-pixel work bounded. Callers should retain a fallback for larger groups.
pub const MAX_EFFECT_GLYPHS: usize = 8;

/// Maximum number of shaped glyph candidates examined for one effect prewarm
/// set, and maximum number of unique physical variants retained by that set.
///
/// This bounds both collection work and the amount of atlas residency that one
/// retained set can protect from eviction.
pub const MAX_EFFECT_PREWARM_GLYPHS: usize = 192;

/// Maximum distance-field spread, in physical pixels.
///
/// Effects requiring a larger spread return
/// [`EffectPrepareError::SpreadTooLarge`] instead of allocating an
/// unexpectedly large atlas entry.
pub const MAX_EFFECT_SPREAD: u16 = 128;

/// Maximum side of one padded glyph SDF atlas entry.
pub const MAX_EFFECT_GLYPH_SDF_SIDE: u32 = 2048;

/// Maximum texel count of one padded glyph SDF atlas entry.
///
/// This bounds the CPU alpha/EDT scratch work before any buffers are allocated.
pub const MAX_EFFECT_GLYPH_SDF_PIXELS: u32 = 4_194_304;

/// Maximum cached missing, empty, transparent, or invalid glyph variants.
pub const MAX_EFFECT_NEGATIVE_GLYPHS: usize = 1024;

const SDF_SAMPLING_PADDING: f32 = 2.0;

/// An outline rendered from a glyph distance field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectOutline {
    /// Straight-alpha RGBA in the render target's color space.
    ///
    /// An iced integration should pass `iced_graphics::color::pack(color)`
    /// components here. The effect shader does not perform another sRGB
    /// conversion.
    pub color: [f32; 4],
    /// Outline width in physical output pixels.
    pub width: f32,
}

/// A shifted, blurred shadow rendered from a glyph distance field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectShadow {
    /// Straight-alpha RGBA in the render target's color space.
    pub color: [f32; 4],
    /// Shadow offset in physical output pixels.
    pub offset: [f32; 2],
    /// Shadow blur radius in physical output pixels.
    pub blur: f32,
}

/// GPU text effects shared by every text area in an [`EffectGroup`].
///
/// All distances are physical output pixels. An iced integration should apply
/// its composed transformation and viewport scale before constructing this
/// value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EffectStyle {
    /// Optional text outline.
    pub outline: Option<EffectOutline>,
    /// Optional text shadow.
    pub shadow: Option<EffectShadow>,
}

impl EffectStyle {
    /// Returns the power-of-two physical-pixel SDF spread bucket used by this
    /// effect. Call this for deterministic fallback preflight; the sampling
    /// padding is included in the result.
    pub fn distance_spread(self) -> Result<u16, EffectPrepareError> {
        let valid_color = |color: [f32; 4]| color.into_iter().all(f32::is_finite);
        match self.outline {
            Some(outline)
                if outline.width.is_finite()
                    && outline.width >= 0.0
                    && valid_color(outline.color) => {}
            Some(_) => return Err(EffectPrepareError::InvalidEffect),
            None => {}
        }
        match self.shadow {
            Some(shadow)
                if shadow.blur.is_finite()
                    && shadow.blur >= 0.0
                    && shadow.offset[0].is_finite()
                    && shadow.offset[1].is_finite()
                    && valid_color(shadow.color) => {}
            Some(_) => return Err(EffectPrepareError::InvalidEffect),
            None => {}
        }

        let normalized = self.normalized();
        let outline = normalized.outline.map_or(0.0, |outline| outline.width);
        let blur = normalized.shadow.map_or(0.0, |shadow| shadow.blur);
        let requested = outline.max(blur).ceil() + SDF_SAMPLING_PADDING;

        if requested > f32::from(MAX_EFFECT_SPREAD) {
            return Err(EffectPrepareError::SpreadTooLarge {
                requested: requested.ceil() as u32,
                max: MAX_EFFECT_SPREAD,
            });
        }

        Ok((requested.max(SDF_SAMPLING_PADDING) as u16).next_power_of_two())
    }

    pub(crate) fn normalized(self) -> Self {
        Self {
            outline: self
                .outline
                .filter(|outline| outline.width > 0.0 && outline.color[3] > 0.0),
            shadow: self.shadow.filter(|shadow| shadow.color[3] > 0.0),
        }
    }
}

/// Multiple independently positioned text areas rendered as one effect union.
///
/// This supports fixed-slot text where each digit is shaped and anchored by a
/// separate paragraph. The glyph limit applies across all `text_areas`.
pub struct EffectGroup<'a> {
    /// TextArea-compatible physical placement and clipping for each part.
    pub text_areas: Vec<TextArea<'a>>,
    /// Effect shared by every part.
    pub effect: EffectStyle,
    /// Clip-space depth used by the effect quad.
    pub depth: f32,
}

impl<'a> EffectGroup<'a> {
    /// Creates an empty effect group.
    pub fn new(effect: EffectStyle) -> Self {
        Self {
            text_areas: Vec::new(),
            effect,
            depth: 0.0,
        }
    }

    /// Adds one independently placed text area.
    pub fn with_text_area(mut self, text_area: TextArea<'a>) -> Self {
        self.text_areas.push(text_area);
        self
    }

    /// Sets the clip-space depth of the effect quad.
    pub fn with_depth(mut self, depth: f32) -> Self {
        self.depth = depth;
        self
    }
}

/// An error that occurred while preparing GPU text effects.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffectPrepareError {
    /// The device's maximum texture size cannot fit another atlas entry.
    AtlasFull,
    /// One union group contains more rasterized glyphs than the shader limit.
    TooManyGlyphs {
        /// Number of glyphs observed before preparation stopped.
        glyphs: usize,
        /// Supported maximum.
        max: usize,
    },
    /// One prewarm collection contains too many shaped glyph candidates.
    TooManyPrewarmGlyphs {
        /// Number of candidates observed before collection stopped.
        glyphs: usize,
        /// Supported maximum.
        max: usize,
    },
    /// The derived distance-field spread exceeds the deterministic limit.
    SpreadTooLarge {
        /// Requested spread in physical pixels.
        requested: u32,
        /// Supported maximum.
        max: u16,
    },
    /// An effect parameter is negative, non-finite, or otherwise invalid.
    InvalidEffect,
    /// A text area has a non-positive or non-finite scale.
    InvalidScale,
    /// Swash returned an image whose byte length does not match its format.
    InvalidGlyphImage,
    /// A padded glyph exceeds the public SDF work caps, the adapter's texture
    /// limit, or another representation/packing bound.
    GlyphTooLarge,
}

impl Display for EffectPrepareError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtlasFull => formatter.write_str("text-effect SDF atlas is full"),
            Self::TooManyGlyphs { glyphs, max } => {
                write!(
                    formatter,
                    "text-effect group has {glyphs} glyphs; maximum is {max}"
                )
            }
            Self::TooManyPrewarmGlyphs { glyphs, max } => write!(
                formatter,
                "text-effect prewarm collection has {glyphs} glyph candidates; maximum is {max}"
            ),
            Self::SpreadTooLarge { requested, max } => write!(
                formatter,
                "text-effect spread of {requested} physical pixels exceeds maximum {max}"
            ),
            Self::InvalidEffect => formatter.write_str("text-effect parameters are invalid"),
            Self::InvalidScale => formatter.write_str("text-effect text area scale is invalid"),
            Self::InvalidGlyphImage => formatter.write_str("Swash returned an invalid glyph image"),
            Self::GlyphTooLarge => formatter.write_str("text-effect glyph is too large"),
        }
    }
}

impl std::error::Error for EffectPrepareError {}

#[cfg(test)]
mod tests {
    use super::{EffectPrepareError, EffectShadow, EffectStyle, MAX_EFFECT_SPREAD};

    #[test]
    fn spread_is_physical_and_has_sampling_padding() {
        let effect = EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0; 4],
                offset: [20.0, -10.0],
                blur: 5.1,
            }),
        };

        assert_eq!(effect.distance_spread(), Ok(8));
    }

    #[test]
    fn excessive_spread_is_a_fallback_error() {
        let effect = EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0; 4],
                offset: [0.0; 2],
                blur: f32::from(MAX_EFFECT_SPREAD),
            }),
        };

        assert!(matches!(
            effect.distance_spread(),
            Err(EffectPrepareError::SpreadTooLarge { .. })
        ));
    }

    #[test]
    fn nearby_effect_widths_share_a_spread_bucket() {
        let effect = |blur| EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0; 4],
                offset: [0.0; 2],
                blur,
            }),
        };

        assert_eq!(effect(4.1).distance_spread(), Ok(8));
        assert_eq!(effect(5.9).distance_spread(), Ok(8));
    }

    #[test]
    fn non_finite_colors_are_rejected_before_the_shader() {
        let effect = EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0, f32::NAN, 1.0, 1.0],
                offset: [0.0; 2],
                blur: 2.0,
            }),
        };

        assert_eq!(
            effect.distance_spread(),
            Err(EffectPrepareError::InvalidEffect)
        );
    }

    #[test]
    fn non_contributing_effects_do_not_inflate_spread() {
        let effect = EffectStyle {
            outline: Some(super::EffectOutline {
                color: [1.0; 4],
                width: 0.0,
            }),
            shadow: Some(EffectShadow {
                color: [1.0, 1.0, 1.0, 0.0],
                offset: [1000.0, -1000.0],
                blur: 1000.0,
            }),
        };

        assert_eq!(effect.distance_spread(), Ok(2));
        assert_eq!(effect.normalized(), EffectStyle::default());
    }
}
